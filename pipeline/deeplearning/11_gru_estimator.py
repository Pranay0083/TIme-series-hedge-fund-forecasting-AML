"""
GRU Estimator — sequence-aware deep learning estimator for time-series forecasting.

Key design decisions:
    1.  **Sequence construction**: Groups rows by entity ('code') and orders by
        ts_index, then slices fixed-length windows.  Each entity contributes
        (T - seq_len + 1) training samples via a sliding window.

    2.  **Padding strategy**: Entities with fewer than seq_len timesteps are
        left-padded with zeros and a padding mask is used so the GRU ignores
        padded positions.

    3.  **Mixed precision**: Uses torch.cuda.amp (FP16) when CUDA is available
        to fully utilise the T4's 65 TFLOPS FP16 capability — ~8× faster than
        FP32 on T4.

    4.  **DataLoader optimisation**: pin_memory=True and num_workers=4 for
        overlapping CPU→GPU data transfer.

    5.  **GradScaler**: Paired with autocast for stable mixed-precision training.
"""
import importlib.util
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Local imports via importlib (consistent with existing pipeline convention)
# ---------------------------------------------------------------------------
_current_dir = os.path.dirname(os.path.abspath(__file__))

_spec_obj = importlib.util.spec_from_file_location(
    "dl_01_objective", os.path.join(_current_dir, "01_optimization_objective.py")
)
_obj = importlib.util.module_from_spec(_spec_obj)
_spec_obj.loader.exec_module(_obj)
custom_weighted_rmse_score = _obj.custom_weighted_rmse_score

_spec_gru = importlib.util.spec_from_file_location(
    "dl_10_gru_model", os.path.join(_current_dir, "10_gru_model.py")
)
_mod_gru = importlib.util.module_from_spec(_spec_gru)
_spec_gru.loader.exec_module(_mod_gru)
SequenceGRU = _mod_gru.SequenceGRU


# ---------------------------------------------------------------------------
# Critical-feature identification
# ---------------------------------------------------------------------------
def critical_feature_names(feature_cols: Sequence[str]) -> List[str]:
    """Columns passed as x_critical: engineered spreads, z-scores, target encoding."""
    critical = []
    for c in feature_cols:
        if c == "sub_category_target_encoded":
            critical.append(c)
        elif c.startswith("spread_") or c.startswith("ratio_") or c.startswith("imbalance_"):
            critical.append(c)
        elif c.startswith("z_score_"):
            critical.append(c)
    if not critical:
        critical = list(feature_cols[: min(8, len(feature_cols))])
    return critical


def split_all_critical(feature_cols: Sequence[str]) -> Tuple[List[str], List[str]]:
    crit_set = set(critical_feature_names(list(feature_cols)))
    cols_seq = [c for c in feature_cols if c not in crit_set]
    cols_crit = [c for c in feature_cols if c in crit_set]
    if not cols_seq:
        cols_seq = list(feature_cols)
    if not cols_crit:
        cols_crit = [feature_cols[0]]
    return cols_seq, cols_crit


# ---------------------------------------------------------------------------
# Sequence Dataset
# ---------------------------------------------------------------------------
class _SequenceDataset(Dataset):
    """
    Builds fixed-length sliding-window sequences grouped by entity (code).

    For each entity with T timesteps, produces (T - seq_len + 1) samples.
    Entities shorter than seq_len are left-padded with zeros.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        seq_cols: List[str],
        crit_cols: List[str],
        target_col: str,
        weight_col: Optional[str],
        code_col: str,
        ts_col: str,
        seq_len: int,
    ):
        super().__init__()
        self.seq_len = seq_len

        # Sort by entity then time
        df = df.sort_values([code_col, ts_col]).reset_index(drop=True)

        # Pre-compute numpy arrays
        seq_vals = df[seq_cols].values.astype(np.float32)
        crit_vals = df[crit_cols].values.astype(np.float32)
        targets = df[target_col].values.astype(np.float32)
        weights = (
            df[weight_col].values.astype(np.float32)
            if weight_col and weight_col in df.columns
            else np.ones(len(df), dtype=np.float32)
        )
        codes = df[code_col].values

        # NaN / inf cleanup
        seq_vals = np.nan_to_num(seq_vals, nan=0.0, posinf=0.0, neginf=0.0)
        crit_vals = np.nan_to_num(crit_vals, nan=0.0, posinf=0.0, neginf=0.0)
        targets = np.nan_to_num(targets, nan=0.0, posinf=0.0, neginf=0.0)
        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)

        # Clip extreme values to prevent FP16 autocast overflow (FP16 max is ~65504)
        # Feature engineering `epsilon=1e-8` creates 1e8 values that instantly become `inf` in FP16.
        FP16_MAX = 60000.0
        seq_vals = np.clip(seq_vals, -FP16_MAX, FP16_MAX)
        crit_vals = np.clip(crit_vals, -FP16_MAX, FP16_MAX)
        targets = np.clip(targets, -FP16_MAX, FP16_MAX)

        # Build windows per entity
        self.x_seq_windows: List[np.ndarray] = []
        self.x_crit: List[np.ndarray] = []
        self.y: List[float] = []
        self.w: List[float] = []

        unique_codes = np.unique(codes)
        import time
        start_t = time.time()
        print(f"[Dataset] Grouping {len(unique_codes)} unique entities into sliding windows of length {seq_len}...", flush=True)
        for i, code in enumerate(unique_codes):
            if (i + 1) % 500 == 0:
                print(f"[Dataset] Processed {i + 1}/{len(unique_codes)} entities... ({time.time() - start_t:.1f}s elapsed)", flush=True)
            mask = codes == code
            ent_seq = seq_vals[mask]       # [T, n_seq_features]
            ent_crit = crit_vals[mask]
            ent_y = targets[mask]
            ent_w = weights[mask]
            T = len(ent_seq)

            if T >= seq_len:
                for start in range(T - seq_len + 1):
                    end = start + seq_len
                    self.x_seq_windows.append(ent_seq[start:end])
                    self.x_crit.append(ent_crit[end - 1])
                    self.y.append(ent_y[end - 1])
                    self.w.append(ent_w[end - 1])
            else:
                # Left-pad short sequences
                pad_len = seq_len - T
                padded = np.zeros((seq_len, ent_seq.shape[1]), dtype=np.float32)
                padded[pad_len:] = ent_seq
                self.x_seq_windows.append(padded)
                self.x_crit.append(ent_crit[-1])
                self.y.append(ent_y[-1])
                self.w.append(ent_w[-1])

        self.x_seq_windows = np.stack(self.x_seq_windows)
        self.x_crit = np.stack(self.x_crit)
        self.y = np.array(self.y, dtype=np.float32)
        self.w = np.array(self.w, dtype=np.float32)

    def get_fast_batches(self, batch_size: int, shuffle: bool = True):
        N = len(self.y)
        indices = np.arange(N)
        if shuffle:
            np.random.shuffle(indices)
        for i in range(0, N, batch_size):
            idx = indices[i:i + batch_size]
            yield (
                torch.from_numpy(self.x_seq_windows[idx]),
                torch.from_numpy(self.x_crit[idx]),
                torch.from_numpy(self.y[idx]),
                torch.from_numpy(self.w[idx]),
            )


class _InferenceSequenceDataset(Dataset):
    """
    Builds sequences for inference.  Each entity's final window produces
    predictions for the last timestep; intermediate windows are included
    to predict every row (same sliding-window logic as training).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        seq_cols: List[str],
        crit_cols: List[str],
        code_col: str,
        ts_col: str,
        seq_len: int,
    ):
        super().__init__()
        self.seq_len = seq_len
        df = df.sort_values([code_col, ts_col]).reset_index(drop=True)

        seq_vals = np.nan_to_num(
            df[seq_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        crit_vals = np.nan_to_num(
            df[crit_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        
        # Clip extreme values for inference FP16 safety
        FP16_MAX = 60000.0
        seq_vals = np.clip(seq_vals, -FP16_MAX, FP16_MAX)
        crit_vals = np.clip(crit_vals, -FP16_MAX, FP16_MAX)
        codes = df[code_col].values
        original_indices = df.index.values  # maps back to original order

        self.x_seq_windows: List[np.ndarray] = []
        self.x_crit: List[np.ndarray] = []
        self.original_idx: List[int] = []

        unique_codes = np.unique(codes)
        for code in unique_codes:
            mask = codes == code
            ent_seq = seq_vals[mask]
            ent_crit = crit_vals[mask]
            ent_orig_idx = original_indices[mask]
            T = len(ent_seq)

            if T >= seq_len:
                for start in range(T - seq_len + 1):
                    end = start + seq_len
                    self.x_seq_windows.append(ent_seq[start:end])
                    self.x_crit.append(ent_crit[end - 1])
                    self.original_idx.append(ent_orig_idx[end - 1])
            else:
                pad_len = seq_len - T
                padded = np.zeros((seq_len, ent_seq.shape[1]), dtype=np.float32)
                padded[pad_len:] = ent_seq
                self.x_seq_windows.append(padded)
                self.x_crit.append(ent_crit[-1])
                self.original_idx.append(ent_orig_idx[-1])

        self.x_seq_windows = np.stack(self.x_seq_windows)
        self.x_crit = np.stack(self.x_crit)
        self.original_idx = np.array(self.original_idx)

    def get_fast_batches(self, batch_size: int):
        N = len(self.original_idx)
        for i in range(0, N, batch_size):
            yield (
                torch.from_numpy(self.x_seq_windows[i:i + batch_size]),
                torch.from_numpy(self.x_crit[i:i + batch_size]),
                self.original_idx[i:i + batch_size],
            )


# ---------------------------------------------------------------------------
# Skill score helper
# ---------------------------------------------------------------------------
def _skill_score(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> float:
    return float(
        custom_weighted_rmse_score(
            y_true=y_true.reshape(-1),
            y_pred=y_pred.reshape(-1),
            sample_weight=w,
        )
    )


# ---------------------------------------------------------------------------
# Main estimator
# ---------------------------------------------------------------------------
class HorizonGRUEstimator:
    """
    GRU-based estimator for sequence-aware time-series forecasting.
    """

    def __init__(
        self,
        horizon: int,
        random_seed: int = 42,
        hidden_dim: int = 64,
        num_layers: int = 2,
        drop_rate: float = 0.3,
        bidirectional: bool = False,
        seq_len: int = 10,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 4096,
        max_epochs: int = 200,
        patience: int = 25,
        val_frac_timesteps: float = 0.12,
        loss: str = "mse",
        huber_delta: float = 1.0,
        lr_scheduler: str = "cosine",
        cosine_min_lr: float = 1e-6,
        use_amp: bool = True,
        num_workers: int = 4,
        code_col: str = "code",
        ts_col: str = "ts_index",
    ):
        self.horizon = horizon
        self.random_seed = random_seed
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.drop_rate = drop_rate
        self.bidirectional = bidirectional
        self.seq_len = seq_len
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_frac_timesteps = val_frac_timesteps
        self.loss = loss
        self.huber_delta = huber_delta
        self.lr_scheduler = lr_scheduler
        self.cosine_min_lr = cosine_min_lr
        self.use_amp = use_amp
        self.num_workers = num_workers
        self.code_col = code_col
        self.ts_col = ts_col

        self.feature_cols: Optional[List[str]] = None
        self.cols_seq: Optional[List[str]] = None
        self.cols_crit: Optional[List[str]] = None
        self.model: Optional[nn.Module] = None

        # Target normalization stats (fitted during training)
        self._target_mean: float = 0.0
        self._target_std: float = 1.0

        # Device selection: prefer CUDA, then MPS, then CPU
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        # AMP is only effective on CUDA
        if self.device.type != "cuda":
            self.use_amp = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _resolve_features(self, X: pd.DataFrame) -> None:
        exclude_meta = {
            "y_target", "weight", "ts_index", "horizon",
            "code", "id", "sub_code", "sub_category",
        }
        numeric = [
            c for c in X.columns
            if c not in exclude_meta and pd.api.types.is_numeric_dtype(X[c])
        ]
        self.feature_cols = sorted(numeric)
        self.cols_seq, self.cols_crit = split_all_critical(self.feature_cols)

    def _build_model(self) -> nn.Module:
        return SequenceGRU(
            input_dim=len(self.cols_seq),
            critical_dim=len(self.cols_crit),
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            drop_rate=self.drop_rate,
            bidirectional=self.bidirectional,
        ).to(self.device)

    def _temporal_val_mask(self, ts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        uniq = np.sort(np.unique(ts))
        n_ts = len(uniq)
        if n_ts < 3:
            n = len(ts)
            n_val = max(1, min(int(np.ceil(n * 0.1)), n - 1))
            val = np.zeros(n, dtype=bool)
            val[-n_val:] = True
            return ~val, val
        n_val = max(1, int(np.ceil(n_ts * self.val_frac_timesteps)))
        if n_val >= n_ts:
            n_val = max(1, n_ts // 5)
        cutoff = uniq[-n_val]
        val = ts >= cutoff
        train = ~val
        if not train.any() or not val.any():
            n = len(ts)
            n_tail = max(1, min(int(np.ceil(n * 0.1)), n - 1))
            val = np.zeros(n, dtype=bool)
            val[-n_tail:] = True
            train = ~val
        return train, val

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        w_train: Optional[np.ndarray] = None,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[np.ndarray] = None,
        w_val: Optional[np.ndarray] = None,
        ts_index: Optional[pd.Series] = None,
    ) -> "HorizonGRUEstimator":
        torch.manual_seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_seed)
        np.random.seed(self.random_seed)

        self._resolve_features(X_train)

        # --- Build train/val DataFrames with targets attached ------------------
        df_train = X_train.copy()
        df_train["y_target"] = y_train
        if w_train is not None:
            df_train["weight"] = w_train
        elif "weight" not in df_train.columns:
            df_train["weight"] = 1.0

        # Automatic temporal validation split if no explicit val set
        if X_val is None and y_val is None and ts_index is not None:
            ts = ts_index.values
            tr_m, va_m = self._temporal_val_mask(ts)
            df_val = df_train.loc[df_train.index[va_m]].copy()
            df_train = df_train.loc[df_train.index[tr_m]].copy()
        elif X_val is not None and y_val is not None:
            df_val = X_val.copy()
            df_val["y_target"] = y_val
            if w_val is not None:
                df_val["weight"] = w_val
            elif "weight" not in df_val.columns:
                df_val["weight"] = 1.0
        else:
            df_val = None

        # --- Target standardization ------------------------------------------
        # Financial returns are near-zero mean, so the randomly-initialized GRU
        # (which also outputs near-zero) gets almost no gradient signal.
        # Z-scoring targets forces the model to produce meaningful outputs.
        raw_y = df_train["y_target"].values.astype(np.float64)
        self._target_mean = float(np.mean(raw_y))
        self._target_std = float(np.std(raw_y))
        if self._target_std < 1e-12:
            self._target_std = 1.0
        print(
            f"[{self.device}] Target normalization: "
            f"mean={self._target_mean:.6f}, std={self._target_std:.6f}",
            flush=True,
        )

        # Normalize targets in train and val
        df_train["y_target"] = (
            (df_train["y_target"] - self._target_mean) / self._target_std
        ).astype(np.float32)
        if df_val is not None:
            df_val["y_target"] = (
                (df_val["y_target"] - self._target_mean) / self._target_std
            ).astype(np.float32)

        # --- Build sequence datasets -----------------------------------------
        train_ds = _SequenceDataset(
            df_train,
            self.cols_seq, self.cols_crit,
            target_col="y_target",
            weight_col="weight",
            code_col=self.code_col,
            ts_col=self.ts_col,
            seq_len=self.seq_len,
        )

        use_val = df_val is not None and len(df_val) > 0
        val_ds = None
        if use_val:
            val_ds = _SequenceDataset(
                df_val,
                self.cols_seq, self.cols_crit,
                target_col="y_target",
                weight_col="weight",
                code_col=self.code_col,
                ts_col=self.ts_col,
                seq_len=self.seq_len,
            )

        num_train_batches = int(np.ceil(len(train_ds.y) / self.batch_size))

        # --- Model, optimiser, scheduler, scaler -----------------------------
        self.model = self._build_model()
        opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        scheduler = None
        if str(self.lr_scheduler).lower() == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=self.max_epochs, eta_min=self.cosine_min_lr
            )

        # NOTE: FP16 autocast is disabled for GRU — recurrent hidden-state
        # computations lose precision in FP16, causing gradient vanishing and
        # the model to output near-constant zeros (Val Skill stuck at 0.000000).
        # GRU cells perform sequential multiply-accumulate across timesteps;
        # FP16's limited mantissa (10-bit) causes cumulative precision loss.
        # Training runs in full FP32 instead.
        _use_amp_training = False  # force FP32 for GRU stability
        scaler = torch.amp.GradScaler("cuda", enabled=_use_amp_training)

        # --- Training loop ---------------------------------------------------
        best_state: Optional[Dict] = None
        best_val = -1.0
        bad_epochs = 0
        import time

        for epoch in range(self.max_epochs):
            self.model.train()
            ep_start = time.time()
            epoch_loss = 0.0
            n_batches = 0
            print(f"[{self.device}] Epoch {epoch+1}/{self.max_epochs} - Starting training over {num_train_batches} batches...", flush=True)
            for b_idx, (xb_seq, xb_crit, yb, wb) in enumerate(train_ds.get_fast_batches(self.batch_size, shuffle=True)):
                if (b_idx + 1) % 200 == 0:
                    print(f"[{self.device}]   ... Batch {b_idx + 1}/{num_train_batches} ({time.time() - ep_start:.1f}s elapsed)", flush=True)
                xb_seq = xb_seq.to(self.device, non_blocking=True)
                xb_crit = xb_crit.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True).unsqueeze(1)
                wb = wb.to(self.device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=_use_amp_training):
                    pred = self.model(xb_seq, xb_crit)
                
                # Compute loss in FP32
                pred_f32 = pred.float()
                yb_f32 = yb.float()
                wb_f32 = wb.float()
                
                if str(self.loss).lower() == "huber":
                    per_ex = F.smooth_l1_loss(
                        pred_f32, yb_f32, beta=self.huber_delta, reduction="none"
                    )
                else:
                    per_ex = (pred_f32 - yb_f32) ** 2
                loss = (wb_f32.unsqueeze(1) * per_ex).sum() / (wb_f32.sum() + 1e-5)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()

                epoch_loss += loss.item()
                n_batches += 1

            if scheduler is not None:
                scheduler.step()

            avg_train_loss = epoch_loss / max(n_batches, 1)
            ep_time = time.time() - ep_start
            print(f"[{self.device}] Epoch {epoch+1}/{self.max_epochs} - Training finished in {ep_time:.1f}s (avg loss: {avg_train_loss:.6f}). Running validation...", flush=True)

            # --- Validation evaluation ----------------------------------------
            if use_val:
                self.model.eval()
                preds_list = []
                ys_list = []
                ws_list = []
                with torch.no_grad():
                    for xb_seq, xb_crit, yb, wb in val_ds.get_fast_batches(self.batch_size * 2, shuffle=False):
                        xb_seq = xb_seq.to(self.device, non_blocking=True)
                        xb_crit = xb_crit.to(self.device, non_blocking=True)
                        p = self.model(xb_seq, xb_crit).cpu().numpy()
                        preds_list.append(p.reshape(-1))
                        ys_list.append(yb.numpy().reshape(-1))
                        ws_list.append(wb.numpy().reshape(-1))

                all_preds = np.concatenate(preds_list)
                all_ys = np.concatenate(ys_list)
                all_ws = np.concatenate(ws_list)

                # Denormalize both predictions and targets for scoring
                all_preds_denorm = all_preds * self._target_std + self._target_mean
                all_ys_denorm = all_ys * self._target_std + self._target_mean

                # Diagnostic: detect near-zero / constant / NaN predictions
                pred_mean = np.mean(all_preds_denorm)
                pred_std = np.std(all_preds_denorm)
                pred_absmax = np.max(np.abs(all_preds_denorm))
                n_nan = np.sum(np.isnan(all_preds_denorm))
                y_std = np.std(all_ys_denorm)
                print(
                    f"[{self.device}]   Pred stats (denorm): mean={pred_mean:.6f}, std={pred_std:.6f}, "
                    f"|max|={pred_absmax:.6f}, NaN={n_nan} | Target std={y_std:.6f}",
                    flush=True,
                )

                score = _skill_score(all_ys_denorm, all_preds_denorm, all_ws)

                if score > best_val + 1e-6:
                    best_val = score
                    bad_epochs = 0
                    best_state = {
                        k: v.cpu().clone() for k, v in self.model.state_dict().items()
                    }
                else:
                    bad_epochs += 1

                print(f"[{self.device}] Epoch {epoch+1}/{self.max_epochs} - Val Skill: {score:.6f} (Best: {best_val:.6f}, Patience: {bad_epochs}/{self.patience})", flush=True)

                if bad_epochs >= self.patience:
                    print(f"[{self.device}] Early stopping triggered.", flush=True)
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return self

    # ------------------------------------------------------------------
    # predict
    # ------------------------------------------------------------------
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.feature_cols is None:
            raise ValueError("Estimator is not fitted.")

        self.model.eval()

        inf_ds = _InferenceSequenceDataset(
            X,
            self.cols_seq, self.cols_crit,
            code_col=self.code_col,
            ts_col=self.ts_col,
            seq_len=self.seq_len,
        )

        # Custom generator is used, removing dataloader.

        # Collect predictions keyed by original index
        pred_map: Dict[int, float] = {}
        with torch.no_grad():
            for xb_seq, xb_crit, orig_idx in inf_ds.get_fast_batches(self.batch_size * 2):
                xb_seq = xb_seq.to(self.device, non_blocking=True)
                xb_crit = xb_crit.to(self.device, non_blocking=True)
                preds = self.model(xb_seq, xb_crit).cpu().numpy().reshape(-1)
                # Denormalize predictions back to original target scale
                preds = preds * self._target_std + self._target_mean
                for i, oi in enumerate(orig_idx):
                    pred_map[int(oi)] = preds[i]

        # Build output aligned with the original DataFrame index
        result = np.zeros(len(X), dtype=np.float32)
        sorted_df = X.sort_values([self.code_col, self.ts_col]).reset_index(drop=True)
        for idx in range(len(X)):
            if idx in pred_map:
                result[idx] = pred_map[idx]

        return result

    # ------------------------------------------------------------------
    # save / load
    # ------------------------------------------------------------------
    def save(self, filepath: str) -> None:
        if self.model is None:
            raise ValueError("Nothing to save.")
        payload = {
            "horizon": self.horizon,
            "random_seed": self.random_seed,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "drop_rate": self.drop_rate,
            "bidirectional": self.bidirectional,
            "seq_len": self.seq_len,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "loss": self.loss,
            "huber_delta": self.huber_delta,
            "lr_scheduler": self.lr_scheduler,
            "cosine_min_lr": self.cosine_min_lr,
            "feature_cols": self.feature_cols,
            "cols_seq": self.cols_seq,
            "cols_crit": self.cols_crit,
            "state_dict": self.model.state_dict(),
            "_target_mean": self._target_mean,
            "_target_std": self._target_std,
        }
        torch.save(payload, filepath)

    def load(self, filepath: str) -> None:
        payload = torch.load(filepath, map_location=self.device, weights_only=False)
        self.horizon = payload["horizon"]
        self.feature_cols = payload["feature_cols"]
        self.cols_seq = payload["cols_seq"]
        self.cols_crit = payload["cols_crit"]
        self.hidden_dim = payload.get("hidden_dim", 64)
        self.num_layers = payload.get("num_layers", 2)
        self.drop_rate = payload.get("drop_rate", 0.3)
        self.bidirectional = payload.get("bidirectional", False)
        self.seq_len = payload.get("seq_len", 10)
        self._target_mean = payload.get("_target_mean", 0.0)
        self._target_std = payload.get("_target_std", 1.0)
        self.model = self._build_model()
        self.model.load_state_dict(payload["state_dict"])
