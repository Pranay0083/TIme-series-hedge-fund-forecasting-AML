#!/usr/bin/env python3
"""
Experiment 19 — Multi-GPU GRU Pipeline (4× T4 optimised)

Strategy
    Trains 4 independent GRU models (one per horizon) on 4 separate GPUs
    simultaneously using torch.multiprocessing.  Each process owns one GPU
    and one horizon, eliminating cross-GPU communication overhead entirely.

    This is NOT DataParallel or DistributedDataParallel — those add overhead
    for a model this small.  Instead, this is embarrassingly-parallel
    per-horizon training, which is optimal when #horizons == #GPUs.

Performance optimisations for T4
    • FP16 autocast + GradScaler (65 TFLOPS vs 8.1 TFLOPS FP32)
    • batch_size=4096 (fills T4 memory efficiently)
    • pin_memory + num_workers=4 (overlapped CPU→GPU transfers)
    • Cosine LR schedule for faster convergence
    • Gradient clipping (max_norm=1.0) for GRU stability

Outputs (repo root)
    outputs/gru_multi_gpu_results.txt
    outputs/gru_multi_gpu_submission.csv  (when test data exists)
    pipeline/deeplearning/models/19_gru_horizon_{h}_seed_{s}.pt

Usage
    python 19_gru_multi_gpu_pipeline.py                    # all 4 horizons
    python 19_gru_multi_gpu_pipeline.py --horizons 1 3     # only H1 & H3
    python 19_gru_multi_gpu_pipeline.py --gpus 2           # use only 2 GPUs
"""
import argparse
import gc
import importlib.util
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
_DL_ROOT = os.path.dirname(os.path.abspath(__file__))
if _DL_ROOT not in sys.path:
    sys.path.append(_DL_ROOT)

_SUB_ROOT = os.path.dirname(_DL_ROOT)
if _SUB_ROOT not in sys.path:
    sys.path.append(_SUB_ROOT)


def _import(name: str):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_DL_ROOT, f"{name}.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod_paths = _import("../01_paths")
mod_log = _import("../02_logging")
mod_obj = _import("../01_optimization_objective")
mod_fe = _import("../03_feature_engineering")
mod_post = _import("../07_post_processing_ensembling")
mod_infra = _import("../08_pipeline_infrastructure")
mod_gru = _import("../11_gru_estimator")

TRAIN_PATH = mod_paths.TRAIN_PATH
TEST_PATH = mod_paths.TEST_PATH
OUTPUTS_DIR = mod_paths.OUTPUTS_DIR
DL_MODELS_DIR = mod_paths.DL_MODELS_DIR
HORIZONS = mod_paths.HORIZONS
VAL_THRESHOLD = mod_paths.VAL_THRESHOLD

setup_logging = mod_log.setup_logging
weighted_rmse_score = mod_obj.custom_weighted_rmse_score
create_spread_ratios = mod_fe.create_spread_ratios
create_group_z_scores = mod_fe.create_group_z_scores
create_rolling_lag_features = mod_fe.create_rolling_lag_features
ExpandingMeanTargetEncoder = mod_fe.ExpandingMeanTargetEncoder
apply_target_clipping = mod_post.apply_target_clipping
aggressive_downcasting = mod_infra.aggressive_downcasting
MemoryMonitor = mod_infra.MemoryMonitor
HorizonGRUEstimator = mod_gru.HorizonGRUEstimator

EXCLUDE_COLS = {
    "id", "code", "sub_code", "sub_category",
    "horizon", "ts_index", "weight", "y_target",
}


# ---------------------------------------------------------------------------
# Feature engineering (identical to existing pipeline)
# ---------------------------------------------------------------------------
def build_advanced_features(df, target_encoder=None, is_train=True):
    with MemoryMonitor("Feature Engineering - Spreads & Ratios"):
        df = create_spread_ratios(df)
    with MemoryMonitor("Feature Engineering - Group Z-Scores"):
        df = create_group_z_scores(df)
    with MemoryMonitor("Feature Engineering - Rolling Lags"):
        df = create_rolling_lag_features(df)
    with MemoryMonitor("Feature Engineering - Target Encoding"):
        if "sub_category" in df.columns:
            if is_train and "y_target" in df.columns:
                target_encoder = ExpandingMeanTargetEncoder(cat_col="sub_category")
                df = target_encoder.fit_transform_sequential(df, "y_target")
            elif target_encoder is not None:
                df = target_encoder.transform(df)
    return df, target_encoder


# ---------------------------------------------------------------------------
# Per-horizon worker (runs on a single GPU)
# ---------------------------------------------------------------------------
def _train_single_horizon(
    gpu_id: int,
    hz: int,
    train_fe_path: str,
    test_fe_path: Optional[str],
    seeds: List[int],
    gru_config: Dict[str, Any],
    result_queue: mp.Queue,
):
    """
    Runs in a child process.  Loads only the data slice for this horizon
    to minimise memory, trains the GRU on the assigned GPU, and puts
    results into the shared queue.
    """
    try:
        torch.cuda.set_device(gpu_id)
        device_name = torch.cuda.get_device_name(gpu_id)
        print(f"[GPU {gpu_id}] Horizon {hz} — starting on {device_name}")

        t0 = time.time()

        # Load only this horizon's data (memory efficient)
        print(f"[GPU {gpu_id}] H{hz}: Loading training parquet {train_fe_path}...", flush=True)
        train_full = pd.read_parquet(train_fe_path)
        tr_hz = train_full[train_full["horizon"] == hz].copy()
        del train_full
        gc.collect()

        te_hz = None
        if test_fe_path and os.path.exists(test_fe_path):
            print(f"[GPU {gpu_id}] H{hz}: Loading test parquet {test_fe_path}...", flush=True)
            test_full = pd.read_parquet(test_fe_path)
            te_hz = test_full[test_full["horizon"] == hz].copy()
            del test_full
            gc.collect()

        # Train/val split by ts_index threshold
        fit_mask = tr_hz.ts_index <= VAL_THRESHOLD
        val_mask = tr_hz.ts_index > VAL_THRESHOLD
        tr_fit = tr_hz.loc[fit_mask]
        tr_val = tr_hz.loc[val_mask]

        print(
            f"[GPU {gpu_id}] H{hz}: fit={len(tr_fit):,} | val={len(tr_val):,} | "
            f"test={len(te_hz) if te_hz is not None else 0:,}", flush=True
        )

        y_hold = tr_val["y_target"].values
        w_hold = tr_val["weight"].values
        val_pred = np.zeros(len(tr_val))
        tst_pred = None
        if te_hz is not None and len(te_hz):
            tst_pred = np.zeros(len(te_hz))

        for seed in seeds:
            print(f"[GPU {gpu_id}] H{hz}: training seed {seed}...", flush=True)
            est = HorizonGRUEstimator(
                horizon=hz,
                random_seed=seed,
                **gru_config,
            )
            # Override device to this specific GPU
            est.device = torch.device(f"cuda:{gpu_id}")

            est.fit(
                tr_fit,
                tr_fit["y_target"].values,
                tr_fit["weight"].values if "weight" in tr_fit.columns else None,
                X_val=tr_val,
                y_val=tr_val["y_target"].values,
                w_val=tr_val["weight"].values if "weight" in tr_val.columns else None,
            )

            p_val = est.predict(tr_val)
            val_pred += p_val / len(seeds)

            if tst_pred is not None:
                raw = est.predict(te_hz)
                clipped = apply_target_clipping(raw, tr_fit["y_target"].values)
                tst_pred += clipped / len(seeds)

            # Save checkpoint
            ckpt_dir = os.path.join(_DL_ROOT, "models")
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt = os.path.join(ckpt_dir, f"19_gru_horizon_{hz}_seed_{seed}.pt")
            est.save(ckpt)
            print(f"[GPU {gpu_id}] H{hz}: saved {ckpt}", flush=True)

        # Compute horizon-level score
        hz_score = weighted_rmse_score(y_hold, val_pred, sample_weight=w_hold)
        elapsed = time.time() - t0
        print(
            f"[GPU {gpu_id}] H{hz}: CV skill = {hz_score:.6f} | "
            f"Time = {elapsed:.1f}s ({elapsed / 60:.1f} min)", flush=True
        )

        # Build test output DataFrame
        test_df = None
        if tst_pred is not None:
            test_df = pd.DataFrame({"id": te_hz["id"].values, "prediction": tst_pred})

        result_queue.put({
            "horizon": hz,
            "gpu_id": gpu_id,
            "score": hz_score,
            "elapsed": elapsed,
            "y_hold": y_hold,
            "val_pred": val_pred,
            "w_hold": w_hold,
            "test_df": test_df,
        })

    except Exception as exc:
        import traceback
        result_queue.put({
            "horizon": hz,
            "gpu_id": gpu_id,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Multi-GPU GRU Pipeline")
    parser.add_argument(
        "--horizons", nargs="+", type=int, default=None,
        help="Horizons to train (default: all [1,3,10,25])"
    )
    parser.add_argument(
        "--gpus", type=int, default=None,
        help="Number of GPUs to use (default: all available)"
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[42],
        help="Random seeds for seed-ensemble (default: [42])"
    )
    parser.add_argument(
        "--seq-len", type=int, default=10,
        help="GRU sequence length (default: 10)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=4096,
        help="Batch size per GPU (default: 4096)"
    )
    parser.add_argument(
        "--max-epochs", type=int, default=200,
        help="Max training epochs (default: 200)"
    )
    parser.add_argument(
        "--hidden-dim", type=int, default=64,
        help="GRU hidden dimension (default: 64)"
    )
    parser.add_argument(
        "--patience", type=int, default=25,
        help="Early stopping patience (default: 25)"
    )
    args = parser.parse_args()

    logger = setup_logging("GRUMultiGPU", "19_gru_multi_gpu.log")

    horizons = args.horizons if args.horizons else HORIZONS
    n_gpus_available = torch.cuda.device_count()
    n_gpus = min(args.gpus or n_gpus_available, n_gpus_available, len(horizons))

    logger.info("=" * 70)
    logger.info("EXPERIMENT 19: MULTI-GPU GRU PIPELINE")
    logger.info("=" * 70)
    logger.info(f"Start:        {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"GPUs:         {n_gpus} / {n_gpus_available} available")
    for i in range(n_gpus_available):
        logger.info(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    logger.info(f"Horizons:     {horizons}")
    logger.info(f"Seeds:        {args.seeds}")
    logger.info(f"Seq length:   {args.seq_len}")
    logger.info(f"Batch size:   {args.batch_size}")
    logger.info(f"Hidden dim:   {args.hidden_dim}")
    logger.info(f"Max epochs:   {args.max_epochs}")
    logger.info(f"Patience:     {args.patience}")
    logger.info(f"Train path:   {TRAIN_PATH}")
    logger.info(f"Test path:    {TEST_PATH} (exists={TEST_PATH.exists()})")

    # ------------------------------------------------------------------
    # Phase 1: Feature engineering (CPU, single process)
    # ------------------------------------------------------------------
    logger.info("\n--- Phase 1: Feature Engineering (CPU) ---")
    t_fe_start = time.time()

    train_raw = pd.read_parquet(TRAIN_PATH)
    train_raw = aggressive_downcasting(train_raw)
    train_fe, enc = build_advanced_features(train_raw, is_train=True)
    del train_raw
    gc.collect()

    # Save engineered data to temp parquet for child processes
    _tmp_train = os.path.join(_DL_ROOT, "_tmp_train_fe.parquet")
    train_fe.to_parquet(_tmp_train, index=False)

    _tmp_test = None
    if TEST_PATH.exists():
        test_raw = pd.read_parquet(TEST_PATH)
        test_raw = aggressive_downcasting(test_raw)
        test_fe, _ = build_advanced_features(test_raw, target_encoder=enc, is_train=False)
        del test_raw
        gc.collect()
        _tmp_test = os.path.join(_DL_ROOT, "_tmp_test_fe.parquet")
        test_fe.to_parquet(_tmp_test, index=False)
        del test_fe
        gc.collect()

    del train_fe
    gc.collect()

    t_fe_elapsed = time.time() - t_fe_start
    logger.info(f"Feature engineering complete in {t_fe_elapsed:.1f}s")

    # ------------------------------------------------------------------
    # Phase 2: Parallel GRU training (multi-GPU)
    # ------------------------------------------------------------------
    logger.info(f"\n--- Phase 2: Parallel Training on {n_gpus} GPUs ---")

    gru_config = dict(
        hidden_dim=args.hidden_dim,
        num_layers=2,
        drop_rate=0.3,
        bidirectional=False,
        seq_len=args.seq_len,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        val_frac_timesteps=0.12,
        loss="huber",
        lr_scheduler="cosine",
        cosine_min_lr=1e-6,
        use_amp=True,
        num_workers=0,
    )

    mp.set_start_method("spawn", force=True)
    result_queue = mp.Queue()

    t_train_start = time.time()

    # Process horizons in batches based on available GPUs to prevent OOM
    results = []
    for batch_start in range(0, len(horizons), n_gpus):
        batch_horizons = horizons[batch_start:batch_start + n_gpus]
        processes = []
        
        for i, hz in enumerate(batch_horizons):
            gpu_id = i % n_gpus
            p = mp.Process(
                target=_train_single_horizon,
                args=(gpu_id, hz, _tmp_train, _tmp_test, args.seeds, gru_config, result_queue),
            )
            p.start()
            processes.append(p)
            
        # Wait for this batch to finish before launching the next batch
        for _ in range(len(batch_horizons)):
            results.append(result_queue.get())
            
        for p in processes:
            p.join()

    t_train_elapsed = time.time() - t_train_start

    # ------------------------------------------------------------------
    # Phase 3: Aggregate results
    # ------------------------------------------------------------------
    logger.info(f"\n--- Phase 3: Results (training took {t_train_elapsed:.1f}s) ---")

    # Check for errors
    for r in results:
        if "error" in r:
            logger.error(
                f"[GPU {r['gpu_id']}] Horizon {r['horizon']} FAILED:\n"
                f"{r['traceback']}"
            )
            continue

    # Sort results by horizon
    ok_results = [r for r in results if "error" not in r]
    ok_results.sort(key=lambda r: r["horizon"])

    # Aggregate CV scores
    all_y, all_pred, all_w = [], [], []
    horizon_scores = {}
    for r in ok_results:
        hz = r["horizon"]
        horizon_scores[hz] = r["score"]
        all_y.extend(r["y_hold"].tolist())
        all_pred.extend(r["val_pred"].tolist())
        all_w.extend(r["w_hold"].tolist())
        logger.info(
            f"  Horizon {hz:2d}: skill={r['score']:.6f} | "
            f"time={r['elapsed']:.1f}s | GPU {r['gpu_id']}"
        )

    final_score = weighted_rmse_score(
        np.array(all_y), np.array(all_pred), sample_weight=np.array(all_w)
    )
    logger.info(f"\n  AGGREGATE CV SKILL: {final_score:.6f}")

    total_time = t_fe_elapsed + t_train_elapsed
    logger.info(f"  Total wall-clock time: {total_time:.1f}s ({total_time / 60:.1f} min)")

    # ------------------------------------------------------------------
    # Phase 4: Write outputs
    # ------------------------------------------------------------------
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Results file
    results_path = OUTPUTS_DIR / "gru_multi_gpu_results.txt"
    with open(results_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("EXPERIMENT 19: MULTI-GPU GRU PIPELINE\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"AGGREGATE CV SKILL: {final_score:.6f}\n\n")
        f.write("Per-horizon:\n")
        for hz, score in horizon_scores.items():
            elapsed = next(r["elapsed"] for r in ok_results if r["horizon"] == hz)
            f.write(f"  Horizon {hz:2d}: {score:.6f} ({elapsed:.1f}s)\n")
        f.write(f"\nTotal wall-clock: {total_time:.1f}s ({total_time / 60:.1f} min)\n")
        f.write(f"  Feature engineering: {t_fe_elapsed:.1f}s\n")
        f.write(f"  Training (parallel): {t_train_elapsed:.1f}s\n\n")
        f.write(f"GPUs: {n_gpus}\n")
        f.write(f"Horizons: {horizons}\n")
        f.write(f"Seeds: {args.seeds}\n")
        f.write(f"GRU config: {gru_config}\n")

    logger.info(f"Wrote results: {results_path}")

    # Submission file
    test_outputs = [r["test_df"] for r in ok_results if r.get("test_df") is not None]
    if test_outputs:
        submission = pd.concat(test_outputs, ignore_index=True)
        sub_path = OUTPUTS_DIR / "gru_multi_gpu_submission.csv"
        submission.to_csv(sub_path, index=False)
        logger.info(f"Wrote submission ({len(submission):,} rows): {sub_path}")

    # ------------------------------------------------------------------
    # Cleanup temp files
    # ------------------------------------------------------------------
    for tmp in [_tmp_train, _tmp_test]:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
            logger.info(f"Cleaned up: {tmp}")

    logger.info("PIPELINE COMPLETE.")
    return {"final_score": final_score, "horizon_scores": horizon_scores}


if __name__ == "__main__":
    main()
