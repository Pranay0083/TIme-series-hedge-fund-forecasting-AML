#!/usr/bin/env python3
"""
Experiment 19 — Multi-GPU GRU Pipeline (per horizon × sub_category)

Strategy
    Trains one independent GRU model per (horizon, sub_category) pair.
    Tasks are distributed across available GPUs using a task queue,
    with each GPU worker pulling the next available (hz, subcat) task
    when it finishes the current one.

    This granular partitioning gives each model a more homogeneous data
    distribution to learn from, improving signal extraction on the
    low-SNR financial data.

Performance notes
    • FP32 training (FP16 disabled — GRU hidden states lose precision)
    • batch_size=4096 (fills T4 memory efficiently)
    • Cosine LR schedule for faster convergence
    • Gradient clipping (max_norm=1.0) for GRU stability

Outputs (repo root)
    outputs/gru_multi_gpu_results.txt
    outputs/gru_multi_gpu_submission.csv  (when test data exists)
    pipeline/deeplearning/models/19_gru_h{h}_sc{subcat}_seed{s}.pt

Usage
    python 19_gru_multi_gpu_pipeline.py                        # all tasks
    python 19_gru_multi_gpu_pipeline.py --horizons 1 3         # only H1 & H3
    python 19_gru_multi_gpu_pipeline.py --gpus 2               # use only 2 GPUs
    python 19_gru_multi_gpu_pipeline.py --subcategories A B    # only specific subcats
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


def _safe_subcat_str(subcat) -> str:
    """Convert sub_category value to a filesystem-safe string."""
    s = str(subcat).replace("/", "_").replace("\\", "_").replace(" ", "_")
    return s


# ---------------------------------------------------------------------------
# Per-(horizon, sub_category) worker (runs on a single GPU)
# ---------------------------------------------------------------------------
def _train_single_task(
    gpu_id: int,
    hz: int,
    subcat: str,
    train_fe_path: str,
    test_fe_path: Optional[str],
    seeds: List[int],
    gru_config: Dict[str, Any],
    result_queue: mp.Queue,
):
    """
    Runs in a child process.  Loads the data slice for this (horizon, sub_category)
    pair, trains the GRU on the assigned GPU, and puts results into the shared queue.
    """
    task_id = f"H{hz}_SC{subcat}"
    try:
        torch.cuda.set_device(gpu_id)
        device_name = torch.cuda.get_device_name(gpu_id)
        print(f"[GPU {gpu_id}] {task_id} — starting on {device_name}")

        t0 = time.time()

        # Load and filter to this (horizon, sub_category) pair
        print(f"[GPU {gpu_id}] {task_id}: Loading training parquet...", flush=True)
        train_full = pd.read_parquet(train_fe_path)
        tr_slice = train_full[
            (train_full["horizon"] == hz) & (train_full["sub_category"] == subcat)
        ].copy()
        del train_full
        gc.collect()

        if len(tr_slice) == 0:
            print(f"[GPU {gpu_id}] {task_id}: No training data — skipping.", flush=True)
            result_queue.put({
                "horizon": hz, "sub_category": subcat, "gpu_id": gpu_id,
                "score": 0.0, "elapsed": 0.0,
                "y_hold": np.array([]), "val_pred": np.array([]),
                "w_hold": np.array([]), "test_df": None, "skipped": True,
            })
            return

        te_slice = None
        if test_fe_path and os.path.exists(test_fe_path):
            print(f"[GPU {gpu_id}] {task_id}: Loading test parquet...", flush=True)
            test_full = pd.read_parquet(test_fe_path)
            te_slice = test_full[
                (test_full["horizon"] == hz) & (test_full["sub_category"] == subcat)
            ].copy()
            del test_full
            gc.collect()
            if len(te_slice) == 0:
                te_slice = None

        # Train/val split by ts_index threshold
        fit_mask = tr_slice.ts_index <= VAL_THRESHOLD
        val_mask = tr_slice.ts_index > VAL_THRESHOLD
        tr_fit = tr_slice.loc[fit_mask]
        tr_val = tr_slice.loc[val_mask]

        print(
            f"[GPU {gpu_id}] {task_id}: fit={len(tr_fit):,} | val={len(tr_val):,} | "
            f"test={len(te_slice) if te_slice is not None else 0:,}",
            flush=True,
        )

        # Skip if fit or val set is too small for meaningful training
        if len(tr_fit) < 50 or len(tr_val) < 10:
            print(
                f"[GPU {gpu_id}] {task_id}: Too few samples "
                f"(fit={len(tr_fit)}, val={len(tr_val)}) — skipping.",
                flush=True,
            )
            result_queue.put({
                "horizon": hz, "sub_category": subcat, "gpu_id": gpu_id,
                "score": 0.0, "elapsed": 0.0,
                "y_hold": tr_val["y_target"].values if len(tr_val) > 0 else np.array([]),
                "val_pred": np.zeros(len(tr_val)),
                "w_hold": tr_val["weight"].values if len(tr_val) > 0 else np.array([]),
                "test_df": None, "skipped": True,
            })
            return

        y_hold = tr_val["y_target"].values
        w_hold = tr_val["weight"].values
        val_pred = np.zeros(len(tr_val))
        tst_pred = None
        if te_slice is not None and len(te_slice):
            tst_pred = np.zeros(len(te_slice))

        subcat_safe = _safe_subcat_str(subcat)

        for seed in seeds:
            print(f"[GPU {gpu_id}] {task_id}: training seed {seed}...", flush=True)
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
                raw = est.predict(te_slice)
                clipped = apply_target_clipping(raw, tr_fit["y_target"].values)
                tst_pred += clipped / len(seeds)

            # Save checkpoint
            ckpt_dir = os.path.join(_DL_ROOT, "models")
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt = os.path.join(
                ckpt_dir, f"19_gru_h{hz}_sc{subcat_safe}_seed{seed}.pt"
            )
            est.save(ckpt)
            print(f"[GPU {gpu_id}] {task_id}: saved {ckpt}", flush=True)

        # Compute task-level score
        task_score = weighted_rmse_score(y_hold, val_pred, sample_weight=w_hold)
        elapsed = time.time() - t0
        print(
            f"[GPU {gpu_id}] {task_id}: CV skill = {task_score:.6f} | "
            f"Time = {elapsed:.1f}s ({elapsed / 60:.1f} min)",
            flush=True,
        )

        # Build test output DataFrame
        test_df = None
        if tst_pred is not None:
            test_df = pd.DataFrame({"id": te_slice["id"].values, "prediction": tst_pred})

        result_queue.put({
            "horizon": hz,
            "sub_category": subcat,
            "gpu_id": gpu_id,
            "score": task_score,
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
            "sub_category": subcat,
            "gpu_id": gpu_id,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Multi-GPU GRU Pipeline (per horizon × sub_category)"
    )
    parser.add_argument(
        "--horizons", nargs="+", type=int, default=None,
        help="Horizons to train (default: all [1,3,10,25])"
    )
    parser.add_argument(
        "--subcategories", nargs="+", type=str, default=None,
        help="Sub-categories to train (default: all found in data)"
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
    n_gpus = min(args.gpus or n_gpus_available, n_gpus_available) if n_gpus_available > 0 else 1

    logger.info("=" * 70)
    logger.info("EXPERIMENT 19: MULTI-GPU GRU PIPELINE (per horizon × sub_category)")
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

    # Discover all (horizon, sub_category) pairs from training data
    unique_subcats = sorted(train_fe["sub_category"].unique().tolist(), key=str)
    if args.subcategories:
        unique_subcats = [sc for sc in unique_subcats if sc in args.subcategories]

    # Build task list: all (horizon, sub_category) pairs
    tasks = []
    for hz in horizons:
        hz_data = train_fe[train_fe["horizon"] == hz]
        hz_subcats = sorted(hz_data["sub_category"].unique().tolist(), key=str)
        if args.subcategories:
            hz_subcats = [sc for sc in hz_subcats if sc in args.subcategories]
        for sc in hz_subcats:
            tasks.append((hz, sc))

    logger.info(f"Sub-categories: {unique_subcats}")
    logger.info(f"Total tasks:    {len(tasks)} (horizon × sub_category pairs)")
    for hz in horizons:
        hz_tasks = [t for t in tasks if t[0] == hz]
        logger.info(f"  Horizon {hz}: {len(hz_tasks)} sub_categories")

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
    logger.info(f"\n--- Phase 2: Parallel Training on {n_gpus} GPUs ({len(tasks)} tasks) ---")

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
        use_amp=False,  # FP16 disabled for GRU stability
        num_workers=0,
    )

    mp.set_start_method("spawn", force=True)
    result_queue = mp.Queue()

    t_train_start = time.time()

    # Process tasks in batches of n_gpus
    results = []
    for batch_start in range(0, len(tasks), n_gpus):
        batch_tasks = tasks[batch_start : batch_start + n_gpus]
        processes = []

        for i, (hz, sc) in enumerate(batch_tasks):
            gpu_id = i % n_gpus
            p = mp.Process(
                target=_train_single_task,
                args=(gpu_id, hz, sc, _tmp_train, _tmp_test, args.seeds,
                      gru_config, result_queue),
            )
            p.start()
            processes.append(p)

        # Collect results for this batch
        for _ in range(len(batch_tasks)):
            results.append(result_queue.get())

        for p in processes:
            p.join()

        completed = len(results)
        logger.info(f"  Batch complete: {completed}/{len(tasks)} tasks done")

    t_train_elapsed = time.time() - t_train_start

    # ------------------------------------------------------------------
    # Phase 3: Aggregate results
    # ------------------------------------------------------------------
    logger.info(f"\n--- Phase 3: Results (training took {t_train_elapsed:.1f}s) ---")

    # Check for errors
    for r in results:
        if "error" in r:
            logger.error(
                f"[GPU {r['gpu_id']}] H{r['horizon']}_SC{r['sub_category']} FAILED:\n"
                f"{r['traceback']}"
            )

    # Separate successful and skipped results
    ok_results = [r for r in results if "error" not in r and not r.get("skipped")]
    skipped_results = [r for r in results if r.get("skipped")]
    failed_results = [r for r in results if "error" in r]

    logger.info(f"  Successful: {len(ok_results)} | Skipped: {len(skipped_results)} | Failed: {len(failed_results)}")

    # Sort by (horizon, sub_category)
    ok_results.sort(key=lambda r: (r["horizon"], str(r["sub_category"])))

    # Aggregate CV scores — per horizon and per (horizon, sub_category)
    all_y, all_pred, all_w = [], [], []
    horizon_y, horizon_pred, horizon_w = {}, {}, {}
    task_scores = {}

    for r in ok_results:
        hz = r["horizon"]
        sc = r["sub_category"]
        task_scores[(hz, sc)] = r["score"]

        if len(r["y_hold"]) > 0:
            all_y.extend(r["y_hold"].tolist())
            all_pred.extend(r["val_pred"].tolist())
            all_w.extend(r["w_hold"].tolist())

            if hz not in horizon_y:
                horizon_y[hz] = []
                horizon_pred[hz] = []
                horizon_w[hz] = []
            horizon_y[hz].extend(r["y_hold"].tolist())
            horizon_pred[hz].extend(r["val_pred"].tolist())
            horizon_w[hz].extend(r["w_hold"].tolist())

    # Per-task scores
    logger.info("\n  Per-task scores:")
    for (hz, sc), score in sorted(task_scores.items()):
        elapsed = next(
            r["elapsed"] for r in ok_results
            if r["horizon"] == hz and r["sub_category"] == sc
        )
        logger.info(f"    H{hz:2d} | SC={sc:>12s} | skill={score:.6f} | time={elapsed:.1f}s")

    # Per-horizon aggregate scores
    horizon_scores = {}
    logger.info("\n  Per-horizon aggregate scores:")
    for hz in sorted(horizon_y.keys()):
        hz_score = weighted_rmse_score(
            np.array(horizon_y[hz]), np.array(horizon_pred[hz]),
            sample_weight=np.array(horizon_w[hz])
        )
        horizon_scores[hz] = hz_score
        n_tasks = len([t for t in task_scores if t[0] == hz])
        logger.info(f"    Horizon {hz:2d}: skill={hz_score:.6f} ({n_tasks} sub_categories)")

    # Overall aggregate
    final_score = 0.0
    if all_y:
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
        f.write("EXPERIMENT 19: MULTI-GPU GRU PIPELINE (per horizon × sub_category)\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"AGGREGATE CV SKILL: {final_score:.6f}\n\n")

        f.write("Per-horizon:\n")
        for hz, score in sorted(horizon_scores.items()):
            n_tasks = len([t for t in task_scores if t[0] == hz])
            f.write(f"  Horizon {hz:2d}: {score:.6f} ({n_tasks} sub_categories)\n")

        f.write("\nPer-task:\n")
        for (hz, sc), score in sorted(task_scores.items()):
            elapsed = next(
                r["elapsed"] for r in ok_results
                if r["horizon"] == hz and r["sub_category"] == sc
            )
            f.write(f"  H{hz:2d} | SC={sc:>12s} | {score:.6f} ({elapsed:.1f}s)\n")

        f.write(f"\nTotal wall-clock: {total_time:.1f}s ({total_time / 60:.1f} min)\n")
        f.write(f"  Feature engineering: {t_fe_elapsed:.1f}s\n")
        f.write(f"  Training (parallel): {t_train_elapsed:.1f}s\n\n")
        f.write(f"GPUs: {n_gpus}\n")
        f.write(f"Total tasks: {len(tasks)}\n")
        f.write(f"  Successful: {len(ok_results)} | Skipped: {len(skipped_results)} | Failed: {len(failed_results)}\n")
        f.write(f"Horizons: {horizons}\n")
        f.write(f"Sub-categories: {unique_subcats}\n")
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
    return {"final_score": final_score, "horizon_scores": horizon_scores, "task_scores": task_scores}


if __name__ == "__main__":
    main()
