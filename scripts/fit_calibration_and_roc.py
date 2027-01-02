"""
Matched 4-Clip Calibration & ROC Screening Evaluation Pipeline
==============================================================
Runs strictly matched 4-clip inference (clamped to [10.0, 85.0]) on both
EchoNet-Dynamic VAL (N=1,288) and blind TEST (N=1,277) using the frozen
`best_r2plus1d_lvef.pt` checkpoint.

Fits strictly on VAL:
  1. OLS linear recalibration: EF_cal = clip(slope * EF_raw + intercept, 10.0, 85.0)
  2. Youden-optimal screening cutoffs (maximizing Sens + Spec - 1) for:
       - LVEF < 50%
       - LVEF < 40%
       - LVEF < 35%

Evaluates zero-shot on blind TEST without refitting any parameters:
  - MAE, RMSE, bias, 95% Bland-Altman LoA, Pearson r, R² (raw vs calibrated)
  - ROC-AUC (raw and calibrated scores)
  - Sensitivity, specificity, PPV, NPV, accuracy for:
      * raw prediction < target threshold
      * calibrated prediction < target threshold
      * VAL Youden cutoff applied to raw prediction
      * VAL Youden cutoff applied to calibrated prediction

Exports:
  - <output_dir>/calibration_4clip.json
  - <output_dir>/val_predictions_4clip.csv
  - <output_dir>/test_predictions_4clip.csv

Usage:
  python scripts/fit_calibration_and_roc.py \\
      --checkpoint best_r2plus1d_lvef.pt \\
      --data_dir /kaggle/input/echonet-dynamic \\
      --output_dir outputs \\
      --num_clips 4 \\
      --batch_size 8 \\
      --num_workers 4
"""
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, rankdata
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Ensure repository root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.io import load_multiclip_video
from src.data.parser import EchoNetParser
from src.models.r2plus1d import EchoNetR2Plus1D

CLIP_MIN: float = 10.0
CLIP_MAX: float = 85.0
ECHO_MEAN: float = 0.12
ECHO_STD: float = 0.18
SCREENING_THRESHOLDS: Tuple[float, ...] = (50.0, 40.0, 35.0)


# ---------------------------------------------------------------------------
# Discovery & Model Loading Helpers
# ---------------------------------------------------------------------------

def find_dataset_components(hint_path: str = "") -> Tuple[str, Optional[str], str]:
    """Locate FileList.csv, VolumeTracings.csv, and Videos/ folder."""
    search_roots = []
    if hint_path:
        search_roots.append(hint_path)
    search_roots.extend(["/kaggle/input", "./data/EchoNet-Dynamic", "./data"])

    file_list_path: Optional[str] = None
    vol_tracings_path: Optional[str] = None
    videos_dir: Optional[str] = None

    for root in search_roots:
        if not os.path.exists(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            for f in filenames:
                fl = f.lower()
                if fl == "filelist.csv" and file_list_path is None:
                    file_list_path = os.path.join(dirpath, f)
                elif fl == "volumetracings.csv" and vol_tracings_path is None:
                    vol_tracings_path = os.path.join(dirpath, f)
            for d in dirnames:
                if d.lower() in ("videos", "video") and videos_dir is None:
                    videos_dir = os.path.join(dirpath, d)

    if file_list_path is None:
        raise FileNotFoundError(
            "Could not locate FileList.csv. Please specify --data_dir pointing "
            "to the EchoNet-Dynamic dataset."
        )

    if videos_dir is None:
        adj_videos = os.path.join(os.path.dirname(file_list_path), "Videos")
        if os.path.exists(adj_videos):
            videos_dir = adj_videos
        else:
            raise FileNotFoundError(
                f"Videos/ folder not found alongside {file_list_path}."
            )

    return file_list_path, vol_tracings_path, videos_dir


def resolve_checkpoint_path(checkpoint_arg: str) -> str:
    """Resolve checkpoint path checking repo root and outputs/ fallbacks."""
    candidates = [checkpoint_arg]
    if checkpoint_arg == "outputs/best_r2plus1d_lvef.pt":
        candidates.append("best_r2plus1d_lvef.pt")
    elif checkpoint_arg == "best_r2plus1d_lvef.pt":
        candidates.append("outputs/best_r2plus1d_lvef.pt")
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Checkpoint not found (tried: {candidates}).")


def load_frozen_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    """Load EchoNetR2Plus1D checkpoint in frozen eval mode."""
    model = EchoNetR2Plus1D(pretrained=False)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    cleaned_state_dict = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(cleaned_state_dict)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class EchoNetMultiClipDataset(Dataset):
    """Normalized 4-clip EchoNet-Dynamic dataset matching src/inference.py."""

    def __init__(
        self,
        df: pd.DataFrame,
        videos_dir: str,
        num_clips: int = 4,
        num_frames: int = 32,
        stride: int = 2,
        image_size: int = 112,
        mean: float = ECHO_MEAN,
        std: float = ECHO_STD,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.videos_dir = videos_dir
        self.num_clips = num_clips
        self.num_frames = num_frames
        self.stride = stride
        self.image_size = image_size
        self.mean = mean
        self.std = std

        self.disk_files: Dict[str, str] = {}
        if os.path.exists(self.videos_dir):
            for entry in os.scandir(self.videos_dir):
                if entry.is_file():
                    self.disk_files[entry.name.lower()] = entry.path

        initial_count = len(self.df)
        self.df["resolved_video_path"] = self.df["FileName"].apply(self._resolve_path)
        self.df = self.df[self.df["resolved_video_path"] != ""].reset_index(drop=True)
        dropped = initial_count - len(self.df)
        if dropped > 0:
            print(f"[Dataset] Verified {len(self.df)}/{initial_count} videos ({dropped} missing).")

    def _resolve_path(self, filename: str) -> str:
        s = str(filename).strip()
        stem = os.path.splitext(s)[0].strip()
        for candidate in (s.lower(), f"{stem}.avi".lower(), f"{stem}.npy".lower(), f"{stem}.mp4".lower()):
            if candidate in self.disk_files:
                path = self.disk_files[candidate]
                try:
                    if os.path.getsize(path) > 0:
                        return path
                except OSError:
                    pass
        return ""

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        clips = load_multiclip_video(
            video_path=str(row["resolved_video_path"]),
            num_clips=self.num_clips,
            clip_len=self.num_frames,
            stride=self.stride,
            target_size=self.image_size,
            mean=self.mean,
            std=self.std,
        )  # (K, T, H, W, 3)
        clips_cthw = np.ascontiguousarray(clips.transpose(0, 4, 1, 2, 3))
        return {
            "clips": torch.from_numpy(clips_cthw).float(),
            "ef": torch.tensor(float(row["EF"]), dtype=torch.float32),
            "filename": str(row["FileName"]),
        }


# ---------------------------------------------------------------------------
# Pure NumPy/SciPy Statistics (no sklearn dependency required)
# ---------------------------------------------------------------------------

def compute_regression_summary(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, Pearson r, R², bias, and 95% Bland-Altman LoA."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    diffs = y_pred - y_true

    mae = float(np.mean(np.abs(diffs)))
    rmse = float(np.sqrt(np.mean(diffs ** 2)))
    bias = float(np.mean(diffs))
    if len(y_true) > 1:
        sd = float(np.std(diffs, ddof=1))
        r_val = float(pearsonr(y_true, y_pred).statistic) if np.std(y_true) > 0 and np.std(y_pred) > 0 else 0.0
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2_val = float(1.0 - np.sum(diffs ** 2) / ss_tot) if ss_tot > 0 else 0.0
    else:
        sd = 0.0
        r_val = 0.0
        r2_val = 0.0

    return {
        "n": int(len(y_true)),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "pearson_r": round(r_val, 6),
        "r2": round(r2_val, 6),
        "bias": round(bias, 6),
        "loa_lower": round(bias - 1.96 * sd, 6),
        "loa_upper": round(bias + 1.96 * sd, 6),
    }


def fit_ols_calibration(y_true: np.ndarray, y_pred_raw: np.ndarray) -> Tuple[float, float]:
    """Fit ordinary least squares linear map: y_true ≈ slope * y_pred_raw + intercept."""
    x = np.asarray(y_pred_raw, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    denom = float(np.sum((x - x_mean) ** 2))
    if denom <= 1e-12:
        return 1.0, float(y_mean - x_mean)
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
    intercept = float(y_mean - slope * x_mean)
    return slope, intercept


def compute_roc_auc_low_ef(y_true: np.ndarray, ef_scores: np.ndarray, threshold: float) -> float:
    """
    Exact ROC-AUC for detecting y_true < threshold using lower ef_scores
    as higher positive risk (Mann-Whitney U with average-tie ranking).
    """
    y_pos = np.asarray(y_true, dtype=np.float64) < threshold
    n_pos = int(np.sum(y_pos))
    n_neg = int(len(y_pos) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    risk_score = -np.asarray(ef_scores, dtype=np.float64)
    ranks = rankdata(risk_score, method="average")
    auc = (float(np.sum(ranks[y_pos])) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def compute_binary_screening_metrics(
    y_true: np.ndarray,
    ef_scores: np.ndarray,
    true_threshold: float,
    pred_cutoff: float,
) -> Dict[str, Any]:
    """Evaluate predicting (ef_scores < pred_cutoff) against ground truth (y_true < true_threshold)."""
    t_pos = np.asarray(y_true, dtype=np.float64) < true_threshold
    p_pos = np.asarray(ef_scores, dtype=np.float64) < pred_cutoff

    tp = int(np.sum(t_pos & p_pos))
    fn = int(np.sum(t_pos & (~p_pos)))
    fp = int(np.sum((~t_pos) & p_pos))
    tn = int(np.sum((~t_pos) & (~p_pos)))
    total = tp + fn + fp + tn

    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    acc = float((tp + tn) / total) if total > 0 else 0.0

    return {
        "cutoff": round(float(pred_cutoff), 4),
        "n_pos": tp + fn,
        "n_neg": fp + tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": round(sens, 6),
        "specificity": round(spec, 6),
        "ppv": round(ppv, 6),
        "npv": round(npv, 6),
        "accuracy": round(acc, 6),
        "youden_j": round(sens + spec - 1.0, 6),
    }


def fit_youden_cutoff(
    y_true_val: np.ndarray,
    ef_scores_val: np.ndarray,
    true_threshold: float,
) -> Tuple[float, Dict[str, Any]]:
    """
    Find cutoff `c` maximizing Youden's J = Sens + Spec - 1 on VAL
    for the rule `ef_scores_val < c`.
    """
    scores = np.asarray(ef_scores_val, dtype=np.float64)
    uniq = np.unique(scores)
    if len(uniq) == 1:
        candidates = np.array([uniq[0], uniq[0] + 1e-3])
    else:
        midpoints = 0.5 * (uniq[:-1] + uniq[1:])
        candidates = np.concatenate(([uniq[0] - 1e-3], midpoints, [uniq[-1] + 1e-3]))

    best_j = -2.0
    best_cutoff = float(true_threshold)
    for c in candidates:
        m = compute_binary_screening_metrics(y_true_val, scores, true_threshold, float(c))
        if m["youden_j"] > best_j:
            best_j = m["youden_j"]
            best_cutoff = float(c)

    best_metrics = compute_binary_screening_metrics(y_true_val, scores, true_threshold, best_cutoff)
    return best_cutoff, best_metrics


# ---------------------------------------------------------------------------
# Matched 4-Clip Inference
# ---------------------------------------------------------------------------

def run_split_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    desc: str,
) -> pd.DataFrame:
    """Run strictly matched 4-clip inference (clamped [10.0, 85.0]) on a split."""
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")
    records: List[Dict[str, Any]] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc):
            clips = batch["clips"]  # (B, K, C, T, H, W)
            bsz, num_clips = clips.shape[0], clips.shape[1]
            flat = clips.view(bsz * num_clips, *clips.shape[2:])
            if device.type == "cuda":
                flat = flat.pin_memory().to(device, non_blocking=True)
            else:
                flat = flat.to(device)

            if amp_enabled:
                with torch.amp.autocast("cuda"):
                    preds_flat = model(flat)
            else:
                preds_flat = model(flat)

            preds_mean = preds_flat.float().view(bsz, num_clips).mean(dim=1).cpu().numpy()
            efs = batch["ef"].numpy()
            fnames = list(batch["filename"])

            for fname, true_ef, raw_unclamped in zip(fnames, efs, preds_mean):
                clamped = float(np.clip(raw_unclamped, CLIP_MIN, CLIP_MAX))
                records.append({
                    "FileName": str(fname),
                    "True_EF": round(float(true_ef), 4),
                    "Pred_EF_Unclamped_4Clip": round(float(raw_unclamped), 6),
                    "Pred_EF_Raw_4Clip": round(clamped, 6),
                })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_calibration_and_roc(args: argparse.Namespace) -> Dict[str, Any]:
    print("\n" + "=" * 76)
    print("  EchoNet-Dynamic Matched 4-Clip Calibration & ROC Screening Pipeline")
    print("=" * 76)

    device = torch.device(
        args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    )
    use_amp = (not args.no_amp) and device.type == "cuda"
    print(f"[*] Device: {device} | AMP: {use_amp} | num_clips: {args.num_clips}")

    file_list_csv, vol_tracings_csv, videos_dir = find_dataset_components(args.data_dir)
    parser = EchoNetParser(file_list_csv=file_list_csv, volume_tracings_csv=vol_tracings_csv)
    val_df = parser.get_split("VAL")
    test_df = parser.get_split("TEST")
    if args.max_samples and args.max_samples > 0:
        val_df = val_df.iloc[: args.max_samples]
        test_df = test_df.iloc[: args.max_samples]

    print(f"[*] VAL videos requested:  {len(val_df)}")
    print(f"[*] TEST videos requested: {len(test_df)}")

    val_ds = EchoNetMultiClipDataset(val_df, videos_dir, num_clips=args.num_clips)
    test_ds = EchoNetMultiClipDataset(test_df, videos_dir, num_clips=args.num_clips)
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    resolved_ckpt = resolve_checkpoint_path(args.checkpoint)
    print(f"[*] Loading checkpoint: {resolved_ckpt}")
    model = load_frozen_model(resolved_ckpt, device)

    t0 = time.time()
    val_preds_df = run_split_inference(model, val_loader, device, use_amp, desc="4-Clip VAL")
    test_preds_df = run_split_inference(model, test_loader, device, use_amp, desc="4-Clip TEST")
    elapsed = time.time() - t0

    val_true = val_preds_df["True_EF"].to_numpy(dtype=np.float64)
    val_raw = val_preds_df["Pred_EF_Raw_4Clip"].to_numpy(dtype=np.float64)
    test_true = test_preds_df["True_EF"].to_numpy(dtype=np.float64)
    test_raw = test_preds_df["Pred_EF_Raw_4Clip"].to_numpy(dtype=np.float64)

    # Fit OLS strictly on VAL
    slope, intercept = fit_ols_calibration(val_true, val_raw)
    val_cal = np.clip(slope * val_raw + intercept, CLIP_MIN, CLIP_MAX)
    test_cal = np.clip(slope * test_raw + intercept, CLIP_MIN, CLIP_MAX)

    val_preds_df.insert(1, "Split", "VAL")
    val_preds_df["Pred_EF_Cal_4Clip"] = np.round(val_cal, 6)
    test_preds_df.insert(1, "Split", "TEST")
    test_preds_df["Pred_EF_Cal_4Clip"] = np.round(test_cal, 6)

    # Fit Youden screening cutoffs strictly on VAL and evaluate zero-shot on TEST
    screening_summary: Dict[str, Any] = {}
    youden_cutoffs_raw: Dict[str, float] = {}
    youden_cutoffs_cal: Dict[str, float] = {}

    for thr in SCREENING_THRESHOLDS:
        key = f"ef_lt_{int(thr)}"
        val_auc_raw = compute_roc_auc_low_ef(val_true, val_raw, thr)
        val_auc_cal = compute_roc_auc_low_ef(val_true, val_cal, thr)
        test_auc_raw = compute_roc_auc_low_ef(test_true, test_raw, thr)
        test_auc_cal = compute_roc_auc_low_ef(test_true, test_cal, thr)

        y_cut_raw, val_youden_raw = fit_youden_cutoff(val_true, val_raw, thr)
        y_cut_cal, val_youden_cal = fit_youden_cutoff(val_true, val_cal, thr)

        youden_cutoffs_raw[key] = round(float(y_cut_raw), 4)
        youden_cutoffs_cal[key] = round(float(y_cut_cal), 4)

        screening_summary[key] = {
            "threshold": thr,
            "val_roc_auc_raw": round(val_auc_raw, 6) if np.isfinite(val_auc_raw) else None,
            "val_roc_auc_calibrated": round(val_auc_cal, 6) if np.isfinite(val_auc_cal) else None,
            "test_roc_auc_raw": round(test_auc_raw, 6) if np.isfinite(test_auc_raw) else None,
            "test_roc_auc_calibrated": round(test_auc_cal, 6) if np.isfinite(test_auc_cal) else None,
            "val_raw_fixed": compute_binary_screening_metrics(val_true, val_raw, thr, thr),
            "val_calibrated_fixed": compute_binary_screening_metrics(val_true, val_cal, thr, thr),
            "val_youden_raw": val_youden_raw,
            "val_youden_calibrated": val_youden_cal,
            "test_raw_fixed": compute_binary_screening_metrics(test_true, test_raw, thr, thr),
            "test_calibrated_fixed": compute_binary_screening_metrics(test_true, test_cal, thr, thr),
            "test_youden_raw": compute_binary_screening_metrics(test_true, test_raw, thr, y_cut_raw),
            "test_youden_calibrated": compute_binary_screening_metrics(test_true, test_cal, thr, y_cut_cal),
        }

    payload: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": resolved_ckpt,
        "protocol": {
            "clip_mode": f"{args.num_clips}_clip_mean_clamped",
            "num_clips": int(args.num_clips),
            "num_frames": 32,
            "stride": 2,
            "image_size": 112,
            "clip_min": CLIP_MIN,
            "clip_max": CLIP_MAX,
            "normalization": {"mean": ECHO_MEAN, "std": ECHO_STD},
            "calibration_fit_split": "VAL",
            "evaluation_split": "TEST",
            "matched_inference": True,
        },
        "n_val": int(len(val_preds_df)),
        "n_test": int(len(test_preds_df)),
        "elapsed_seconds": round(elapsed, 2),
        "calibration_params": {
            "slope": round(float(slope), 6),
            "intercept": round(float(intercept), 6),
            "clip_min": CLIP_MIN,
            "clip_max": CLIP_MAX,
            "formula": "EF_cal = clip(slope * EF_raw + intercept, 10.0, 85.0)",
        },
        "youden_cutoffs_raw": youden_cutoffs_raw,
        "youden_cutoffs_calibrated": youden_cutoffs_cal,
        "val_metrics": {
            "raw": compute_regression_summary(val_true, val_raw),
            "calibrated": compute_regression_summary(val_true, val_cal),
        },
        "test_metrics": {
            "raw": compute_regression_summary(test_true, test_raw),
            "calibrated": compute_regression_summary(test_true, test_cal),
        },
        "screening": screening_summary,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    json_path = os.path.join(args.output_dir, "calibration_4clip.json")
    val_csv_path = os.path.join(args.output_dir, "val_predictions_4clip.csv")
    test_csv_path = os.path.join(args.output_dir, "test_predictions_4clip.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    val_preds_df.to_csv(val_csv_path, index=False)
    test_preds_df.to_csv(test_csv_path, index=False)

    print("\n" + "=" * 76)
    print("  CALIBRATION SUMMARY (Fitted on VAL, Zero-Shot on Blind TEST)")
    print("=" * 76)
    print(f"  OLS Fit (VAL, N={payload['n_val']}): slope={slope:.6f}, intercept={intercept:.6f}")
    tm_r = payload["test_metrics"]["raw"]
    tm_c = payload["test_metrics"]["calibrated"]
    print(f"  TEST Raw  (N={tm_r['n']}): MAE={tm_r['mae']:.3f}% | RMSE={tm_r['rmse']:.3f}% | Bias={tm_r['bias']:+.3f}% | LoA=[{tm_r['loa_lower']:.2f}, {tm_r['loa_upper']:.2f}]")
    print(f"  TEST Cal  (N={tm_c['n']}): MAE={tm_c['mae']:.3f}% | RMSE={tm_c['rmse']:.3f}% | Bias={tm_c['bias']:+.3f}% | LoA=[{tm_c['loa_lower']:.2f}, {tm_c['loa_upper']:.2f}]")
    for key, s in screening_summary.items():
        tr = s["test_raw_fixed"]
        ty = s["test_youden_raw"]
        print(
            f"  {key:<8} | AUC={s['test_roc_auc_raw']:.4f} | "
            f"Raw Sens/Spec={tr['sensitivity']*100:.1f}%/{tr['specificity']*100:.1f}% | "
            f"VAL-Youden ({ty['cutoff']:.2f}%) Sens/Spec={ty['sensitivity']*100:.1f}%/{ty['specificity']*100:.1f}%"
        )
    print("=" * 76)
    print(f"[*] Exported: {json_path}")
    print(f"[*] Exported: {val_csv_path}")
    print(f"[*] Exported: {test_csv_path}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Matched 4-clip OLS calibration and Youden ROC screening evaluation."
    )
    parser.add_argument("--checkpoint", type=str, default="best_r2plus1d_lvef.pt")
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--num_clips", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_samples", type=int, default=0, help="0 = full VAL and TEST splits.")
    parser.add_argument("--no_amp", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_calibration_and_roc(parse_args())

