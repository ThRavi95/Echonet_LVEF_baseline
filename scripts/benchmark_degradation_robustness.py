"""
Ultrasound Degradation Robustness Benchmarking Pipeline (Objective 1)
======================================================================
Inference-only robustness benchmark using a frozen R(2+1)D-18 checkpoint
across standardized, physically grounded ultrasound degradation regimes:

  • clean            (Baseline, uncorrupted [0, 1] clips)
  • speckle_mild     (Multiplicative Gaussian speckle, σ=0.05)
  • speckle_moderate (Multiplicative Gaussian speckle, σ=0.10)
  • speckle_severe   (Multiplicative Gaussian speckle, σ=0.20)
  • acoustic_shadow  (Apex-originating 75% sector cone attenuation)
  • frame_drop_25    (25% temporal frame freeze dropout)
  • frame_drop_50    (50% temporal frame freeze dropout)
  • compound_pocus   (Combined speckle + shadow + frame dropout)

Strict Pre-Normalization Pipeline:
  raw [0.0, 1.0] clip -> degradation in [0.0, 1.0] -> clamp [0.0, 1.0]
  -> z-score standardization (x - 0.12) / 0.18 -> frozen model inference.

Uses DataLoader (num_workers, pin_memory), torch.no_grad(), and CUDA AMP
(torch.amp.autocast) for fast full TEST-split (N=1,277) evaluation.

Outputs:
  - <output_dir>/degradation_metrics.json
  - <output_dir>/degradation_robustness.png

Usage:
  python scripts/benchmark_degradation_robustness.py \\
      --checkpoint best_r2plus1d_lvef.pt \\
      --data_dir /kaggle/input/echonet-dynamic \\
      --output_dir outputs \\
      --batch_size 8 \\
      --num_workers 4 \\
      --num_clips 4
"""
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    from scipy.stats import pearsonr, wilcoxon
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

# Ensure repository root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.degradation import (
    DEFAULT_REGIMES,
    DEGRADATION_REGIMES,
    ECHO_MEAN,
    ECHO_STD,
    UltrasoundDegradation,
)
from src.data.io import load_multiclip_video
from src.data.parser import EchoNetParser
from src.models.r2plus1d import EchoNetR2Plus1D


# ---------------------------------------------------------------------------
# Dataset & Model Discovery Helpers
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
    """Resolve checkpoint path, checking repo root fallback if needed."""
    candidates = [checkpoint_arg]
    if checkpoint_arg == "outputs/best_r2plus1d_lvef.pt":
        candidates.append("best_r2plus1d_lvef.pt")
    elif checkpoint_arg == "best_r2plus1d_lvef.pt":
        candidates.append("outputs/best_r2plus1d_lvef.pt")
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"Checkpoint file not found (tried: {candidates})."
    )


def load_frozen_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    """Load EchoNetR2Plus1D in strict eval/frozen inference mode."""
    resolved = resolve_checkpoint_path(checkpoint_path)
    model = EchoNetR2Plus1D(pretrained=False)
    try:
        checkpoint = torch.load(resolved, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(resolved, map_location=device)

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
    for param in model.parameters():
        param.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# Raw [0, 1] Multi-Clip Dataset (Pre-Degradation, Pre-Normalization)
# ---------------------------------------------------------------------------

class RawEchoNetMultiClipDataset(Dataset):
    """
    Loads raw unnormalized [0.0, 1.0] multi-clip tensors (K, T, H, W, 3) once
    per video so all degradation regimes are applied strictly BEFORE EchoNet
    z-score standardization ``(x - 0.12) / 0.18``.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        videos_dir: str,
        num_clips: int = 4,
        num_frames: int = 32,
        frame_stride: int = 2,
        image_size: int = 112,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.videos_dir = videos_dir
        self.num_clips = num_clips
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.image_size = image_size

        self._build_disk_index()
        initial_count = len(self.df)
        self.df["resolved_video_path"] = self.df["FileName"].apply(self._resolve_path)
        self.df = self.df[self.df["resolved_video_path"] != ""].reset_index(drop=True)
        dropped = initial_count - len(self.df)
        if dropped > 0:
            print(
                f"[Dataset] Verified {len(self.df)}/{initial_count} videos on disk "
                f"({dropped} missing or empty files dropped)."
            )

    def _build_disk_index(self) -> None:
        self.disk_files: Dict[str, str] = {}
        if os.path.exists(self.videos_dir):
            try:
                for entry in os.scandir(self.videos_dir):
                    if entry.is_file():
                        self.disk_files[entry.name.lower()] = entry.path
            except Exception:
                pass

    def _resolve_path(self, filename: str) -> str:
        s = str(filename).strip()
        base = os.path.splitext(s)[0].strip()
        candidates = [
            s.lower(),
            f"{base}.avi".lower(),
            f"{base}.npy".lower(),
            f"{base}.mp4".lower(),
        ]
        for c in candidates:
            if c in self.disk_files:
                path = self.disk_files[c]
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
        filename = str(row["FileName"])
        video_path = str(row["resolved_video_path"])

        # Load raw [0.0, 1.0] float32 clips using mean=0.0, std=1.0 (no z-scoring)
        raw_clips = load_multiclip_video(
            video_path,
            num_clips=self.num_clips,
            clip_len=self.num_frames,
            stride=self.frame_stride,
            target_size=self.image_size,
            mean=0.0,
            std=1.0,
        )
        raw_clips = np.clip(raw_clips, 0.0, 1.0).astype(np.float32)

        return {
            "clips": torch.from_numpy(np.ascontiguousarray(raw_clips)),  # (K, T, H, W, 3)
            "ef": torch.tensor(float(row["EF"]), dtype=torch.float32),
            "filename": filename,
        }


# ---------------------------------------------------------------------------
# Metrics & Statistical Testing
# ---------------------------------------------------------------------------

def _safe_pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    if float(np.std(y_true)) == 0.0 or float(np.std(y_pred)) == 0.0:
        return 0.0
    if _HAS_SCIPY:
        r_val, _ = pearsonr(y_true, y_pred)
        return float(r_val) if np.isfinite(r_val) else 0.0
    corr = np.corrcoef(y_true, y_pred)[0, 1]
    return float(corr) if np.isfinite(corr) else 0.0


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot == 0.0:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))


def _safe_wilcoxon_p(abs_err_deg: np.ndarray, abs_err_clean: np.ndarray) -> Optional[float]:
    if not _HAS_SCIPY or len(abs_err_deg) == 0:
        return None
    diffs = abs_err_deg - abs_err_clean
    if np.allclose(diffs, 0.0):
        return 1.0
    try:
        res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        p_val = float(res.pvalue)
        return p_val if np.isfinite(p_val) else None
    except ValueError:
        return None


def compute_regime_metrics(
    targets: np.ndarray,
    preds_by_regime: Dict[str, np.ndarray],
    regimes: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Compute MAE, RMSE, Pearson r, R2, ΔMAE, and paired Wilcoxon p-value."""
    results: Dict[str, Dict[str, Any]] = {}
    clean_preds = preds_by_regime.get("clean")
    clean_abs_err = np.abs(clean_preds - targets) if clean_preds is not None else None
    clean_mae = float(np.mean(clean_abs_err)) if clean_abs_err is not None and len(clean_abs_err) > 0 else 0.0

    for regime in regimes:
        preds = preds_by_regime[regime]
        errs = preds - targets
        abs_errs = np.abs(errs)
        mae = float(np.mean(abs_errs)) if len(abs_errs) > 0 else 0.0
        rmse = float(np.sqrt(np.mean(errs ** 2))) if len(errs) > 0 else 0.0
        r_val = _safe_pearson_r(targets, preds)
        r2_val = _safe_r2(targets, preds)
        delta_mae = mae - clean_mae if clean_abs_err is not None else 0.0

        if regime == "clean":
            p_val: Optional[float] = 1.0
        elif clean_abs_err is not None:
            p_val = _safe_wilcoxon_p(abs_errs, clean_abs_err)
        else:
            p_val = None

        results[regime] = {
            "label": DEGRADATION_REGIMES[regime]["label"],
            "n_samples": int(len(targets)),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "pearson_r": round(r_val, 4),
            "r2": round(r2_val, 4),
            "delta_mae": round(delta_mae, 4),
            "wilcoxon_p_value": round(p_val, 8) if p_val is not None else None,
            "mean_abs_err_diff_vs_clean": round(
                float(np.mean(abs_errs - clean_abs_err)) if clean_abs_err is not None and len(abs_errs) > 0 else 0.0,
                4,
            ),
        }
    return results


# ---------------------------------------------------------------------------
# Core Inference Engine (Shared by CLI & Unit Smoke Test)
# ---------------------------------------------------------------------------

def evaluate_regimes(
    model: nn.Module,
    dataloader: DataLoader,
    regimes: Sequence[str],
    device: torch.device,
    seed: int = 42,
    use_amp: bool = True,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """
    Run paired, inference-only robustness evaluation across ``regimes``.

    Strictly enforces:
      raw [0.0, 1.0] clips -> degrade in [0.0, 1.0] -> clamp [0.0, 1.0]
      -> (x - 0.12) / 0.18 -> frozen model forward pass under torch.no_grad().
    """
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")

    all_targets: List[np.ndarray] = []
    all_preds: Dict[str, List[np.ndarray]] = {r: [] for r in regimes}

    iterator = tqdm(dataloader, desc="Benchmarking Regimes") if show_progress else dataloader

    with torch.no_grad():
        for batch in iterator:
            # raw_clips: (B, K, T, H, W, C) in [0.0, 1.0]
            raw_clips_batch = batch["clips"].numpy()
            targets_batch = batch["ef"].numpy().astype(np.float64)
            filenames = list(batch["filename"])

            bsz, num_clips = raw_clips_batch.shape[0], raw_clips_batch.shape[1]
            all_targets.append(targets_batch)

            for regime in regimes:
                norm_clips_list: List[np.ndarray] = []
                for i in range(bsz):
                    fname = filenames[i]
                    video_raw = raw_clips_batch[i]  # (K, T, H, W, C) in [0, 1]
                    for k in range(num_clips):
                        clip_id = f"{fname}::clip{k}"
                        degrader = UltrasoundDegradation.for_video(
                            base_seed=seed,
                            video_id=clip_id,
                            regime=regime,
                        )
                        # Enforces: validate [0,1] -> degrade -> clamp [0,1] -> z-score
                        norm_clip = degrader.degrade_and_normalize(
                            video_raw[k],
                            regime=regime,
                            mean=ECHO_MEAN,
                            std=ECHO_STD,
                        )
                        # (T, H, W, C) -> (C, T, H, W)
                        norm_clips_list.append(
                            np.ascontiguousarray(norm_clip.transpose(3, 0, 1, 2))
                        )

                flat_np = np.stack(norm_clips_list, axis=0)  # (B*K, C, T, H, W)
                flat_tensor = torch.from_numpy(flat_np).float()
                if device.type == "cuda":
                    flat_tensor = flat_tensor.pin_memory().to(device, non_blocking=True)
                else:
                    flat_tensor = flat_tensor.to(device)

                if amp_enabled:
                    with torch.amp.autocast("cuda"):
                        flat_preds = model(flat_tensor)
                else:
                    flat_preds = model(flat_tensor)

                clip_preds = flat_preds.float().view(bsz, num_clips).mean(dim=1)
                all_preds[regime].append(clip_preds.cpu().numpy().astype(np.float64))

    targets_arr = np.concatenate(all_targets, axis=0) if all_targets else np.array([], dtype=np.float64)
    preds_by_regime = {
        r: (np.concatenate(v, axis=0) if v else np.array([], dtype=np.float64))
        for r, v in all_preds.items()
    }

    metrics = compute_regime_metrics(targets_arr, preds_by_regime, regimes)
    return {
        "n_samples": int(len(targets_arr)),
        "regimes": metrics,
        "predictions_summary": {
            r: {
                "mean_pred": round(float(np.mean(p)), 4) if len(p) else 0.0,
                "std_pred": round(float(np.std(p)), 4) if len(p) else 0.0,
            }
            for r, p in preds_by_regime.items()
        },
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_degradation_robustness(
    metrics_by_regime: Dict[str, Dict[str, Any]],
    regimes: Sequence[str],
    output_path: str,
) -> None:
    """Save a clean 2-panel robustness summary plot (MAE/ΔMAE and RMSE/Pearson r)."""
    labels = [metrics_by_regime[r]["label"] for r in regimes]
    maes = [metrics_by_regime[r]["mae"] for r in regimes]
    rmses = [metrics_by_regime[r]["rmse"] for r in regimes]
    rs = [metrics_by_regime[r]["pearson_r"] for r in regimes]
    delta_maes = [metrics_by_regime[r]["delta_mae"] for r in regimes]

    x = np.arange(len(regimes))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    # Panel 1: MAE bar chart with clean baseline reference and ΔMAE tags
    colors = ["#2E7D32" if r == "clean" else "#1565C0" for r in regimes]
    if "compound_pocus" in regimes:
        colors[list(regimes).index("compound_pocus")] = "#C62828"

    bars = ax1.bar(x, maes, color=colors, alpha=0.88, edgecolor="#1F2937", linewidth=0.7)
    if "clean" in metrics_by_regime:
        clean_mae = metrics_by_regime["clean"]["mae"]
        ax1.axhline(clean_mae, color="#2E7D32", linestyle="--", linewidth=1.2, label=f"Clean MAE ({clean_mae:.2f}%)")
        ax1.legend(loc="upper left", fontsize=8.5)

    for idx, (bar, d_mae) in enumerate(zip(bars, delta_maes)):
        h = bar.get_height()
        txt = f"{h:.2f}%" if regimes[idx] == "clean" else f"{h:.2f}%\n({d_mae:+.2f})"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(maes, default=1.0) * 0.02,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#111827",
        )

    ax1.set_title("LVEF Prediction MAE Under Acoustic Degradation", fontsize=11, fontweight="bold")
    ax1.set_ylabel("MAE (LVEF %)", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylim(0, max(maes, default=1.0) * 1.24 + 0.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.55)

    # Panel 2: RMSE (line) + Pearson r (secondary y-axis)
    l1 = ax2.plot(x, rmses, marker="o", linewidth=2.0, color="#D97706", label="RMSE (%)")
    ax2.set_ylabel("RMSE (LVEF %)", fontsize=10, color="#B45309")
    ax2.tick_params(axis="y", labelcolor="#B45309")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax2.set_title("RMSE & Pearson r Across Degradation Regimes", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.55)

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(x, rs, marker="s", linestyle="--", linewidth=1.8, color="#6D28D9", label="Pearson r")
    ax2_r.set_ylabel("Pearson r", fontsize=10, color="#5B21B6")
    ax2_r.tick_params(axis="y", labelcolor="#5B21B6")
    ax2_r.set_ylim(min(0.0, min(rs, default=0.0) - 0.1), 1.05)

    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------

def run_robustness_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("  EchoNet-Dynamic Objective 1: Ultrasound Degradation Robustness Benchmark")
    print("  Pre-Normalization Pipeline: [0, 1] Degrade -> Clamp [0, 1] -> Z-Score")
    print("=" * 80)

    device = torch.device(
        args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    )
    use_amp = (not args.no_amp) and device.type == "cuda"
    print(f"[*] Device: {device} | CUDA AMP: {use_amp} | Seed: {args.seed}")

    if args.regimes:
        regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
        for r in regimes:
            if r not in DEGRADATION_REGIMES:
                raise ValueError(f"Unknown regime {r!r}. Valid options: {DEFAULT_REGIMES}")
    else:
        regimes = list(DEFAULT_REGIMES)

    # 1. Discover dataset
    file_list_csv, vol_tracings_csv, videos_dir = find_dataset_components(args.data_dir)
    parser = EchoNetParser(file_list_csv=file_list_csv, volume_tracings_csv=vol_tracings_csv)
    split_df = parser.get_split(args.split)
    if args.max_samples and args.max_samples > 0:
        split_df = split_df.iloc[: args.max_samples]
    print(f"[*] Split: {args.split} | Requested samples: {len(split_df)} | Clips/video: {args.num_clips}")

    # 2. Build DataLoader (raw [0, 1] clips, decoded once per video)
    dataset = RawEchoNetMultiClipDataset(
        df=split_df,
        videos_dir=videos_dir,
        num_clips=args.num_clips,
        num_frames=args.num_frames,
        frame_stride=args.stride,
        image_size=args.image_size,
    )
    if len(dataset) == 0:
        raise RuntimeError("No valid videos found for benchmarking.")

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # 3. Load frozen checkpoint
    resolved_ckpt = resolve_checkpoint_path(args.checkpoint)
    print(f"[*] Loading frozen checkpoint: {resolved_ckpt}")
    model = load_frozen_model(resolved_ckpt, device)

    # 4. Run benchmark
    t0 = time.time()
    eval_out = evaluate_regimes(
        model=model,
        dataloader=dataloader,
        regimes=regimes,
        device=device,
        seed=args.seed,
        use_amp=use_amp,
        show_progress=True,
    )
    elapsed = time.time() - t0

    # 5. Print summary table
    print("\n" + "=" * 98)
    print(
        f"{'Regime':<18} | {'MAE':>7} | {'RMSE':>7} | {'r':>7} | {'R2':>7} | {'ΔMAE':>8} | {'Wilcoxon p':>12}"
    )
    print("-" * 98)
    for r in regimes:
        m = eval_out["regimes"][r]
        p_str = f"{m['wilcoxon_p_value']:.3e}" if m["wilcoxon_p_value"] is not None else "N/A"
        print(
            f"{r:<18} | {m['mae']:>6.2f}% | {m['rmse']:>6.2f}% | "
            f"{m['pearson_r']:>7.4f} | {m['r2']:>7.4f} | {m['delta_mae']:>+7.2f}% | {p_str:>12}"
        )
    print("=" * 98)
    print(f"[*] Completed {eval_out['n_samples']} videos × {len(regimes)} regimes in {elapsed:.1f}s")

    # 6. Save JSON & plot
    os.makedirs(args.output_dir, exist_ok=True)
    report: Dict[str, Any] = {
        "benchmark_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": resolved_ckpt,
        "split": args.split,
        "n_samples": eval_out["n_samples"],
        "num_clips": args.num_clips,
        "num_frames": args.num_frames,
        "stride": args.stride,
        "image_size": args.image_size,
        "seed": args.seed,
        "normalization": {"mean": ECHO_MEAN, "std": ECHO_STD},
        "pre_normalization_degradation": True,
        "elapsed_seconds": round(elapsed, 2),
        "regimes": eval_out["regimes"],
        "predictions_summary": eval_out["predictions_summary"],
    }

    metrics_path = os.path.join(args.output_dir, "degradation_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[*] Metrics saved to: {metrics_path}")

    plot_path = os.path.join(args.output_dir, "degradation_robustness.png")
    plot_degradation_robustness(eval_out["regimes"], regimes, plot_path)
    print(f"[*] Plot saved to:    {plot_path}")

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EchoNet Objective 1 Ultrasound Degradation Robustness Benchmark"
    )
    parser.add_argument("--checkpoint", type=str, default="best_r2plus1d_lvef.pt")
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--split", type=str, default="TEST")
    parser.add_argument(
        "--regimes",
        type=str,
        default="",
        help="Comma-separated list of regimes (default: all 8 standardized regimes).",
    )
    parser.add_argument("--num_clips", type=int, default=4)
    parser.add_argument("--num_frames", type=int, default=32)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--image_size", type=int, default=112)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=0, help="0 = full split.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no_amp", action="store_true", help="Disable CUDA AMP autocast.")
    return parser.parse_args()


if __name__ == "__main__":
    run_robustness_benchmark(parse_args())
