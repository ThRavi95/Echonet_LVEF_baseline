"""
Joint Ultrasound Degradation + Faithful XAI Evaluation Pipeline
===============================================================
Evaluates the frozen R(2+1)D-18 checkpoint on a stratified EchoNet-Dynamic
TEST subset across core clinical degradation regimes:
  - clean
  - speckle_severe
  - acoustic_shadow
  - frame_drop_50
  - compound_pocus

Strict Physics & Protocol Guarantees:
  - All degradations are applied strictly in unnormalized [0.0, 1.0] space via
    `src/data/degradation.py` BEFORE `(x - 0.12) / 0.18` standardization.
  - Explanations use `dir_layercam` on `backbone.layer3` on a single
    phase-aligned 32-frame clip (stride=2) centered around ED and ES.
  - Clip protocol is logged explicitly in `outputs/joint_degradation_xai.json`.

Records jointly for each regime:
  - LVEF MAE, RMSE, ΔMAE
  - LV Cavity IoU, Dice, Pointing Game accuracy, Energy Fraction
  - Myocardial Wall (+6px) IoU, Dice, Pointing Game accuracy, Energy Fraction
  - `border_peak_rate` (peak within 4px of frame edge)
  - `out_of_fan_peak_rate` (peak where raw.max(axis=(0, 3)) <= 0.02)

Usage:
  python scripts/evaluate_joint_degradation_xai.py \\
      --checkpoint best_r2plus1d_lvef.pt \\
      --data_dir /kaggle/input/echonet-dynamic \\
      --output_dir outputs \\
      --max_samples 250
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
from tqdm import tqdm

# Ensure repository root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.evaluate_xai_fidelity import (
    compute_peak_artifact_flags,
    find_dataset_components,
    interpolate_temporal_slice,
    load_model_checkpoint,
    resolve_video_file_path,
)
from src.data.degradation import (
    DEGRADATION_REGIMES,
    ECHO_MEAN,
    ECHO_STD,
    UltrasoundDegradation,
    normalize_echonet,
)
from src.data.io import get_video_total_frames, load_video_clip
from src.data.parser import EchoNetParser
from src.data.rasterizer import rasterize_lv_mask
from src.metrics.explainability import GradCAM3D
from src.metrics.iou import build_myocardial_ring_mask, compute_comprehensive_fidelity_metrics

JOINT_REGIMES: Tuple[str, ...] = (
    "clean",
    "speckle_severe",
    "acoustic_shadow",
    "frame_drop_50",
    "compound_pocus",
)


def stratified_subset(df: pd.DataFrame, max_samples: int, seed: int = 42) -> pd.DataFrame:
    """
    Deterministically select a proportionally EF-stratified subset across:
      - reduced: EF < 40%
      - mild:    40% <= EF < 50%
      - normal:  EF >= 50%
    If `max_samples <= 0` or `max_samples >= len(df)`, returns the full dataframe.
    """
    if max_samples <= 0 or max_samples >= len(df):
        return df.copy().reset_index(drop=True)

    rng = np.random.default_rng(seed)
    work = df.copy().reset_index(drop=True)
    efs = work["EF"].to_numpy(dtype=np.float64)
    strata_masks = {
        "reduced": efs < 40.0,
        "mild": (efs >= 40.0) & (efs < 50.0),
        "normal": efs >= 50.0,
    }

    counts = {k: int(np.sum(m)) for k, m in strata_masks.items()}
    total = sum(counts.values())
    targets = {
        k: max(1 if counts[k] > 0 else 0, int(round(max_samples * counts[k] / max(total, 1))))
        for k in strata_masks
    }
    # Cap at available per stratum
    for k in targets:
        targets[k] = min(targets[k], counts[k])

    # Adjust rounding drift to match exact max_samples
    while sum(targets.values()) > max_samples:
        largest = max(targets.keys(), key=lambda k: targets[k])
        targets[largest] -= 1
    while sum(targets.values()) < max_samples:
        growable = [k for k in targets if targets[k] < counts[k]]
        if not growable:
            break
        best = max(growable, key=lambda k: counts[k] - targets[k])
        targets[best] += 1

    chosen_indices: List[int] = []
    for k, mask in strata_masks.items():
        idxs = np.flatnonzero(mask)
        if targets[k] > 0:
            picked = rng.choice(idxs, size=targets[k], replace=False)
            chosen_indices.extend(picked.tolist())

    chosen_indices.sort()
    return work.iloc[chosen_indices].reset_index(drop=True)


def extract_raw_phase_aligned_clip(
    video_path: str,
    ed_frame: int,
    es_frame: int,
    num_frames: int = 32,
    stride: int = 2,
    target_size: int = 112,
) -> Tuple[np.ndarray, int, float, int]:
    """
    Extract an unnormalized [0.0, 1.0] (T, H, W, 3) clip temporally aligned
    around ED and ES so degradations can be applied strictly before z-scoring.
    """
    total_frames = get_video_total_frames(video_path)
    span = num_frames * stride

    mid_frame = (ed_frame + es_frame) // 2
    ideal_start = mid_frame - span // 2

    if total_frames <= span:
        start_frame = 0
    else:
        start_frame = max(0, min(ideal_start, total_frames - span))

    ed_offset = ed_frame - start_frame
    if ed_offset % stride != 0 and start_frame > 0:
        start_frame -= 1
    elif ed_offset % stride != 0 and (start_frame + span) < total_frames:
        start_frame += 1

    # Load directly in [0.0, 1.0] space (mean=0.0, std=1.0)
    raw_clip = load_video_clip(
        video_path=video_path,
        start_frame=start_frame,
        num_frames=num_frames,
        stride=stride,
        target_size=target_size,
        mean=0.0,
        std=1.0,
    )
    raw_clip = np.clip(raw_clip, 0.0, 1.0).astype(np.float32)

    t_ed_idx = int(np.clip((ed_frame - start_frame) // stride, 0, num_frames - 1))
    t_es_idx = float(np.clip((es_frame - start_frame) / float(stride), 0.0, num_frames - 1.0))

    return raw_clip, t_ed_idx, t_es_idx, start_frame


def _resolve_checkpoint(checkpoint_arg: str) -> str:
    candidates = [checkpoint_arg]
    if checkpoint_arg == "outputs/best_r2plus1d_lvef.pt":
        candidates.append("best_r2plus1d_lvef.pt")
    elif checkpoint_arg == "best_r2plus1d_lvef.pt":
        candidates.append("outputs/best_r2plus1d_lvef.pt")
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Checkpoint not found (tried: {candidates}).")


def _aggregate_regime_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {}
    arr = lambda k: np.array([r[k] for r in records], dtype=np.float64)
    errs = arr("EF_Abs_Error")
    return {
        "n_samples": len(records),
        "mae": round(float(np.mean(errs)), 4),
        "rmse": round(float(np.sqrt(np.mean(errs ** 2))), 4),
        "cavity_iou": round(float(np.mean(arr("Mean_IoU"))), 4),
        "cavity_dice": round(float(np.mean(arr("Mean_Dice"))), 4),
        "cavity_pointing_game": round(float(np.mean(arr("Mean_Pointing_Hit"))), 4),
        "cavity_energy_fraction": round(float(np.mean(arr("Mean_Energy_Fraction"))), 4),
        "wall_iou": round(float(np.mean(arr("Mean_Wall_IoU"))), 4),
        "wall_dice": round(float(np.mean(arr("Mean_Wall_Dice"))), 4),
        "wall_pointing_game": round(float(np.mean(arr("Mean_Wall_Pointing_Hit"))), 4),
        "wall_energy_fraction": round(float(np.mean(arr("Mean_Wall_Energy_Fraction"))), 4),
        "border_peak_rate": round(float(np.mean(arr("Mean_Border_Peak"))), 4),
        "out_of_fan_peak_rate": round(float(np.mean(arr("Mean_Out_Of_Fan_Peak"))), 4),
    }


def run_joint_degradation_xai(args: argparse.Namespace) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("  EchoNet-Dynamic Joint Degradation + Faithful XAI (dir_layercam) Benchmark")
    print("  Pre-Normalization Pipeline: [0, 1] Degrade -> Clamp [0, 1] -> Z-Score")
    print("=" * 78)

    device = torch.device(
        args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    )
    regimes: Sequence[str] = (
        [r.strip() for r in args.regimes.split(",") if r.strip()]
        if args.regimes
        else list(JOINT_REGIMES)
    )
    for r in regimes:
        if r not in DEGRADATION_REGIMES:
            raise ValueError(f"Unknown regime {r!r}. Valid: {list(DEGRADATION_REGIMES.keys())}")

    file_list_csv, vol_tracings_csv, videos_dir = find_dataset_components(args.data_dir)
    if not vol_tracings_csv or not os.path.exists(vol_tracings_csv):
        raise FileNotFoundError("VolumeTracings.csv is required for LV mask fidelity metrics.")

    parser = EchoNetParser(file_list_csv=file_list_csv, volume_tracings_csv=vol_tracings_csv)
    test_df = parser.get_split("TEST")
    eval_df = stratified_subset(test_df, max_samples=args.max_samples, seed=args.seed)

    print(f"[*] Device: {device} | Stratified TEST subset: {len(eval_df)}/{len(test_df)}")
    print(f"[*] Regimes: {list(regimes)}")

    resolved_ckpt = _resolve_checkpoint(args.checkpoint)
    print(f"[*] Loading frozen checkpoint: {resolved_ckpt}")
    model = load_model_checkpoint(resolved_ckpt, device)

    grad_cam = GradCAM3D(
        model=model,
        target_layer=args.target_layer,
        cam_mode=args.cam_mode,
        dir_threshold=args.dir_threshold,
    )

    records_by_regime: Dict[str, List[Dict[str, Any]]] = {r: [] for r in regimes}
    skipped = 0
    t0 = time.time()

    try:
        for _, row in tqdm(eval_df.iterrows(), total=len(eval_df), desc="Joint Deg + XAI"):
            filename = str(row["FileName"])
            true_ef = float(row["EF"])

            video_path = resolve_video_file_path(videos_dir, filename)
            if not video_path:
                skipped += 1
                continue

            ed_frame, es_frame = parser.get_cardiac_phase_frames(filename)
            if ed_frame is None or es_frame is None:
                skipped += 1
                continue

            ed_coords = parser.get_tracing_coordinates(filename, ed_frame)
            es_coords = parser.get_tracing_coordinates(filename, es_frame)
            if not ed_coords or not es_coords:
                skipped += 1
                continue

            ed_mask = rasterize_lv_mask(
                ed_coords["x1"], ed_coords["y1"], ed_coords["x2"], ed_coords["y2"],
                orig_shape=(112, 112), target_shape=(112, 112),
            )
            es_mask = rasterize_lv_mask(
                es_coords["x1"], es_coords["y1"], es_coords["x2"], es_coords["y2"],
                orig_shape=(112, 112), target_shape=(112, 112),
            )
            if ed_mask.sum() == 0 or es_mask.sum() == 0:
                skipped += 1
                continue

            ed_wall = build_myocardial_ring_mask(ed_mask, dilation_px=6)
            es_wall = build_myocardial_ring_mask(es_mask, dilation_px=6)

            try:
                raw_clip, t_ed, t_es, start_frame = extract_raw_phase_aligned_clip(
                    video_path=video_path,
                    ed_frame=ed_frame,
                    es_frame=es_frame,
                    num_frames=32,
                    stride=2,
                    target_size=112,
                )
            except Exception:
                skipped += 1
                continue

            for regime in regimes:
                if regime == "clean":
                    deg_raw = raw_clip
                else:
                    degrader = UltrasoundDegradation.for_video(
                        base_seed=args.seed,
                        video_id=filename,
                        regime=regime,
                    )
                    # Strictly in [0.0, 1.0] space BEFORE standardization
                    deg_raw = degrader.apply_regime(raw_clip, regime=regime)

                # Standardize strictly AFTER degradation
                norm_clip = normalize_echonet(deg_raw, mean=ECHO_MEAN, std=ECHO_STD)
                video_tensor = (
                    torch.from_numpy(np.ascontiguousarray(norm_clip))
                    .permute(3, 0, 1, 2)
                    .unsqueeze(0)
                    .float()
                    .to(device)
                )

                heatmap_3d, pred_raw = grad_cam.generate_heatmap_with_prediction(
                    video_tensor,
                    cam_mode=args.cam_mode,
                    dir_threshold=args.dir_threshold,
                )
                pred_ef = float(np.clip(pred_raw, 10.0, 85.0))
                abs_err = abs(pred_ef - true_ef)

                # Fan mask computed from degraded [0, 1] clip actually seen by model
                fan_map = deg_raw.max(axis=(0, 3))
                hm_ed = heatmap_3d[t_ed].detach().cpu().numpy()
                hm_es = interpolate_temporal_slice(heatmap_3d, t_es)

                ed_cav = compute_comprehensive_fidelity_metrics(hm_ed, ed_mask, threshold=args.threshold)
                es_cav = compute_comprehensive_fidelity_metrics(hm_es, es_mask, threshold=args.threshold)
                ed_w = compute_comprehensive_fidelity_metrics(hm_ed, ed_wall, threshold=args.threshold)
                es_w = compute_comprehensive_fidelity_metrics(hm_es, es_wall, threshold=args.threshold)

                ed_flags = compute_peak_artifact_flags(hm_ed, fan_map, border_px=4, fan_threshold=0.02)
                es_flags = compute_peak_artifact_flags(hm_es, fan_map, border_px=4, fan_threshold=0.02)

                records_by_regime[regime].append({
                    "FileName": filename,
                    "True_EF": round(true_ef, 2),
                    "Pred_EF": round(pred_ef, 2),
                    "EF_Abs_Error": round(abs_err, 4),
                    "Mean_IoU": (ed_cav["iou"] + es_cav["iou"]) / 2.0,
                    "Mean_Dice": (ed_cav["dice"] + es_cav["dice"]) / 2.0,
                    "Mean_Pointing_Hit": (ed_cav["pointing_game_hit"] + es_cav["pointing_game_hit"]) / 2.0,
                    "Mean_Energy_Fraction": (ed_cav["energy_fraction"] + es_cav["energy_fraction"]) / 2.0,
                    "Mean_Wall_IoU": (ed_w["iou"] + es_w["iou"]) / 2.0,
                    "Mean_Wall_Dice": (ed_w["dice"] + es_w["dice"]) / 2.0,
                    "Mean_Wall_Pointing_Hit": (ed_w["pointing_game_hit"] + es_w["pointing_game_hit"]) / 2.0,
                    "Mean_Wall_Energy_Fraction": (ed_w["energy_fraction"] + es_w["energy_fraction"]) / 2.0,
                    "Mean_Border_Peak": (ed_flags["border_peak"] + es_flags["border_peak"]) / 2.0,
                    "Mean_Out_Of_Fan_Peak": (ed_flags["out_of_fan_peak"] + es_flags["out_of_fan_peak"]) / 2.0,
                })
    finally:
        grad_cam.remove_hooks()

    elapsed = time.time() - t0
    clean_summary = _aggregate_regime_records(records_by_regime.get("clean", []))

    regimes_out: Dict[str, Any] = {}
    for regime in regimes:
        recs = records_by_regime[regime]
        summary = _aggregate_regime_records(recs)
        if not summary:
            continue
        summary["label"] = DEGRADATION_REGIMES[regime]["label"]
        if clean_summary:
            summary["delta_mae"] = round(summary["mae"] - clean_summary["mae"], 4)
            summary["delta_cavity_iou"] = round(summary["cavity_iou"] - clean_summary["cavity_iou"], 4)
            summary["delta_wall_iou"] = round(summary["wall_iou"] - clean_summary["wall_iou"], 4)
            summary["delta_wall_pointing_game"] = round(
                summary["wall_pointing_game"] - clean_summary["wall_pointing_game"], 4
            )
        else:
            summary["delta_mae"] = 0.0
            summary["delta_cavity_iou"] = 0.0
            summary["delta_wall_iou"] = 0.0
            summary["delta_wall_pointing_game"] = 0.0

        summary["ef_strata"] = {
            "normal_ge_50": _aggregate_regime_records([r for r in recs if r["True_EF"] >= 50.0]),
            "mild_40_to_50": _aggregate_regime_records([r for r in recs if 40.0 <= r["True_EF"] < 50.0]),
            "reduced_lt_40": _aggregate_regime_records([r for r in recs if r["True_EF"] < 40.0]),
        }
        regimes_out[regime] = summary

    evaluated_n = len(next(iter(records_by_regime.values()), []))
    payload: Dict[str, Any] = {
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": resolved_ckpt,
        "split": "TEST",
        "stratified": bool(args.max_samples and args.max_samples > 0 and args.max_samples < len(test_df)),
        "requested_max_samples": int(args.max_samples),
        "evaluated_samples": int(evaluated_n),
        "skipped_samples": int(skipped),
        "seed": int(args.seed),
        "clip_protocol": "single_phase_aligned_clip_centered_ED_ES",
        "num_frames": 32,
        "stride": 2,
        "image_size": 112,
        "target_layer": args.target_layer,
        "cam_mode": args.cam_mode,
        "dir_threshold": float(args.dir_threshold),
        "binarization_threshold": float(args.threshold),
        "myocardial_dilation_px": 6,
        "pre_normalization_degradation": True,
        "normalization": {"mean": ECHO_MEAN, "std": ECHO_STD},
        "elapsed_seconds": round(elapsed, 2),
        "regimes": regimes_out,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, args.output_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 98)
    print(
        f"{'Regime':<16} | {'MAE':>6} | {'RMSE':>6} | {'CavIoU':>6} | "
        f"{'WallIoU':>7} | {'WallHit':>7} | {'Edge4px':>7} | {'OutFan':>6}"
    )
    print("-" * 98)
    for r in regimes:
        m = regimes_out.get(r)
        if not m:
            continue
        print(
            f"{r:<16} | {m['mae']:>5.2f}% | {m['rmse']:>5.2f}% | {m['cavity_iou']:>6.4f} | "
            f"{m['wall_iou']:>7.4f} | {m['wall_pointing_game']*100:>6.1f}% | "
            f"{m['border_peak_rate']*100:>6.2f}% | {m['out_of_fan_peak_rate']*100:>5.2f}%"
        )
    print("=" * 98)
    print(f"[*] Exported joint degradation + XAI results to: {out_path}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Joint Degradation + Faithful XAI (dir_layercam) Benchmark"
    )
    parser.add_argument("--checkpoint", type=str, default="best_r2plus1d_lvef.pt")
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--output_name", type=str, default="joint_degradation_xai.json")
    parser.add_argument(
        "--regimes",
        type=str,
        default="",
        help="Comma-separated regimes (default: clean,speckle_severe,acoustic_shadow,frame_drop_50,compound_pocus).",
    )
    parser.add_argument("--max_samples", type=int, default=250, help="0 = full TEST split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target_layer", type=str, default="layer3", choices=["layer3", "layer4"])
    parser.add_argument(
        "--cam_mode",
        type=str,
        default="dir_layercam",
        choices=["dir_layercam", "relu", "abs", "neg_relu"],
    )
    parser.add_argument("--dir_threshold", type=float, default=50.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


if __name__ == "__main__":
    run_joint_degradation_xai(parse_args())

