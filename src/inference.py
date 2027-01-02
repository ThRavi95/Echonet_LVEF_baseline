"""
EchoNet-Dynamic LVEF Inference & Explainability Pipeline
========================================================
Provides deterministic matched 4-clip inference, single-clip Directional
LayerCAM (`dir_layercam` on `layer3`) spatiotemporal explainability,
dynamic VAL-fitted calibration loading, lightweight input sector/quality
gating, and research-safe diagnostic report generation from a trained
R(2+1)D-18 checkpoint.

No synthetic fallbacks. A FileNotFoundError is raised if the checkpoint is absent.
"""
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.clinical.report import ClinicalReportGenerator
from src.config import VideoConfig
from src.data.degradation import DEGRADATION_REGIMES, UltrasoundDegradation, normalize_echonet
from src.data.io import get_video_total_frames, load_multiclip_video, load_video_clip
from src.metrics.explainability import GradCAM3D
from src.models.r2plus1d import EchoNetR2Plus1D

CLIP_MIN: float = 10.0
CLIP_MAX: float = 85.0
_REPO_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CALIBRATION_PATH: str = os.path.join(_REPO_ROOT, "outputs", "calibration_4clip.json")


def _compute_multiclip_start_frames(
    total_frames: int,
    num_clips: int,
    clip_len: int,
    stride: int,
) -> List[int]:
    """Compute evenly-spaced clip start frames matching `load_multiclip_video`."""
    span = clip_len * stride
    if total_frames <= span or num_clips <= 1:
        return [0] * num_clips
    max_start = total_frames - span
    return [int(round(s)) for s in np.linspace(0, max_start, num=num_clips)]


def assess_input_quality(
    raw_frames: np.ndarray,
    min_fan_coverage: float = 0.15,
    min_contrast_std: float = 0.05,
    min_temporal_std: float = 0.005,
) -> Dict[str, Any]:
    """
    Lightweight input sector & signal quality gate for unnormalized [0.0, 1.0]
    echocardiogram clips of shape ``(T, H, W, 3)``.

    Checks:
      1. Active ultrasound fan coverage: fraction of pixels with max(t, c) > 0.02
      2. Pixel contrast std across the full clip
      3. Mean temporal pixel std across frames (detects static/frozen inputs)
    """
    arr = np.clip(np.asarray(raw_frames, dtype=np.float32), 0.0, 1.0)
    if arr.ndim != 4 or arr.shape[0] == 0:
        return {
            "quality_warning": True,
            "quality_reason": "Input video clip has an invalid shape or no readable frames.",
            "quality_metrics": {
                "active_fan_coverage": 0.0,
                "contrast_std": 0.0,
                "temporal_std": 0.0,
            },
        }

    fan_map = arr.max(axis=(0, 3))
    active_fan_coverage = float((fan_map > 0.02).mean())
    contrast_std = float(np.std(arr))
    temporal_std = float(np.mean(np.std(arr, axis=0))) if arr.shape[0] > 1 else 0.0

    issues: List[str] = []
    if active_fan_coverage < min_fan_coverage:
        issues.append(
            f"very low active ultrasound sector coverage ({active_fan_coverage * 100:.1f}%)"
        )
    if contrast_std < min_contrast_std:
        issues.append(f"flat or low-contrast frames (std {contrast_std:.3f})")
    if temporal_std < min_temporal_std:
        issues.append(
            f"little or no frame-to-frame cardiac motion (temporal std {temporal_std:.4f})"
        )

    if issues:
        reason = (
            "Input quality gate flagged this study due to "
            + ", ".join(issues)
            + ". Anatomical region labeling and automated estimates are withheld from unverified display."
        )
        return {
            "quality_warning": True,
            "quality_reason": reason,
            "quality_metrics": {
                "active_fan_coverage": round(active_fan_coverage, 4),
                "contrast_std": round(contrast_std, 4),
                "temporal_std": round(temporal_std, 4),
            },
        }

    return {
        "quality_warning": False,
        "quality_reason": None,
        "quality_metrics": {
            "active_fan_coverage": round(active_fan_coverage, 4),
            "contrast_std": round(contrast_std, 4),
            "temporal_std": round(temporal_std, 4),
        },
    }


class LVEFEstimator:
    """
    Inference wrapper for the trained R(2+1)D-18 LVEF regression model.

    Uses matched 4-clip averaging (clamped to [10.0, 85.0]) for `predict()`,
    and single representative clip `dir_layercam` (`layer3`) for `explain()`.
    Dynamically loads `outputs/calibration_4clip.json` when available; never
    hardcodes calibration constants.
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
        num_clips: int = 4,
        calibration_path: Optional[str] = None,
    ):
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Trained model checkpoint not found: '{checkpoint_path}'\n\n"
                "To obtain a checkpoint:\n"
                "  1. Run training on Kaggle:\n"
                "       python kaggle/train_kaggle.py \\\n"
                "           --data_dir /kaggle/input/echonet-dynamic/EchoNet-Dynamic \\\n"
                "           --output_dir /kaggle/working/outputs\n"
                "  2. Download the saved best_r2plus1d_lvef.pt from Kaggle output.\n"
                "  3. Place it at: outputs/best_r2plus1d_lvef.pt"
            )

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.cfg = VideoConfig()
        self.num_clips = int(num_clips)
        self.report_generator = ClinicalReportGenerator()
        self.calibration_path = (
            DEFAULT_CALIBRATION_PATH if calibration_path is None else calibration_path
        )
        self._calibration_mtime: Optional[float] = None
        self.calibration_data: Optional[Dict[str, Any]] = None
        self._load_calibration()

        self.model = EchoNetR2Plus1D(pretrained=False, dropout_rate=0.0)
        try:
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(checkpoint_path, map_location=self.device)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

        clean_state = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in state.items()
        }

        self.model.load_state_dict(clean_state)
        self.model.to(self.device)
        self.model.eval()
        self.last_spatial_focus: Optional[Dict[str, Any]] = None
        self.last_explain_details: Optional[Dict[str, Any]] = None
        print(f"[LVEFEstimator] Checkpoint loaded successfully: {checkpoint_path}")

    def _load_calibration(self) -> None:
        """Dynamically load VAL-fitted 4-clip calibration JSON if present."""
        path = self.calibration_path
        if not path or not os.path.isfile(path):
            self.calibration_data = None
            self._calibration_mtime = None
            return
        try:
            mtime = os.path.getmtime(path)
            if self.calibration_data is not None and self._calibration_mtime == mtime:
                return
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            params = data.get("calibration_params", data)
            if "slope" not in params or "intercept" not in params:
                self.calibration_data = None
                self._calibration_mtime = None
                return
            float(params["slope"])
            float(params["intercept"])
            self.calibration_data = data
            self._calibration_mtime = mtime
        except Exception:
            self.calibration_data = None
            self._calibration_mtime = None

    def _apply_calibration(self, overall_lvef: float) -> Dict[str, Any]:
        """Compute calibrated LVEF and VAL-derived screening flags if available."""
        self._load_calibration()
        if self.calibration_data is None:
            return {
                "calibration_available": False,
                "calibrated_lvef": None,
                "calibration_source": None,
                "screening_flags": None,
            }

        params = self.calibration_data.get("calibration_params", self.calibration_data)
        slope = float(params["slope"])
        intercept = float(params["intercept"])
        c_min = float(params.get("clip_min", CLIP_MIN))
        c_max = float(params.get("clip_max", CLIP_MAX))
        cal_ef = float(np.clip(slope * overall_lvef + intercept, c_min, c_max))

        cutoffs_raw = self.calibration_data.get("youden_cutoffs_raw", {})
        cutoffs_cal = self.calibration_data.get("youden_cutoffs_calibrated", {})
        flags: Dict[str, Any] = {}
        for thr in (50, 40, 35):
            key = f"ef_lt_{thr}"
            raw_cut = cutoffs_raw.get(key)
            cal_cut = cutoffs_cal.get(key)
            flags[key] = {
                "threshold": float(thr),
                "raw_cutoff": float(raw_cut) if raw_cut is not None else None,
                "cal_cutoff": float(cal_cut) if cal_cut is not None else None,
                "screen_positive_raw": bool(overall_lvef < float(raw_cut)) if raw_cut is not None else None,
                "screen_positive_calibrated": bool(cal_ef < float(cal_cut)) if cal_cut is not None else None,
            }

        return {
            "calibration_available": True,
            "calibrated_lvef": round(cal_ef, 1),
            "calibration_source": (
                self.calibration_data.get("protocol", {}).get("calibration_fit_split", "VAL")
            ),
            "screening_flags": flags,
        }

    def _prepare_multiclip(
        self,
        video_path: str,
        degradation_regime: str,
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """
        Load matched `num_clips` clips, apply optional degradation in [0.0, 1.0]
        space BEFORE z-scoring, and return `(norm_clips, raw_clips_01, start_frames)`.
        """
        total_frames = get_video_total_frames(video_path)
        start_frames = _compute_multiclip_start_frames(
            total_frames=total_frames,
            num_clips=self.num_clips,
            clip_len=self.cfg.num_frames,
            stride=self.cfg.frame_stride,
        )
        multi_clip = load_multiclip_video(
            video_path,
            num_clips=self.num_clips,
            clip_len=self.cfg.num_frames,
            stride=self.cfg.frame_stride,
            target_size=self.cfg.image_size,
            mean=self.cfg.mean,
            std=self.cfg.std,
        )
        raw_clips_01 = np.clip(multi_clip * self.cfg.std + self.cfg.mean, 0.0, 1.0).astype(
            np.float32
        )

        if degradation_regime != "clean":
            video_id = os.path.basename(video_path)
            deg_raw_list = []
            deg_norm_list = []
            for idx in range(raw_clips_01.shape[0]):
                degrader = UltrasoundDegradation.for_video(
                    base_seed=42,
                    video_id=f"{video_id}#clip{idx}",
                    regime=degradation_regime,
                )
                d_raw = degrader.apply_regime(raw_clips_01[idx], regime=degradation_regime)
                d_norm = normalize_echonet(d_raw, mean=self.cfg.mean, std=self.cfg.std)
                deg_raw_list.append(d_raw)
                deg_norm_list.append(d_norm)
            raw_clips_01 = np.stack(deg_raw_list, axis=0)
            multi_clip = np.stack(deg_norm_list, axis=0)

        return multi_clip, raw_clips_01, start_frames

    @torch.no_grad()
    def predict(
        self,
        video_path: str,
        degradation_regime: str = "clean",
    ) -> Dict[str, Any]:
        """
        Predict LVEF from a single video file using matched 4-clip averaging
        clamped strictly to [10.0, 85.0].
        """
        if not os.path.exists(video_path) and not os.path.exists(
            video_path.replace(".avi", ".npy")
        ):
            raise FileNotFoundError(f"Video not found: {video_path}")

        if degradation_regime not in DEGRADATION_REGIMES:
            raise ValueError(
                f"Unknown degradation regime {degradation_regime!r}. "
                f"Available regimes: {list(DEGRADATION_REGIMES.keys())}."
            )

        multi_clip, raw_clips_01, start_frames = self._prepare_multiclip(
            video_path, degradation_regime=degradation_regime
        )
        qc = assess_input_quality(raw_clips_01[0])

        clips_tensor = torch.from_numpy(
            np.ascontiguousarray(multi_clip.transpose(0, 4, 1, 2, 3))
        ).float().to(self.device)

        preds = self.model(clips_tensor)  # (num_clips,)
        per_clip_raw = [float(p) for p in preds.detach().cpu().numpy().reshape(-1)]
        raw_pred = float(np.mean(per_clip_raw))
        clamped_ef = float(np.clip(raw_pred, CLIP_MIN, CLIP_MAX))

        cal = self._apply_calibration(clamped_ef)
        report_dict = self.report_generator.generate_report(
            patient_id=os.path.basename(video_path),
            predicted_ef=clamped_ef,
            degradation_applied=(
                degradation_regime if degradation_regime != "clean" else None
            ),
            quality_warning=qc["quality_warning"],
            quality_reason=qc["quality_reason"],
            calibrated_lvef=cal["calibrated_lvef"],
        )

        classification = report_dict["classification"]
        return {
            "overall_lvef": round(clamped_ef, 1),
            "predicted_lvef": round(clamped_ef, 1),  # Backwards-compatible alias
            "raw_output": round(raw_pred, 2),
            "num_clips": self.num_clips,
            "per_clip_lvef": [round(float(np.clip(p, CLIP_MIN, CLIP_MAX)), 1) for p in per_clip_raw],
            "clip_start_frames": start_frames,
            "calibration_available": cal["calibration_available"],
            "calibrated_lvef": cal["calibrated_lvef"],
            "calibration_source": cal["calibration_source"],
            "screening_flags": cal["screening_flags"],
            "quality_warning": qc["quality_warning"],
            "quality_reason": qc["quality_reason"],
            "quality_metrics": qc["quality_metrics"],
            "heart_risk_level": classification.get("heart_risk_level", "Undetermined"),
            "clinical_category": classification["phenotype"],
            "badge_color": classification["badge_color"],
            "ase_classification": classification["category"],
            "summary": report_dict["narrative"],
            "report": report_dict,
            "degradation_regime": degradation_regime,
        }

    def compute_spatial_focus(
        self,
        heatmap_3d: np.ndarray,
        predicted_ef: float,
        quality_warning: bool = False,
        quality_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Compute anatomical spatial focus metadata from a 3D saliency heatmap
        of shape ``(T, H, W)`` normalized to ``[0.0, 1.0]``.
        Abstains from A4C region labeling when `quality_warning=True`.
        """
        hm = np.asarray(heatmap_3d, dtype=np.float32)
        mean_map = np.mean(hm, axis=0)  # (H, W)
        h_dim, w_dim = mean_map.shape

        salient_mask = mean_map >= 0.7
        if np.any(salient_mask):
            ys, xs = np.nonzero(salient_mask)
            weights = mean_map[ys, xs]
            cy = float(np.average(ys, weights=weights))
            cx = float(np.average(xs, weights=weights))
        else:
            flat_idx = int(np.argmax(mean_map))
            cy_i, cx_i = np.unravel_index(flat_idx, mean_map.shape)
            cy, cx = float(cy_i), float(cx_i)

        peak_x_pct = round(cx / max(w_dim - 1, 1) * 100.0, 1)
        peak_y_pct = round(cy / max(h_dim - 1, 1) * 100.0, 1)
        highlighted_area_pct = round(float((hm >= 0.5).mean() * 100.0), 1)

        if quality_warning:
            anatomical_region = "Unverified / Low-Quality Input"
            flag_reason = (
                quality_reason
                or "Input image quality is too low for reliable region labeling. Manual review required."
            )
        else:
            if peak_y_pct < 38.0:
                anatomical_region = "LV Apex"
            elif peak_y_pct >= 70.0:
                anatomical_region = "Basal LV / Mitral Plane"
            elif peak_x_pct < 45.0:
                anatomical_region = "LV Mid-Cavity / Septal Wall"
            elif peak_x_pct > 55.0:
                anatomical_region = "LV Lateral Wall"
            else:
                anatomical_region = "LV Mid-Cavity"

            if predicted_ef >= 50.0:
                flag_reason = "Normal, steady pumping strength with healthy chamber contraction."
            elif predicted_ef >= 41.0:
                flag_reason = "Slightly reduced pumping squeeze in the highlighted heart wall."
            elif predicted_ef >= 30.0:
                flag_reason = "Noticeably weakened pumping motion and reduced wall contraction."
            else:
                flag_reason = (
                    "Severely weak pumping motion with poor chamber contraction — "
                    "prompt physician review advised."
                )

        return {
            "peak_x_pct": peak_x_pct,
            "peak_y_pct": peak_y_pct,
            "highlighted_area_pct": highlighted_area_pct,
            "anatomical_region": anatomical_region,
            "flag_reason": flag_reason,
        }

    def explain_detailed(
        self,
        video_path: str,
        start_frame: Optional[int] = None,
        clip_index: Optional[int] = None,
        target_layer: str = "layer3",
        cam_mode: str = "dir_layercam",
        dir_threshold: float = 50.0,
        degradation_regime: str = "clean",
    ) -> Dict[str, Any]:
        """
        Run `dir_layercam` (`layer3`) on ONE representative clip (closest to the
        matched 4-clip `overall_lvef`, or explicit `clip_index` / `start_frame`).
        Never averages unsynchronized heatmaps across multiple clips.
        """
        if degradation_regime not in DEGRADATION_REGIMES:
            raise ValueError(
                f"Unknown degradation regime {degradation_regime!r}. "
                f"Available regimes: {list(DEGRADATION_REGIMES.keys())}."
            )

        multi_clip, raw_clips_01, start_frames = self._prepare_multiclip(
            video_path, degradation_regime=degradation_regime
        )

        # Compute matched 4-clip overall_lvef
        with torch.no_grad():
            clips_tensor = torch.from_numpy(
                np.ascontiguousarray(multi_clip.transpose(0, 4, 1, 2, 3))
            ).float().to(self.device)
            preds_raw = self.model(clips_tensor).detach().cpu().numpy().reshape(-1)
        overall_raw = float(np.mean(preds_raw))
        overall_lvef = float(np.clip(overall_raw, CLIP_MIN, CLIP_MAX))
        per_clip_clamped = np.clip(preds_raw, CLIP_MIN, CLIP_MAX)

        # Select ONE representative clip
        if start_frame is not None:
            chosen_start = int(max(0, start_frame))
            chosen_idx: Optional[int] = int(clip_index) if clip_index is not None else None
            clip_np = load_video_clip(
                video_path=video_path,
                start_frame=chosen_start,
                num_frames=self.cfg.num_frames,
                stride=self.cfg.frame_stride,
                target_size=self.cfg.image_size,
                mean=self.cfg.mean,
                std=self.cfg.std,
            )
            raw_frames = np.clip(clip_np * self.cfg.std + self.cfg.mean, 0.0, 1.0).astype(
                np.float32
            )
            if degradation_regime != "clean":
                degrader = UltrasoundDegradation.for_video(
                    base_seed=42,
                    video_id=os.path.basename(video_path),
                    regime=degradation_regime,
                )
                raw_frames = degrader.apply_regime(raw_frames, regime=degradation_regime)
                clip_np = normalize_echonet(raw_frames, mean=self.cfg.mean, std=self.cfg.std)
        else:
            if clip_index is not None:
                chosen_idx = int(np.clip(clip_index, 0, self.num_clips - 1))
            else:
                # Representative clip whose clamped prediction is closest to 4-clip overall_lvef
                chosen_idx = int(np.argmin(np.abs(per_clip_clamped - overall_lvef)))
            chosen_start = int(start_frames[chosen_idx])
            clip_np = multi_clip[chosen_idx]
            raw_frames = raw_clips_01[chosen_idx]

        qc = assess_input_quality(raw_frames)
        cal = self._apply_calibration(overall_lvef)

        video_tensor = (
            torch.from_numpy(np.ascontiguousarray(clip_np))
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .float()
            .to(self.device)
        )

        grad_cam = GradCAM3D(
            model=self.model,
            target_layer=target_layer,
            cam_mode=cam_mode,
            dir_threshold=dir_threshold,
        )
        try:
            heatmap_3d, clip_pred_raw = grad_cam.generate_heatmap_with_prediction(
                video_tensor,
                cam_mode=cam_mode,
                dir_threshold=dir_threshold,
            )
        finally:
            grad_cam.remove_hooks()

        heatmap_np = heatmap_3d.cpu().numpy()
        explained_clip_lvef = float(np.clip(clip_pred_raw, CLIP_MIN, CLIP_MAX))
        spatial_focus = self.compute_spatial_focus(
            heatmap_np,
            predicted_ef=explained_clip_lvef,
            quality_warning=qc["quality_warning"],
            quality_reason=qc["quality_reason"],
        )

        details = {
            "raw_frames": raw_frames,
            "heatmap_3d": heatmap_np,
            "overall_lvef": round(overall_lvef, 1),
            "explained_clip_lvef": round(explained_clip_lvef, 1),
            "clip_index": chosen_idx,
            "start_frame": chosen_start,
            "num_clips": self.num_clips,
            "target_layer": target_layer,
            "cam_mode": cam_mode,
            "dir_threshold": float(dir_threshold),
            "degradation_regime": degradation_regime,
            "spatial_focus": spatial_focus,
            "quality_warning": qc["quality_warning"],
            "quality_reason": qc["quality_reason"],
            "quality_metrics": qc["quality_metrics"],
            "calibration_available": cal["calibration_available"],
            "calibrated_lvef": cal["calibrated_lvef"],
            "calibration_source": cal["calibration_source"],
            "screening_flags": cal["screening_flags"],
        }
        self.last_spatial_focus = spatial_focus
        self.last_explain_details = details
        return details

    def explain(
        self,
        video_path: str,
        start_frame: Optional[int] = None,
        clip_index: Optional[int] = None,
        target_layer: str = "layer3",
        cam_mode: str = "dir_layercam",
        dir_threshold: float = 50.0,
        degradation_regime: str = "clean",
        return_spatial_focus: bool = False,
        return_details: bool = False,
    ) -> Any:
        """
        Generate 3D `dir_layercam` (`layer3`) heatmap on a single representative
        clip of the video.

        Returns:
          - If `return_details=True`: full dict from `explain_detailed()`.
          - If `return_spatial_focus=True`: 4-tuple
            `(raw_frames, heatmap_3d, explained_clip_lvef, spatial_focus)`.
          - Otherwise (default): 3-tuple
            `(raw_frames, heatmap_3d, explained_clip_lvef)`.
        """
        details = self.explain_detailed(
            video_path=video_path,
            start_frame=start_frame,
            clip_index=clip_index,
            target_layer=target_layer,
            cam_mode=cam_mode,
            dir_threshold=dir_threshold,
            degradation_regime=degradation_regime,
        )
        if return_details:
            return details
        if return_spatial_focus:
            return (
                details["raw_frames"],
                details["heatmap_3d"],
                float(details["explained_clip_lvef"]),
                details["spatial_focus"],
            )
        return (
            details["raw_frames"],
            details["heatmap_3d"],
            float(details["explained_clip_lvef"]),
        )
