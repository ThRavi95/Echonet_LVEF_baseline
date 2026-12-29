"""
EchoNet-Dynamic LVEF Inference & Explainability Pipeline
========================================================
Provides deterministic multi-clip inference, 3D Grad-CAM spatiotemporal
explainability, and automated clinical diagnostic report generation
from a trained R(2+1)D-18 checkpoint.

No synthetic fallbacks. A FileNotFoundError is raised if the checkpoint is absent.
"""
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from src.clinical.report import ClinicalReportGenerator
from src.config import VideoConfig
from src.data.degradation import DEGRADATION_REGIMES, UltrasoundDegradation, normalize_echonet
from src.data.io import load_multiclip_video, load_video_clip
from src.metrics.explainability import GradCAM3D
from src.models.r2plus1d import EchoNetR2Plus1D


class LVEFEstimator:
    """
    Inference wrapper for the trained R(2+1)D-18 LVEF regression model.

    Uses multi-clip averaging (4 evenly-spaced clips) for robust prediction,
    and 3D Grad-CAM for spatiotemporal attention attribution.

    Args:
        checkpoint_path: Path to the trained .pt checkpoint file.
                         Raises FileNotFoundError if the file does not exist.
        device:          Force a specific device ('cpu', 'cuda', 'mps').
                         Defaults to CUDA if available, else CPU.
        num_clips:       Number of evenly-spaced clips to average (default 4).
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
        num_clips: int = 4,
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
        self.num_clips = num_clips
        self.report_generator = ClinicalReportGenerator()

        self.model = EchoNetR2Plus1D(pretrained=False, dropout_rate=0.0)
        try:
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(checkpoint_path, map_location=self.device)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

        # Strip DataParallel module prefixes if present
        clean_state = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in state.items()
        }

        self.model.load_state_dict(clean_state)
        self.model.to(self.device)
        self.model.eval()
        print(f"[LVEFEstimator] Checkpoint loaded successfully: {checkpoint_path}")

    @torch.no_grad()
    def predict(
        self,
        video_path: str,
        degradation_regime: str = "clean",
    ) -> Dict[str, Any]:
        """
        Predict LVEF from a single video file using multi-clip averaging.

        Args:
            video_path: Path to an .avi echocardiogram (or .npy companion).
            degradation_regime: Optional degradation regime name from
                ``DEGRADATION_REGIMES`` (default ``"clean"``). Applied strictly
                in unnormalized [0.0, 1.0] space before z-score standardization.

        Returns:
            Dict with keys: predicted_lvef, raw_output, clinical_category,
            badge_color, ase_classification, summary, report.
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

        # (num_clips, T, H, W, 3) float32 normalised
        multi_clip = load_multiclip_video(
            video_path,
            num_clips=self.num_clips,
            clip_len=self.cfg.num_frames,
            stride=self.cfg.frame_stride,
            target_size=self.cfg.image_size,
            mean=self.cfg.mean,
            std=self.cfg.std,
        )

        # Apply optional degradation strictly in [0.0, 1.0] pre-normalization space
        if degradation_regime != "clean":
            video_id = os.path.basename(video_path)
            degraded_clips = []
            for idx in range(multi_clip.shape[0]):
                raw_01 = np.clip(multi_clip[idx] * self.cfg.std + self.cfg.mean, 0.0, 1.0)
                degrader = UltrasoundDegradation.for_video(
                    base_seed=42,
                    video_id=f"{video_id}#clip{idx}",
                    regime=degradation_regime,
                )
                degraded_norm = degrader.degrade_and_normalize(
                    raw_01,
                    regime=degradation_regime,
                    mean=self.cfg.mean,
                    std=self.cfg.std,
                )
                degraded_clips.append(degraded_norm)
            multi_clip = np.stack(degraded_clips, axis=0)

        # -> (num_clips, 3, T, H, W)
        clips_tensor = torch.from_numpy(
            np.ascontiguousarray(multi_clip.transpose(0, 4, 1, 2, 3))
        ).float().to(self.device)

        preds = self.model(clips_tensor)        # (num_clips,)
        raw_pred = float(preds.mean().item())
        clamped_ef = float(np.clip(raw_pred, 10.0, 85.0))

        report_dict = self.report_generator.generate_report(
            patient_id=os.path.basename(video_path),
            predicted_ef=clamped_ef,
            degradation_applied=(
                degradation_regime if degradation_regime != "clean" else None
            ),
        )

        classification = report_dict["classification"]
        return {
            "predicted_lvef":     round(clamped_ef, 1),
            "raw_output":         round(raw_pred, 2),
            "heart_risk_level":   classification.get("heart_risk_level", "Undetermined"),
            "clinical_category":  classification["phenotype"],
            "badge_color":        classification["badge_color"],
            "ase_classification": classification["category"],
            "summary":            report_dict["narrative"],
            "report":             report_dict,
            "degradation_regime": degradation_regime,
        }

    def compute_spatial_focus(
        self,
        heatmap_3d: np.ndarray,
        predicted_ef: float,
    ) -> Dict[str, Any]:
        """
        Compute anatomical spatial focus metadata from a 3D Grad-CAM heatmap
        of shape ``(T, H, W)`` normalized to ``[0.0, 1.0]``.
        """
        hm = np.asarray(heatmap_3d, dtype=np.float32)
        mean_map = np.mean(hm, axis=0)  # (H, W)
        h_dim, w_dim = mean_map.shape

        # Centroid of salient pixels >= 0.7 (argmax fallback)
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

        # A4C anatomical region mapping (apex top, basal/mitral plane bottom)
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
                "high heart-failure risk."
            )

        return {
            "peak_x_pct": peak_x_pct,
            "peak_y_pct": peak_y_pct,
            "highlighted_area_pct": highlighted_area_pct,
            "anatomical_region": anatomical_region,
            "flag_reason": flag_reason,
        }

    def explain(
        self,
        video_path: str,
        start_frame: int = 0,
        target_layer: str = "layer3",
        cam_mode: str = "abs",
        degradation_regime: str = "clean",
        return_spatial_focus: bool = False,
    ) -> Tuple:
        """
        Generate 3D Grad-CAM spatiotemporal heatmap for a 32-frame clip of the video.

        Args:
            video_path: Path to video file.
            start_frame: Starting frame index for the 32-frame clip.
            target_layer: Model layer name or module (default ``"layer3"``).
            cam_mode: Grad-CAM polarity mode (default ``"abs"``).
            degradation_regime: Optional degradation regime name from
                ``DEGRADATION_REGIMES`` (default ``"clean"``). Applied strictly
                in unnormalized [0.0, 1.0] space before z-score standardization.
            return_spatial_focus: If True, returns a 4-tuple appending
                ``spatial_focus`` dict. Defaults to False for backwards
                compatibility with 3-tuple callers.

        Returns:
            Tuple of:
              - raw_frames: (32, 112, 112, 3) float32 in range [0, 1]
              - heatmap_3d: (32, 112, 112) float32 normalized in range [0, 1]
              - predicted_ef: scalar predicted LVEF % for this clip
              - spatial_focus (only if ``return_spatial_focus=True``): dict
        """
        if degradation_regime not in DEGRADATION_REGIMES:
            raise ValueError(
                f"Unknown degradation regime {degradation_regime!r}. "
                f"Available regimes: {list(DEGRADATION_REGIMES.keys())}."
            )

        clip_np = load_video_clip(
            video_path=video_path,
            start_frame=start_frame,
            num_frames=self.cfg.num_frames,
            stride=self.cfg.frame_stride,
            target_size=self.cfg.image_size,
            mean=self.cfg.mean,
            std=self.cfg.std,
        )  # (32, 112, 112, 3)

        # Un-normalized display frames in [0, 1]
        raw_frames = np.clip(clip_np * self.cfg.std + self.cfg.mean, 0.0, 1.0)

        # Apply optional degradation strictly in [0.0, 1.0] pre-normalization space
        if degradation_regime != "clean":
            degrader = UltrasoundDegradation.for_video(
                base_seed=42,
                video_id=os.path.basename(video_path),
                regime=degradation_regime,
            )
            raw_frames = degrader.apply_regime(raw_frames, regime=degradation_regime)
            clip_np = normalize_echonet(
                raw_frames, mean=self.cfg.mean, std=self.cfg.std
            )

        # Tensor for model: (1, 3, 32, 112, 112)
        video_tensor = torch.from_numpy(clip_np).permute(3, 0, 1, 2).unsqueeze(0).float().to(self.device)

        grad_cam = GradCAM3D(
            model=self.model,
            target_layer=target_layer,
            cam_mode=cam_mode,
        )
        try:
            heatmap_3d, pred_ef = grad_cam.generate_heatmap_with_prediction(video_tensor)
        finally:
            grad_cam.remove_hooks()

        heatmap_np = heatmap_3d.cpu().numpy()
        pred_ef_float = float(pred_ef)
        spatial_focus = self.compute_spatial_focus(heatmap_np, pred_ef_float)
        self.last_spatial_focus = spatial_focus

        if return_spatial_focus:
            return raw_frames, heatmap_np, pred_ef_float, spatial_focus
        return raw_frames, heatmap_np, pred_ef_float
