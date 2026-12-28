"""
Ultrasound Video Degradation & Stress Simulation Engine
=======================================================
Simulates physical and electronic ultrasound imaging artifacts common in
Point-of-Care Ultrasound (POCUS) and clinical echocardiography:

1. Speckle Noise (multiplicative Gaussian interference scatter)
2. Acoustic Shadowing (apex-originating sector cone attenuation from ribs,
   dense calcifications, or prostheses)
3. Frame Dropout (temporal frame freezes / blackouts from wireless transducer
   packet loss)
4. Compound Clinical POCUS Degradation (combined stress testing)

IMPORTANT PHYSICS GUARANTEE:
All degradations operate strictly on UNNORMALIZED intensity values in [0.0, 1.0]
(or uint8 [0, 255] internally scaled to [0.0, 1.0]) and are clamped back to
[0.0, 1.0] BEFORE EchoNet z-score standardization ``(x - 0.12) / 0.18``.
Passing z-score normalized inputs (containing negative values) raises a
``ValueError`` so attenuation can never brighten dark shadow pixels.
"""
import hashlib
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

# EchoNet-Dynamic channel statistics ([0, 1] intensity domain)
ECHO_MEAN: float = 0.12
ECHO_STD: float = 0.18

# Standardized, configurable Objective 1 degradation regimes
DEGRADATION_REGIMES: Dict[str, Dict[str, Any]] = {
    "clean": {
        "label": "Clean (Baseline)",
        "type": "clean",
    },
    "speckle_mild": {
        "label": "Speckle Mild (σ=0.05)",
        "type": "speckle",
        "sigma": 0.05,
    },
    "speckle_moderate": {
        "label": "Speckle Moderate (σ=0.10)",
        "type": "speckle",
        "sigma": 0.10,
    },
    "speckle_severe": {
        "label": "Speckle Severe (σ=0.20)",
        "type": "speckle",
        "sigma": 0.20,
    },
    "acoustic_shadow": {
        "label": "Acoustic Shadow (75%)",
        "type": "shadow",
        "attenuation_factor": 0.75,
        "angular_width_deg": 25.0,
    },
    "frame_drop_25": {
        "label": "Frame Drop (25%)",
        "type": "frame_drop",
        "drop_rate": 0.25,
        "mode": "freeze",
    },
    "frame_drop_50": {
        "label": "Frame Drop (50%)",
        "type": "frame_drop",
        "drop_rate": 0.50,
        "mode": "freeze",
    },
    "compound_pocus": {
        "label": "Compound POCUS",
        "type": "compound",
        "speckle_sigma": 0.15,
        "shadow_attenuation": 0.75,
        "angular_width_deg": 25.0,
        "drop_rate": 0.25,
        "drop_mode": "freeze",
    },
}

DEFAULT_REGIMES: List[str] = list(DEGRADATION_REGIMES.keys())


def derive_video_seed(base_seed: int, video_id: str, regime: str = "") -> int:
    """
    Derive a deterministic, process-independent integer seed for a
    (base_seed, video_id, regime) tuple using BLAKE2b.

    Guarantees strictly paired, reproducible degradations regardless of
    dataset ordering, DataLoader worker count, or PYTHONHASHSEED.
    """
    payload = f"{int(base_seed)}::{str(video_id)}::{str(regime)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def validate_unit_range(
    arr: np.ndarray,
    tol: float = 1e-4,
    context: str = "degradation",
) -> None:
    """
    Verify that a floating-point video array lies in the unnormalized [0.0, 1.0]
    intensity range. Rejects z-score normalized inputs (which contain negatives).
    """
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            f"Non-finite values (NaN/Inf) detected in input to {context}."
        )
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if min_val < -tol or max_val > 1.0 + tol:
        raise ValueError(
            f"Input to {context} must be unnormalized intensities in [0.0, 1.0], "
            f"got range [{min_val:.4f}, {max_val:.4f}]. Apply degradation BEFORE "
            f"z-score standardization (x - {ECHO_MEAN}) / {ECHO_STD}."
        )


def normalize_echonet(
    video: Union[np.ndarray, torch.Tensor],
    mean: float = ECHO_MEAN,
    std: float = ECHO_STD,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Apply EchoNet z-score standardization ``(x - mean) / std`` AFTER verifying
    that ``x`` is in unnormalized [0.0, 1.0] intensity space (or uint8 [0, 255]).
    """
    if std <= 0.0:
        raise ValueError(f"Standard deviation must be positive, got {std}.")

    is_torch = isinstance(video, torch.Tensor)
    if is_torch:
        if video.dtype == torch.uint8:
            x = video.float() / 255.0
        else:
            x = video.float()
            min_v = float(x.min().item())
            max_v = float(x.max().item())
            if not bool(torch.isfinite(x).all().item()):
                raise ValueError("Non-finite values detected before normalization.")
            if min_v < -1e-4 or max_v > 1.0 + 1e-4:
                raise ValueError(
                    f"normalize_echonet expects unnormalized [0.0, 1.0] input, "
                    f"got range [{min_v:.4f}, {max_v:.4f}]."
                )
        x = torch.clamp(x, 0.0, 1.0)
        return (x - mean) / std

    arr = np.asarray(video)
    if arr.dtype == np.uint8:
        x_np = arr.astype(np.float32) / 255.0
    else:
        x_np = arr.astype(np.float32, copy=False)
        validate_unit_range(x_np, context="normalize_echonet")
    x_np = np.clip(x_np, 0.0, 1.0)
    return ((x_np - mean) / std).astype(np.float32)


def _infer_layout(arr: np.ndarray, is_torch: bool) -> Tuple[str, int, int, int]:
    """
    Infer spatiotemporal axis layout for supported video shapes:
      - 5D: (B, C, T, H, W)
      - 4D PyTorch tensor: (C, T, H, W)
      - 4D NumPy array: (T, H, W, C) if last dim in {1, 3, 4}, else (C, T, H, W)
      - 3D: (T, H, W)

    Returns:
        (layout_name, t_axis, h_axis, w_axis)
    """
    ndim = arr.ndim
    if ndim == 5:
        return "BCTHW", 2, 3, 4
    if ndim == 4:
        if is_torch:
            return "CTHW", 1, 2, 3
        if arr.shape[-1] in (1, 3, 4):
            return "THWC", 0, 1, 2
        if arr.shape[0] in (1, 3, 4):
            return "CTHW", 1, 2, 3
        raise ValueError(
            f"Ambiguous 4D NumPy shape {arr.shape}; expected (T, H, W, C) or (C, T, H, W)."
        )
    if ndim == 3:
        return "THW", 0, 1, 2
    raise ValueError(f"Unsupported video array shape: {arr.shape}")


class UltrasoundDegradation:
    """
    Applies physically grounded echocardiographic degradations to video clips
    strictly in unnormalized [0.0, 1.0] intensity space.

    Supports NumPy arrays:
      - (T, H, W, C), (C, T, H, W), or (T, H, W) in [0, 1] float or [0, 255] uint8
    and PyTorch tensors:
      - (B, C, T, H, W) or (C, T, H, W) in [0, 1] float or [0, 255] uint8
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    @classmethod
    def for_video(
        cls,
        base_seed: int,
        video_id: str,
        regime: str = "",
    ) -> "UltrasoundDegradation":
        """Create a deterministically seeded degrader for a specific video & regime."""
        return cls(seed=derive_video_seed(base_seed, video_id, regime))

    # -----------------------------------------------------------------------
    # Internal I/O helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _to_unit_float_numpy(
        video: Union[np.ndarray, torch.Tensor],
        context: str,
    ) -> Tuple[np.ndarray, bool, bool, Optional[torch.device], Optional[torch.dtype]]:
        is_torch = isinstance(video, torch.Tensor)
        device = video.device if is_torch else None
        dtype = video.dtype if is_torch else None

        arr = video.detach().cpu().numpy() if is_torch else np.array(video, copy=True)
        is_uint8 = arr.dtype == np.uint8

        if is_uint8:
            arr_float = arr.astype(np.float32) / 255.0
        else:
            arr_float = arr.astype(np.float32, copy=True)
            validate_unit_range(arr_float, context=context)
            arr_float = np.clip(arr_float, 0.0, 1.0)

        return arr_float, is_torch, is_uint8, device, dtype

    @staticmethod
    def _from_unit_float_numpy(
        arr_float: np.ndarray,
        is_torch: bool,
        is_uint8: bool,
        device: Optional[torch.device],
        dtype: Optional[torch.dtype],
    ) -> Union[np.ndarray, torch.Tensor]:
        clamped = np.clip(arr_float, 0.0, 1.0)
        if is_uint8:
            result = np.round(clamped * 255.0).astype(np.uint8)
        else:
            result = clamped.astype(np.float32)

        if is_torch:
            return torch.from_numpy(np.ascontiguousarray(result)).to(
                device=device, dtype=dtype
            )
        return result

    # -----------------------------------------------------------------------
    # 1. Multiplicative Speckle Noise
    # -----------------------------------------------------------------------

    def add_speckle_noise(
        self,
        video: Union[np.ndarray, torch.Tensor],
        severity: float = 0.10,
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Apply multiplicative speckle noise in [0, 1] intensity space:
            I_noisy = clip(I + I * eta, 0.0, 1.0),  eta ~ N(0, severity^2).

        Args:
            video: Input video array or tensor in [0, 1] (or uint8 [0, 255]).
            severity: Noise standard deviation sigma >= 0.0.

        Returns:
            Degraded video with identical shape, device, and dtype.
        """
        if severity < 0.0:
            raise ValueError(f"Speckle severity (sigma) must be >= 0, got {severity}.")

        arr_float, is_torch, is_uint8, device, dtype = self._to_unit_float_numpy(
            video, context="add_speckle_noise"
        )

        if severity == 0.0:
            return self._from_unit_float_numpy(arr_float, is_torch, is_uint8, device, dtype)

        noise = self.rng.normal(loc=0.0, scale=severity, size=arr_float.shape).astype(
            np.float32
        )
        noisy = arr_float + arr_float * noise
        return self._from_unit_float_numpy(noisy, is_torch, is_uint8, device, dtype)

    # -----------------------------------------------------------------------
    # 2. Apex-Originating Acoustic Shadowing Artifact
    # -----------------------------------------------------------------------

    @staticmethod
    def build_shadow_mask(
        height: int,
        width: int,
        attenuation_factor: float = 0.75,
        center_angle_deg: float = 0.0,
        angular_width_deg: float = 25.0,
        feather_deg: float = 3.0,
    ) -> np.ndarray:
        """
        Build a 2D (H, W) apex-originating radial attenuation mask in [0, 1].

        Values are 1.0 outside the shadow cone and (1.0 - attenuation_factor)
        deep inside the shadowed sector.
        """
        if not (0.0 <= attenuation_factor <= 1.0):
            raise ValueError(
                f"attenuation_factor must be in [0.0, 1.0], got {attenuation_factor}."
            )
        if angular_width_deg <= 0.0:
            raise ValueError(
                f"angular_width_deg must be > 0, got {angular_width_deg}."
            )

        # Apex at top center of the sector scan
        apex_x = (width - 1) / 2.0
        apex_y = 0.0

        y_coords, x_coords = np.mgrid[0:height, 0:width]
        dx = x_coords - apex_x
        dy = y_coords - apex_y

        # Angle from downward vertical axis in degrees
        angles_deg = np.degrees(np.arctan2(dx, dy + 1e-5))

        half_width = angular_width_deg / 2.0
        angle_diff = np.abs(angles_deg - center_angle_deg)

        if feather_deg > 0.0:
            inside_weight = np.clip((half_width - angle_diff) / feather_deg + 0.5, 0.0, 1.0)
        else:
            inside_weight = (angle_diff <= half_width).astype(np.float32)

        shadow_mask_2d = 1.0 - (inside_weight * attenuation_factor)
        return np.clip(shadow_mask_2d, 0.0, 1.0).astype(np.float32)

    def apply_acoustic_shadowing(
        self,
        video: Union[np.ndarray, torch.Tensor],
        attenuation_factor: float = 0.75,
        center_angle_deg: Optional[float] = None,
        angular_width_deg: float = 25.0,
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Simulate an acoustic shadow cone originating from the transducer apex.
        Attenuates signal strictly in unnormalized [0.0, 1.0] intensity space.

        Args:
            video: Input video array or tensor in [0, 1] (or uint8 [0, 255]).
            attenuation_factor: Signal reduction ratio in [0.0, 1.0]
                                (0.75 = 75% attenuation -> 0.25x residual).
            center_angle_deg: Center angle from apex vertical in degrees.
                              If None, sampled uniformly from [-25, +25].
            angular_width_deg: Angular width of shadow cone in degrees.

        Returns:
            Degraded video with acoustic shadowing and identical shape/dtype.
        """
        arr_float, is_torch, is_uint8, device, dtype = self._to_unit_float_numpy(
            video, context="apply_acoustic_shadowing"
        )
        layout, _, h_axis, w_axis = _infer_layout(arr_float, is_torch)
        height = arr_float.shape[h_axis]
        width = arr_float.shape[w_axis]

        if center_angle_deg is None:
            center_angle_deg = float(self.rng.uniform(-25.0, 25.0))

        shadow_mask_2d = self.build_shadow_mask(
            height=height,
            width=width,
            attenuation_factor=attenuation_factor,
            center_angle_deg=center_angle_deg,
            angular_width_deg=angular_width_deg,
        )

        if layout == "BCTHW":
            mask_expanded = shadow_mask_2d[np.newaxis, np.newaxis, np.newaxis, :, :]
        elif layout == "CTHW":
            mask_expanded = shadow_mask_2d[np.newaxis, np.newaxis, :, :]
        elif layout == "THWC":
            mask_expanded = shadow_mask_2d[np.newaxis, :, :, np.newaxis]
        else:  # "THW"
            mask_expanded = shadow_mask_2d[np.newaxis, :, :]

        degraded = arr_float * mask_expanded
        return self._from_unit_float_numpy(degraded, is_torch, is_uint8, device, dtype)

    # -----------------------------------------------------------------------
    # 3. Frame Dropout / Wireless Temporal Packet Loss
    # -----------------------------------------------------------------------

    def apply_frame_dropout(
        self,
        video: Union[np.ndarray, torch.Tensor],
        drop_rate: float = 0.25,
        mode: str = "freeze",
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Simulate temporal packet loss or frame drops during transmission.

        Args:
            video: Input video array or tensor in [0, 1] (or uint8 [0, 255]).
            drop_rate: Fraction of frames dropped in [0.0, 1.0].
            mode: 'freeze' (repeat last valid frame) or 'black' (set to 0.0).

        Returns:
            Degraded video with identical shape, device, and dtype.
        """
        if not (0.0 <= drop_rate <= 1.0):
            raise ValueError(f"drop_rate must be in [0.0, 1.0], got {drop_rate}.")
        if mode not in ("freeze", "black"):
            raise ValueError(f"mode must be 'freeze' or 'black', got {mode!r}.")

        arr_float, is_torch, is_uint8, device, dtype = self._to_unit_float_numpy(
            video, context="apply_frame_dropout"
        )
        layout, t_axis, _, _ = _infer_layout(arr_float, is_torch)
        num_frames = arr_float.shape[t_axis]

        if drop_rate == 0.0 or num_frames <= 1:
            return self._from_unit_float_numpy(arr_float, is_torch, is_uint8, device, dtype)

        # Deterministic selection of dropped frames (frame 0 always preserved)
        n_drop = int(round(drop_rate * (num_frames - 1)))
        if drop_rate > 0.0 and n_drop == 0:
            n_drop = 1
        n_drop = min(n_drop, num_frames - 1)

        drop_indices = self.rng.choice(
            np.arange(1, num_frames), size=n_drop, replace=False
        )
        drop_mask = np.zeros(num_frames, dtype=bool)
        drop_mask[drop_indices] = True

        for t in range(1, num_frames):
            if not drop_mask[t]:
                continue
            if layout == "BCTHW":
                arr_float[:, :, t] = arr_float[:, :, t - 1] if mode == "freeze" else 0.0
            elif layout == "CTHW":
                arr_float[:, t] = arr_float[:, t - 1] if mode == "freeze" else 0.0
            else:  # "THWC" or "THW"
                arr_float[t] = arr_float[t - 1] if mode == "freeze" else 0.0

        return self._from_unit_float_numpy(arr_float, is_torch, is_uint8, device, dtype)

    # -----------------------------------------------------------------------
    # 4. Compound Clinical POCUS Degradation
    # -----------------------------------------------------------------------

    def apply_compound_degradation(
        self,
        video: Union[np.ndarray, torch.Tensor],
        severity: str = "moderate",
        speckle_sigma: Optional[float] = None,
        shadow_attenuation: Optional[float] = None,
        angular_width_deg: float = 25.0,
        drop_rate: Optional[float] = None,
        drop_mode: str = "freeze",
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Apply a realistic combination of speckle noise, apex acoustic shadowing,
        and temporal frame dropout strictly in [0.0, 1.0] intensity space.
        """
        presets = {
            "mild": {"speckle": 0.05, "shadow": 0.50, "drop": 0.10},
            "moderate": {"speckle": 0.15, "shadow": 0.75, "drop": 0.25},
            "severe": {"speckle": 0.25, "shadow": 0.90, "drop": 0.50},
        }
        if severity not in presets:
            raise ValueError(
                f"Unknown compound severity {severity!r}. Choose from {list(presets)}."
            )
        p = presets[severity]
        s_sigma = p["speckle"] if speckle_sigma is None else speckle_sigma
        sh_att = p["shadow"] if shadow_attenuation is None else shadow_attenuation
        d_rate = p["drop"] if drop_rate is None else drop_rate

        degraded = self.add_speckle_noise(video, severity=s_sigma)
        degraded = self.apply_acoustic_shadowing(
            degraded,
            attenuation_factor=sh_att,
            angular_width_deg=angular_width_deg,
        )
        degraded = self.apply_frame_dropout(
            degraded,
            drop_rate=d_rate,
            mode=drop_mode,
        )
        return degraded

    # -----------------------------------------------------------------------
    # 5. Regime Dispatcher & Safe Pre-Normalization Pipeline
    # -----------------------------------------------------------------------

    def apply_regime(
        self,
        video: Union[np.ndarray, torch.Tensor],
        regime: str,
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Apply a named degradation regime from ``DEGRADATION_REGIMES`` strictly
        on unnormalized [0.0, 1.0] intensity data.
        """
        if regime not in DEGRADATION_REGIMES:
            raise ValueError(
                f"Unknown degradation regime {regime!r}. "
                f"Available regimes: {DEFAULT_REGIMES}."
            )
        cfg = DEGRADATION_REGIMES[regime]
        rtype = cfg["type"]

        if rtype == "clean":
            arr_float, is_torch, is_uint8, device, dtype = self._to_unit_float_numpy(
                video, context="apply_regime('clean')"
            )
            return self._from_unit_float_numpy(arr_float, is_torch, is_uint8, device, dtype)

        if rtype == "speckle":
            return self.add_speckle_noise(video, severity=cfg["sigma"])

        if rtype == "shadow":
            return self.apply_acoustic_shadowing(
                video,
                attenuation_factor=cfg["attenuation_factor"],
                angular_width_deg=cfg.get("angular_width_deg", 25.0),
            )

        if rtype == "frame_drop":
            return self.apply_frame_dropout(
                video,
                drop_rate=cfg["drop_rate"],
                mode=cfg.get("mode", "freeze"),
            )

        if rtype == "compound":
            return self.apply_compound_degradation(
                video,
                speckle_sigma=cfg["speckle_sigma"],
                shadow_attenuation=cfg["shadow_attenuation"],
                angular_width_deg=cfg.get("angular_width_deg", 25.0),
                drop_rate=cfg["drop_rate"],
                drop_mode=cfg.get("drop_mode", "freeze"),
            )

        raise ValueError(f"Unsupported regime type: {rtype!r}")

    def degrade_and_normalize(
        self,
        video: Union[np.ndarray, torch.Tensor],
        regime: str,
        mean: float = ECHO_MEAN,
        std: float = ECHO_STD,
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Enforce the physically correct preprocessing order:
          1. Validate unnormalized [0.0, 1.0] intensity input
          2. Apply degradation in [0.0, 1.0] space & clamp to [0.0, 1.0]
          3. Apply EchoNet z-score standardization ``(x - mean) / std``
        """
        degraded = self.apply_regime(video, regime=regime)
        return normalize_echonet(degraded, mean=mean, std=std)
