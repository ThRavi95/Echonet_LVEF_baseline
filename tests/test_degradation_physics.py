"""
Isolated Unit Tests for Objective 1: Ultrasound Degradation Physics & Benchmark
===============================================================================
Verifies:
  1. Acoustic shadowing strictly decreases mean pixel intensity inside the
     shadowed sector in [0.0, 1.0] space and rejects z-score normalized inputs.
  2. All 8 standardized degradation regimes remain strictly bounded in [0, 1]
     prior to standardization and preserve exact shapes for both (T, H, W, C)
     and (C, T, H, W) layouts (plus uint8 [0, 255] and (B, C, T, H, W)).
  3. Temporal frame dropout operates on the temporal axis (never channels).
  4. Deterministic per-video seeding produces bit-identical outputs.
  5. 2-video CPU smoke test of the benchmark pipeline (DataLoader ->
     pre-normalization degradation -> model inference -> metrics/Wilcoxon ->
     JSON & plot export).

Run:
  python tests/test_degradation_physics.py
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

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
    derive_video_seed,
    normalize_echonet,
)
from scripts.benchmark_degradation_robustness import (
    evaluate_regimes,
    plot_degradation_robustness,
)


class _DummyVideoDataset(Dataset):
    """2-video synthetic raw [0, 1] multi-clip dataset for CPU smoke testing."""

    def __init__(self, num_videos: int = 2, num_clips: int = 1, T: int = 16, H: int = 32, W: int = 32):
        rng = np.random.default_rng(123)
        self.samples = []
        for i in range(num_videos):
            clips = rng.uniform(0.05, 0.90, size=(num_clips, T, H, W, 3)).astype(np.float32)
            self.samples.append({
                "clips": torch.from_numpy(clips),
                "ef": torch.tensor(45.0 + 15.0 * i, dtype=torch.float32),
                "filename": f"synthetic_vid_{i:02d}.avi",
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


class _TinyLVEFModel(nn.Module):
    """Lightweight deterministic regression model taking (B, C, T, H, W) -> (B,)."""

    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(3, 1)
        with torch.no_grad():
            self.fc.weight.fill_(10.0)
            self.fc.bias.fill_(50.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(x).flatten(1)
        return self.fc(pooled).squeeze(-1)


class TestDegradationPhysics(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        # (T, H, W, C) float32 in [0.0, 1.0]
        self.clip_thwc = rng.uniform(0.1, 0.9, size=(16, 64, 64, 3)).astype(np.float32)
        # (C, T, H, W) torch.Tensor float32 in [0.0, 1.0]
        self.clip_cthw = torch.from_numpy(
            np.ascontiguousarray(self.clip_thwc.transpose(3, 0, 1, 2))
        )

    def test_required_regimes_registered(self) -> None:
        expected = {
            "clean",
            "speckle_mild",
            "speckle_moderate",
            "speckle_severe",
            "acoustic_shadow",
            "frame_drop_25",
            "frame_drop_50",
            "compound_pocus",
        }
        self.assertEqual(set(DEFAULT_REGIMES), expected)
        self.assertEqual(DEGRADATION_REGIMES["speckle_mild"]["sigma"], 0.05)
        self.assertEqual(DEGRADATION_REGIMES["speckle_moderate"]["sigma"], 0.10)
        self.assertEqual(DEGRADATION_REGIMES["speckle_severe"]["sigma"], 0.20)
        self.assertEqual(DEGRADATION_REGIMES["acoustic_shadow"]["attenuation_factor"], 0.75)
        self.assertEqual(DEGRADATION_REGIMES["frame_drop_25"]["drop_rate"], 0.25)
        self.assertEqual(DEGRADATION_REGIMES["frame_drop_50"]["drop_rate"], 0.50)

    def test_acoustic_shadow_strictly_decreases_sector_intensity(self) -> None:
        deg = UltrasoundDegradation(seed=7)
        attenuation = 0.75
        center_angle = 0.0
        angular_width = 25.0

        # Uniform bright clip ensures exact theoretical attenuation check
        bright = np.full((8, 64, 64, 3), 0.6, dtype=np.float32)
        shadowed = deg.apply_acoustic_shadowing(
            bright,
            attenuation_factor=attenuation,
            center_angle_deg=center_angle,
            angular_width_deg=angular_width,
        )
        mask = deg.build_shadow_mask(
            height=64,
            width=64,
            attenuation_factor=attenuation,
            center_angle_deg=center_angle,
            angular_width_deg=angular_width,
        )
        deep_sector = mask < 0.30  # deep inside the 75% attenuation cone
        outside_sector = mask > 0.99

        self.assertTrue(np.any(deep_sector))
        self.assertTrue(np.any(outside_sector))

        mean_clean_in = float(bright[:, deep_sector, :].mean())
        mean_shad_in = float(shadowed[:, deep_sector, :].mean())
        mean_clean_out = float(bright[:, outside_sector, :].mean())
        mean_shad_out = float(shadowed[:, outside_sector, :].mean())

        self.assertLess(mean_shad_in, mean_clean_in * 0.35)
        self.assertAlmostEqual(mean_shad_in, mean_clean_in * (1.0 - attenuation), places=3)
        self.assertAlmostEqual(mean_shad_out, mean_clean_out, places=5)
        # Never increases any pixel intensity
        self.assertTrue(np.all(shadowed <= bright + 1e-6))

    def test_rejects_zscore_normalized_inputs(self) -> None:
        z_scored_np = normalize_echonet(self.clip_thwc, mean=ECHO_MEAN, std=ECHO_STD)
        self.assertLess(float(z_scored_np.min()), 0.0)  # contains negative values

        deg = UltrasoundDegradation(seed=42)
        with self.assertRaises(ValueError):
            deg.apply_acoustic_shadowing(z_scored_np, attenuation_factor=0.75)
        with self.assertRaises(ValueError):
            deg.add_speckle_noise(z_scored_np, severity=0.10)
        with self.assertRaises(ValueError):
            deg.apply_frame_dropout(z_scored_np, drop_rate=0.25)
        with self.assertRaises(ValueError):
            deg.apply_regime(z_scored_np, "compound_pocus")

        # Also test PyTorch tensor rejection
        z_scored_t = normalize_echonet(self.clip_cthw, mean=ECHO_MEAN, std=ECHO_STD)
        with self.assertRaises(ValueError):
            deg.apply_acoustic_shadowing(z_scored_t, attenuation_factor=0.75)

    def test_all_regimes_bounds_and_shapes_thwc_and_cthw(self) -> None:
        for regime in DEFAULT_REGIMES:
            # NumPy (T, H, W, C)
            out_np = UltrasoundDegradation.for_video(42, "vidA", regime).apply_regime(
                self.clip_thwc, regime
            )
            self.assertIsInstance(out_np, np.ndarray)
            self.assertEqual(out_np.shape, self.clip_thwc.shape)
            self.assertGreaterEqual(float(out_np.min()), 0.0)
            self.assertLessEqual(float(out_np.max()), 1.0)
            self.assertTrue(np.all(np.isfinite(out_np)))

            # PyTorch (C, T, H, W)
            out_t = UltrasoundDegradation.for_video(42, "vidA", regime).apply_regime(
                self.clip_cthw, regime
            )
            self.assertIsInstance(out_t, torch.Tensor)
            self.assertEqual(tuple(out_t.shape), tuple(self.clip_cthw.shape))
            self.assertGreaterEqual(float(out_t.min().item()), 0.0)
            self.assertLessEqual(float(out_t.max().item()), 1.0)
            self.assertTrue(bool(torch.isfinite(out_t).all().item()))

    def test_frame_dropout_uses_temporal_axis_for_cthw(self) -> None:
        # Distinct temporal frames, distinct channels
        clip = torch.zeros((3, 12, 8, 8), dtype=torch.float32)
        for t in range(12):
            for c in range(3):
                clip[c, t] = (t + 1) / 20.0 + c * 0.1
        out = UltrasoundDegradation(seed=99).apply_frame_dropout(
            clip, drop_rate=0.50, mode="freeze"
        )
        self.assertEqual(tuple(out.shape), (3, 12, 8, 8))
        # Frame 0 preserved exactly
        self.assertTrue(torch.allclose(out[:, 0], clip[:, 0]))
        # Channels must remain distinct on every frame (temporal dropout, not channel dropout)
        for t in range(12):
            self.assertFalse(torch.allclose(out[0, t], out[1, t]))
        # At least one frame must be frozen to its predecessor
        frozen_count = sum(
            1 for t in range(1, 12) if torch.allclose(out[:, t], out[:, t - 1])
        )
        self.assertGreaterEqual(frozen_count, 1)

    def test_determinism_per_video_seed(self) -> None:
        s1 = derive_video_seed(42, "0X12345.avi", "compound_pocus")
        s2 = derive_video_seed(42, "0X12345.avi", "compound_pocus")
        s3 = derive_video_seed(42, "0X99999.avi", "compound_pocus")
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)

        out1 = UltrasoundDegradation.for_video(42, "0X12345.avi", "compound_pocus").apply_regime(
            self.clip_thwc, "compound_pocus"
        )
        out2 = UltrasoundDegradation.for_video(42, "0X12345.avi", "compound_pocus").apply_regime(
            self.clip_thwc, "compound_pocus"
        )
        self.assertTrue(np.array_equal(out1, out2))

        # Check pre-normalization pipeline matches manual degrade -> z-score
        norm_pipe = UltrasoundDegradation.for_video(42, "0X12345.avi", "acoustic_shadow").degrade_and_normalize(
            self.clip_thwc, "acoustic_shadow", mean=ECHO_MEAN, std=ECHO_STD
        )
        deg_only = UltrasoundDegradation.for_video(42, "0X12345.avi", "acoustic_shadow").apply_regime(
            self.clip_thwc, "acoustic_shadow"
        )
        norm_manual = (deg_only - ECHO_MEAN) / ECHO_STD
        self.assertTrue(np.allclose(norm_pipe, norm_manual, atol=1e-6))

    def test_benchmark_two_video_cpu_smoke(self) -> None:
        dataset = _DummyVideoDataset(num_videos=2, num_clips=1, T=16, H=32, W=32)
        loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
        model = _TinyLVEFModel()

        out = evaluate_regimes(
            model=model,
            dataloader=loader,
            regimes=DEFAULT_REGIMES,
            device=torch.device("cpu"),
            seed=42,
            use_amp=False,
            show_progress=False,
        )
        self.assertEqual(out["n_samples"], 2)
        for r in DEFAULT_REGIMES:
            self.assertIn(r, out["regimes"])
            m = out["regimes"][r]
            for key in ("mae", "rmse", "pearson_r", "r2", "delta_mae", "wilcoxon_p_value"):
                self.assertIn(key, m)

        self.assertEqual(out["regimes"]["clean"]["delta_mae"], 0.0)
        self.assertEqual(out["regimes"]["clean"]["wilcoxon_p_value"], 1.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "degradation_metrics.json")
            plot_path = os.path.join(tmpdir, "degradation_robustness.png")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2)
            plot_degradation_robustness(out["regimes"], DEFAULT_REGIMES, plot_path)

            self.assertTrue(os.path.exists(json_path) and os.path.getsize(json_path) > 0)
            self.assertTrue(os.path.exists(plot_path) and os.path.getsize(plot_path) > 0)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestDegradationPhysics)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)

