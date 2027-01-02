"""
Unit Tests for Quantitative XAI Explainability & Fidelity Metrics
=================================================================
Tests:
  1. GradCAM3D hook registration, gradient propagation, and spatiotemporal upsampling
  2. IoU, Dice, Pointing Game, and Attention Energy Fraction mathematical correctness
  3. Edge cases: all-zero heatmaps, completely mismatched masks, identical masks
  4. Phase-aligned temporal slice interpolation in evaluate_xai_fidelity
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.metrics.explainability import GradCAM3D
from src.metrics.iou import (
    build_myocardial_ring_mask,
    compute_attention_energy_fraction,
    compute_comprehensive_fidelity_metrics,
    compute_dice_coefficient,
    compute_heatmap_iou,
    compute_pointing_game_hit,
)
from src.models.r2plus1d import EchoNetR2Plus1D
from src.data.rasterizer import rasterize_lv_mask
from scripts.evaluate_xai_fidelity import (
    _summarize_ef_stratum,
    _summarize_mask_group,
    compute_peak_artifact_flags,
    interpolate_temporal_slice,
)


def test_iou_identical_masks():
    """Identical binary masks with threshold=0.5 must yield IoU = 1.0 and Dice = 1.0."""
    mask = np.zeros((112, 112), dtype=np.float32)
    mask[30:70, 30:70] = 1.0  # 40x40 square

    heatmap = np.zeros((112, 112), dtype=np.float32)
    heatmap[30:70, 30:70] = 0.8  # Above 0.5 threshold

    iou = compute_heatmap_iou(heatmap, mask, threshold=0.5)
    dice = compute_dice_coefficient(heatmap, mask, threshold=0.5)

    assert np.isclose(iou, 1.0, atol=1e-5)
    assert np.isclose(dice, 1.0, atol=1e-5)


def test_iou_disjoint_masks():
    """Completely disjoint regions must yield IoU = 0.0 and Dice = 0.0."""
    mask = np.zeros((112, 112), dtype=np.float32)
    mask[10:30, 10:30] = 1.0

    heatmap = np.zeros((112, 112), dtype=np.float32)
    heatmap[60:80, 60:80] = 1.0

    iou = compute_heatmap_iou(heatmap, mask, threshold=0.5)
    dice = compute_dice_coefficient(heatmap, mask, threshold=0.5)

    assert iou == 0.0
    assert dice == 0.0


def test_iou_partial_overlap():
    """
    Two 10x10 squares overlapping on a 10x5 region:
    Intersection = 50, Union = 100 + 100 - 50 = 150 -> IoU = 50/150 = 0.3333...
    Dice = 2 * 50 / (100 + 100) = 0.5
    """
    mask = np.zeros((112, 112), dtype=np.float32)
    mask[10:20, 10:20] = 1.0

    heatmap = np.zeros((112, 112), dtype=np.float32)
    heatmap[10:20, 15:25] = 0.9

    iou = compute_heatmap_iou(heatmap, mask, threshold=0.5)
    dice = compute_dice_coefficient(heatmap, mask, threshold=0.5)

    assert np.isclose(iou, 50.0 / 150.0, atol=1e-4)
    assert np.isclose(dice, 0.5, atol=1e-4)


def test_pointing_game_hit_and_miss():
    """Pointing game should return True when peak is in mask, False otherwise."""
    mask = np.zeros((112, 112), dtype=np.float32)
    mask[40:60, 40:60] = 1.0

    # Case 1: Hit (peak inside mask)
    heatmap_hit = np.full((112, 112), 0.1, dtype=np.float32)
    heatmap_hit[50, 50] = 1.0  # inside
    assert compute_pointing_game_hit(heatmap_hit, mask) is True

    # Case 2: Miss (peak outside mask)
    heatmap_miss = np.full((112, 112), 0.1, dtype=np.float32)
    heatmap_miss[10, 10] = 1.0  # outside
    assert compute_pointing_game_hit(heatmap_miss, mask) is False


def test_attention_energy_fraction():
    """Energy fraction should match ratio of within-chamber energy to total energy."""
    mask = np.zeros((10, 10), dtype=np.float32)
    mask[0:5, 0:5] = 1.0  # 25 pixels

    heatmap = np.zeros((10, 10), dtype=np.float32)
    heatmap[0:5, 0:5] = 2.0  # within mask energy = 25 * 2 = 50
    heatmap[5:10, 5:10] = 2.0  # outside mask energy = 25 * 2 = 50
    # Total = 100, Fraction = 50 / 100 = 0.5

    frac = compute_attention_energy_fraction(heatmap, mask)
    assert np.isclose(frac, 0.5, atol=1e-4)


def test_gradcam3d_shape_and_range():
    """GradCAM3D must produce (32, 112, 112) heatmap with values normalized to [0, 1]."""
    model = EchoNetR2Plus1D(pretrained=False)
    grad_cam = GradCAM3D(model=model, target_layer=model.layer4)

    dummy_video = torch.randn(1, 3, 32, 112, 112)
    heatmap, pred_ef = grad_cam.generate_heatmap_with_prediction(dummy_video)

    assert heatmap.shape == (32, 112, 112)
    assert isinstance(pred_ef, float)
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0

    grad_cam.remove_hooks()


def test_interpolate_temporal_slice():
    """Check continuous temporal interpolation between heatmap slices."""
    heatmap = torch.zeros(32, 112, 112)
    heatmap[10] = 2.0
    heatmap[11] = 4.0

    # Midpoint at t=10.5 should be exactly (2.0 + 4.0)/2 = 3.0
    interp = interpolate_temporal_slice(heatmap, 10.5)
    assert np.allclose(interp, 3.0)

    # Exact integer at t=10.0 should be 2.0
    interp_exact = interpolate_temporal_slice(heatmap, 10.0)
    assert np.allclose(interp_exact, 2.0)


def test_ultrasound_degradation():
    """Verify speckle noise, acoustic shadow, and frame drop transformations."""
    from src.data.degradation import UltrasoundDegradation

    degrader = UltrasoundDegradation(seed=42)
    video = np.full((32, 112, 112, 3), 0.5, dtype=np.float32)

    # 1. Speckle noise should introduce variance around 0.5
    noisy = degrader.add_speckle_noise(video, severity=0.2)
    assert noisy.shape == video.shape
    assert not np.allclose(noisy, video)
    assert noisy.min() >= 0.0 and noisy.max() <= 1.0

    # 2. Acoustic shadowing should attenuate signal in a central sector
    shadowed = degrader.apply_acoustic_shadowing(video, attenuation_factor=0.8, center_angle_deg=0.0)
    assert shadowed.shape == video.shape
    assert shadowed.min() < 0.5  # Signal is attenuated inside shadow cone
    assert shadowed.max() <= 0.5  # Outside shadow remains at most original 0.5

    # 3. Frame dropout should copy/freeze frames
    dropped = degrader.apply_frame_dropout(video, drop_rate=0.5, mode="freeze")
    assert dropped.shape == video.shape

    # 4. PyTorch tensor support
    tensor_video = torch.full((1, 3, 32, 112, 112), 0.5, dtype=torch.float32)
    compound = degrader.apply_compound_degradation(tensor_video, severity="moderate")
    assert isinstance(compound, torch.Tensor)
    assert compound.shape == tensor_video.shape


def test_clinical_report_generator():
    """Verify clinical classification, fidelity trust scoring, and NLP narrative."""
    from src.clinical.report import ClinicalReportGenerator

    gen = ClinicalReportGenerator()

    # Case 1: Normal LVEF (60%) with High Fidelity (IoU = 0.5)
    rep_normal = gen.generate_report(
        patient_id="0X001",
        predicted_ef=60.0,
        true_ef=58.0,
        iou_ed=0.52,
        iou_es=0.48,
        pointing_hit=True,
    )
    assert rep_normal["classification"]["severity"] == "Normal"
    assert rep_normal["fidelity"]["fidelity_level"] == "High Anatomical Fidelity"
    assert rep_normal["fidelity"]["spurious_attention_warning"] is False
    assert "Normal LV Systolic Function" in rep_normal["markdown_report"]

    # Case 2: Severe LVEF (24%) with Low Fidelity (IoU = 0.15) -> screening alerts + spurious warning
    rep_severe = gen.generate_report(
        patient_id="0X002",
        predicted_ef=24.0,
        true_ef=22.0,
        iou_ed=0.15,
        iou_es=0.10,
        pointing_hit=False,
    )
    assert rep_severe["classification"]["severity"] == "Severe"
    assert rep_severe["fidelity"]["fidelity_level"] == "Low Anatomical Fidelity"
    assert rep_severe["fidelity"]["spurious_attention_warning"] is True
    assert len(rep_severe["clinical_alerts"]) >= 2  # <35% + <30% + low fidelity flags
    # Research-safe wording check: no prescriptive ICD/GDMT/hospitalization commands
    combined_text = (rep_severe["narrative"] + " " + " ".join(rep_severe["clinical_alerts"])).lower()
    assert "4-pillar gdmt" not in combined_text
    assert "hospitalization threshold" not in combined_text
    assert "primary prevention criteria for implantable" not in combined_text
    assert "±4.2%" in rep_severe["narrative"]
    assert "-10.2%" in rep_severe["narrative"] and "+11.8%" in rep_severe["narrative"]

    # Case 3: No ground-truth masks -> omit "Explanation fidelity unverified"
    rep_live = gen.generate_report(patient_id="LIVE_01", predicted_ef=55.0)
    assert "explanation fidelity unverified" not in rep_live["narrative"].lower()
    assert "explanation fidelity unverified" not in rep_live["markdown_report"].lower()

    # Case 4: Quality warning abstention copy
    rep_qc = gen.generate_report(
        patient_id="BAD_01",
        predicted_ef=48.0,
        quality_warning=True,
        quality_reason="Blank input detected.",
    )
    assert rep_qc["quality_warning"] is True
    assert any("ABSTENTION" in a for a in rep_qc["clinical_alerts"])
    assert "abstention" in rep_qc["narrative"].lower()


def test_lvef_estimator_pipeline(tmp_path=None):
    """Verify LVEFEstimator initialization, checkpoint loading, and explain method."""
    import tempfile
    import os
    from src.inference import LVEFEstimator

    # Save a temporary dummy model checkpoint
    model = EchoNetR2Plus1D(pretrained=False)
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp_ckpt:
        ckpt_path = tmp_ckpt.name
        torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    # Save a companion dummy .npy video: (64, 112, 112, 3) uint8
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as tmp_video:
        video_path = tmp_video.name
        dummy_frames = np.full((64, 112, 112, 3), 128, dtype=np.uint8)
        np.save(video_path, dummy_frames)

    try:
        estimator = LVEFEstimator(checkpoint_path=ckpt_path, device="cpu", num_clips=2)

        # 1. Test multi-clip prediction
        result = estimator.predict(video_path)
        assert "predicted_lvef" in result
        assert "clinical_category" in result
        assert "ase_classification" in result
        assert "summary" in result
        assert 10.0 <= result["predicted_lvef"] <= 85.0

        # 2. Test 3D Grad-CAM explanation
        raw_frames, heatmap_3d, clip_ef = estimator.explain(video_path, start_frame=0)
        assert raw_frames.shape == (32, 112, 112, 3)
        assert heatmap_3d.shape == (32, 112, 112)
        assert isinstance(clip_ef, float)
    finally:
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
        if os.path.exists(video_path):
            os.remove(video_path)


def test_lv_polygon_slit_free_rasterization():
    """EchoNet-Dynamic row 0 major axis must not carve a vertical slit in the LV mask."""
    from scipy.ndimage import binary_fill_holes, label

    # Row 0: longitudinal major axis from apex (56, 18) to mitral base midpoint (56, 86)
    x1 = [56.0]
    y1 = [18.0]
    x2 = [56.0]
    y2 = [86.0]

    # Rows 1..20: 20 transverse Simpson's disk chords (including swapped left/right on row 10)
    ys = np.linspace(20.0, 84.0, 20)
    for i, y in enumerate(ys):
        frac = (y - 20.0) / 64.0
        half_w = 2.0 + 18.0 * np.sin(np.pi * (frac ** 0.7))
        xl, xr = 56.0 - half_w, 56.0 + half_w
        if i % 5 == 0:
            x1.append(xr)
            x2.append(xl)
        else:
            x1.append(xl)
            x2.append(xr)
        y1.append(float(y))
        y2.append(float(y))

    mask = rasterize_lv_mask(x1, y1, x2, y2, orig_shape=(112, 112), target_shape=(112, 112))
    assert mask.shape == (112, 112)
    assert mask.dtype == np.uint8
    assert mask.sum() > 800

    # Single connected component and zero interior holes/slits
    _, num_components = label(mask)
    assert num_components == 1, f"Expected 1 connected component, got {num_components}"
    filled = binary_fill_holes(mask).astype(np.uint8)
    assert np.array_equal(mask, filled), "LV mask contains interior holes or a vertical slit"

    # Horizontal midline row must be a single contiguous run of 1s (no zero gap down x=56)
    mid_row = mask[52]
    fg_cols = np.flatnonzero(mid_row)
    assert fg_cols.size > 20
    assert np.all(mid_row[fg_cols[0] : fg_cols[-1] + 1] == 1), "Detected interior slit at midline"


def test_gradcam3d_cam_modes_and_layer_resolution():
    """Verify relu/abs/neg_relu modes and string resolution for layer3 vs layer4."""
    model = EchoNetR2Plus1D(pretrained=False)
    dummy_video = torch.randn(1, 3, 32, 112, 112)

    # Layer 4 resolution check
    with GradCAM3D(model=model, target_layer="layer4", cam_mode="relu") as gc4:
        assert gc4.target_layer is model.layer4
        hm_relu, pred_ef = gc4.generate_heatmap_with_prediction(dummy_video, cam_mode="relu")
        hm_abs = gc4.generate_heatmap(dummy_video, cam_mode="abs")
        hm_neg = gc4.generate_heatmap(dummy_video, cam_mode="neg_relu")
        assert gc4.activations.shape[2:] == (4, 7, 7), f"Unexpected layer4 shape: {gc4.activations.shape}"
        assert hm_relu.shape == (32, 112, 112)
        assert hm_abs.shape == (32, 112, 112)
        assert hm_neg.shape == (32, 112, 112)
        assert isinstance(pred_ef, float)
        for hm in (hm_relu, hm_abs, hm_neg):
            assert 0.0 <= float(hm.min()) <= float(hm.max()) <= 1.0

    # Layer 3 resolution check (8x14x14 spatiotemporal feature map)
    with GradCAM3D(model=model, target_layer="layer3", cam_mode="abs") as gc3:
        assert gc3.target_layer is model.backbone.layer3
        hm3 = gc3.generate_heatmap(dummy_video)
        assert gc3.activations.shape[2:] == (8, 14, 14), f"Unexpected layer3 shape: {gc3.activations.shape}"
        assert hm3.shape == (32, 112, 112)
        assert 0.0 <= float(hm3.min()) <= float(hm3.max()) <= 1.0

    # Deterministic check: negative-weighted activation erased by relu, kept by abs & neg_relu
    class _SignedConvModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer4 = nn.Conv3d(3, 3, kernel_size=1, bias=False)
            with torch.no_grad():
                self.layer4.weight.zero_()
                for c in range(3):
                    self.layer4.weight[c, c, 0, 0, 0] = 1.0
            self.sign = nn.Parameter(torch.tensor([-1.0]))

        def forward(self, x):
            feat = self.layer4(x)
            return (feat.mean(dim=(1, 2, 3, 4)) * self.sign).view(x.shape[0])

    signed_model = _SignedConvModel()
    var_input = (
        torch.linspace(0.5, 2.0, 4 * 8 * 8)
        .reshape(1, 1, 4, 8, 8)
        .expand(1, 3, 4, 8, 8)
        .clone()
    )
    with GradCAM3D(model=signed_model, target_layer="layer4", cam_mode="relu") as gcs:
        hm_r = gcs.generate_heatmap(var_input, cam_mode="relu")
        hm_a = gcs.generate_heatmap(var_input, cam_mode="abs")
        hm_n = gcs.generate_heatmap(var_input, cam_mode="neg_relu")
        assert float(hm_r.max()) == 0.0
        assert float(hm_a.max()) == 1.0 and float(hm_n.max()) == 1.0
        assert torch.allclose(hm_a, hm_n, atol=1e-5)

    # Anti-cancellation check: opposing-sign channels where post-sum abs(sum(w*A))
    # would collapse to relu, while pre-pooling/weighting abs preserves both channels.
    class _OpposingChannelsModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer4 = nn.Conv3d(3, 2, kernel_size=1, bias=False)
            with torch.no_grad():
                self.layer4.weight.zero_()
                self.layer4.weight[0, 0, 0, 0, 0] = 1.0
                self.layer4.weight[1, 1, 0, 0, 0] = 1.0
            self.fc_w = nn.Parameter(torch.tensor([2.0, -1.0]))

        def forward(self, x):
            feat = self.layer4(x)
            pooled = feat.mean(dim=(2, 3, 4))  # (B, 2)
            return (pooled * self.fc_w).sum(dim=1)

    opp_model = _OpposingChannelsModel()
    opp_vid = torch.zeros(1, 3, 4, 8, 8)
    opp_vid[0, 0] = 1.0            # positive channel dominates everywhere
    opp_vid[0, 1, :, :4, :] = 1.0  # negative channel active in top half (net sum: 2-1=1 > 0)
    with GradCAM3D(model=opp_model, target_layer="layer4", cam_mode="relu") as gco:
        hm_r_opp = gco.generate_heatmap(opp_vid, cam_mode="relu")
        hm_a_opp = gco.generate_heatmap(opp_vid, cam_mode="abs")
        hm_n_opp = gco.generate_heatmap(opp_vid, cam_mode="neg_relu")
        # Top half has higher magnitude under pre-weighting abs (2*1 + 1*1 = 3 vs 2*1 = 2)
        # while bottom half is higher under relu (2*1 = 2 vs 2*1 - 1*1 = 1).
        assert float(hm_r_opp[:, 0, 0].mean()) < float(hm_r_opp[:, 6, 0].mean())
        assert float(hm_a_opp[:, 0, 0].mean()) > float(hm_a_opp[:, 6, 0].mean())
        assert float(hm_n_opp.max()) == 0.0
        assert not torch.allclose(hm_r_opp, hm_a_opp)

    # Invalid cam_mode must raise ValueError
    try:
        GradCAM3D(model=model, target_layer="layer4", cam_mode="invalid")
        raise AssertionError("Expected ValueError for invalid cam_mode")
    except ValueError:
        pass


def test_dir_layercam_default_sign_flip_and_zero_guard():
    """Verify dir_layercam defaults to layer3, flips sign at 50%, preserves cancellation, and guards zeros."""
    model = EchoNetR2Plus1D(pretrained=False)
    with GradCAM3D(model=model) as gc_def:
        assert gc_def.cam_mode == "dir_layercam"
        assert gc_def.target_layer is model.backbone.layer3

    # Deterministic spatial signed map S = sum_c(G * A)
    # Left half: positive (+2.0), Right half: negative (-3.0)
    class _DirLayerCamModel3C(nn.Module):
        def __init__(self, bias_val: float):
            super().__init__()
            self.layer3 = nn.Conv3d(3, 2, kernel_size=1, bias=False)
            with torch.no_grad():
                self.layer3.weight.zero_()
                self.layer3.weight[0, 0, 0, 0, 0] = 1.0
                self.layer3.weight[1, 1, 0, 0, 0] = 1.0
            self.bias = nn.Parameter(torch.tensor(bias_val, dtype=torch.float32))

        def forward(self, x):
            feat = self.layer3(x)
            # Direct spatial sensitivity: G0 = +1, G1 = -1 -> S = A0 - A1
            return (feat[:, 0] - feat[:, 1]).mean(dim=(1, 2, 3)) + self.bias

    x_vid = torch.zeros(1, 3, 4, 8, 8)
    x_vid[0, 0, :, :, :4] = 3.0   # left: A0=3, A1=1 -> S = +2
    x_vid[0, 1, :, :, :4] = 1.0
    x_vid[0, 0, :, :, 4:] = 1.0   # right: A0=1, A1=4 -> S = -3
    x_vid[0, 1, :, :, 4:] = 4.0

    # Case 1: y_hat >= 50.0 -> d = +1 -> left half active, right half zero
    m_high = _DirLayerCamModel3C(bias_val=60.0)
    with GradCAM3D(model=m_high, target_layer="layer3", cam_mode="dir_layercam", dir_threshold=50.0) as gc_hi:
        hm_hi, pred_hi = gc_hi.generate_heatmap_with_prediction(x_vid)
        assert pred_hi >= 50.0
        assert float(hm_hi[:, :, :2].mean()) > 0.9
        assert float(hm_hi[:, :, 6:].max()) == 0.0

    # Case 2: y_hat < 50.0 -> d = -1 -> right half active, left half zero
    m_low = _DirLayerCamModel3C(bias_val=30.0)
    with GradCAM3D(model=m_low, target_layer="layer3", cam_mode="dir_layercam", dir_threshold=50.0) as gc_lo:
        hm_lo, pred_lo = gc_lo.generate_heatmap_with_prediction(x_vid)
        assert pred_lo < 50.0
        assert float(hm_lo[:, :, 6:].mean()) > 0.9
        assert float(hm_lo[:, :, :2].max()) == 0.0

    # Case 3: Exact zero-map guard when max <= 1e-8
    x_zero = torch.zeros(1, 3, 4, 8, 8)
    with GradCAM3D(model=m_high, target_layer="layer3", cam_mode="dir_layercam") as gc_zero:
        hm_z = gc_zero.generate_heatmap(x_zero)
        assert hm_z.shape == (4, 8, 8)
        assert torch.all(hm_z == 0.0)
        assert torch.all(torch.isfinite(hm_z))


def test_peak_artifact_flags():
    """Verify border_peak (<=4px) and out_of_fan_peak (fan<=0.02) detection."""
    fan = np.zeros((112, 112), dtype=np.float32)
    fan[20:90, 20:90] = 0.5  # valid sector inside center

    hm_edge = np.zeros((112, 112), dtype=np.float32)
    hm_edge[2, 50] = 1.0  # within 4px border AND outside fan
    f_edge = compute_peak_artifact_flags(hm_edge, fan, border_px=4, fan_threshold=0.02)
    assert f_edge["border_peak"] == 1
    assert f_edge["out_of_fan_peak"] == 1

    hm_center = np.zeros((112, 112), dtype=np.float32)
    hm_center[50, 50] = 1.0  # inside fan and far from border
    f_center = compute_peak_artifact_flags(hm_center, fan, border_px=4, fan_threshold=0.02)
    assert f_center["border_peak"] == 0
    assert f_center["out_of_fan_peak"] == 0


def test_inference_clamping_calibration_and_quality_gate():
    """Verify [10, 85] clamping, dynamic calibration + fallback, and QC abstention."""
    import json
    import tempfile
    from src.inference import LVEFEstimator

    model = EchoNetR2Plus1D(pretrained=False)
    # Push regression head bias very high to verify consistent [10.0, 85.0] clamping
    with torch.no_grad():
        for m in model.backbone.fc.modules():
            if isinstance(m, nn.Linear):
                m.weight.zero_()
                m.bias.fill_(150.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "high_bias.pt")
        torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

        # Blank / non-sector video (all zeros) -> must trigger QC warning & abstention
        blank_path = os.path.join(tmpdir, "blank.npy")
        np.save(blank_path, np.zeros((64, 112, 112, 3), dtype=np.uint8))

        missing_cal = os.path.join(tmpdir, "does_not_exist.json")
        est = LVEFEstimator(
            checkpoint_path=ckpt_path,
            device="cpu",
            num_clips=2,
            calibration_path=missing_cal,
        )

        # Missing calibration JSON -> fallback calibration_available=False, calibrated_lvef=None
        pred = est.predict(blank_path)
        assert pred["overall_lvef"] == 85.0
        assert pred["predicted_lvef"] == 85.0
        assert pred["calibration_available"] is False
        assert pred["calibrated_lvef"] is None
        assert pred["quality_warning"] is True
        assert pred["quality_reason"]

        det = est.explain_detailed(blank_path)
        assert det["overall_lvef"] == 85.0
        assert det["explained_clip_lvef"] == 85.0
        assert det["clip_index"] in (0, 1)
        assert det["start_frame"] == 0
        assert det["target_layer"] == "layer3"
        assert det["cam_mode"] == "dir_layercam"
        assert det["quality_warning"] is True
        assert det["spatial_focus"]["anatomical_region"] == "Unverified / Low-Quality Input"
        assert det["calibration_available"] is False
        assert det["calibrated_lvef"] is None

        # Present calibration JSON -> dynamically loads slope/intercept & screening flags
        cal_path = os.path.join(tmpdir, "calibration_4clip.json")
        with open(cal_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "protocol": {"calibration_fit_split": "VAL"},
                    "calibration_params": {
                        "slope": 0.5,
                        "intercept": 10.0,
                        "clip_min": 10.0,
                        "clip_max": 85.0,
                    },
                    "youden_cutoffs_raw": {"ef_lt_50": 54.0, "ef_lt_40": 48.0, "ef_lt_35": 44.0},
                    "youden_cutoffs_calibrated": {"ef_lt_50": 53.0, "ef_lt_40": 47.0, "ef_lt_35": 43.0},
                },
                f,
            )
        est_cal = LVEFEstimator(
            checkpoint_path=ckpt_path,
            device="cpu",
            num_clips=2,
            calibration_path=cal_path,
        )
        pred_cal = est_cal.predict(blank_path)
        assert pred_cal["calibration_available"] is True
        assert np.isclose(pred_cal["calibrated_lvef"], 52.5, atol=0.1)  # 0.5*85 + 10 = 52.5
        assert pred_cal["screening_flags"]["ef_lt_50"]["screen_positive_calibrated"] is True
        assert pred_cal["screening_flags"]["ef_lt_40"]["screen_positive_calibrated"] is False


def test_myocardial_wall_mask_and_top_k_metrics():
    """Verify dilated myocardial wall mask construction and top_k_fraction metrics."""
    cavity = np.zeros((112, 112), dtype=np.uint8)
    cavity[40:70, 40:70] = 1

    wall = build_myocardial_ring_mask(cavity, dilation_px=6)
    assert wall.shape == (112, 112)
    assert wall.dtype == np.uint8
    assert np.all(wall[cavity == 1] == 1), "Wall mask must contain full LV cavity"
    assert wall.sum() > cavity.sum(), "Dilated wall mask must expand beyond cavity"
    # 6 px straight out from row 40 should be included; 7 px straight out should not
    assert wall[34, 55] == 1
    assert wall[33, 55] == 0

    # Empty cavity remains empty
    empty_wall = build_myocardial_ring_mask(np.zeros((112, 112), dtype=np.uint8), dilation_px=6)
    assert empty_wall.sum() == 0

    # Heatmap placed in the myocardial ring (outside cavity, inside dilated wall)
    ring_heatmap = np.zeros((112, 112), dtype=np.float32)
    ring_heatmap[35:39, 45:65] = 0.8  # 80 pixels in wall ring only

    m_cavity = compute_comprehensive_fidelity_metrics(ring_heatmap, cavity, threshold=0.5)
    m_wall = compute_comprehensive_fidelity_metrics(ring_heatmap, wall, threshold=0.5)
    assert m_cavity["iou"] == 0.0 and m_cavity["pointing_game_hit"] == 0.0
    assert m_wall["iou"] > 0.0 and m_wall["pointing_game_hit"] == 1.0
    assert np.isclose(m_wall["energy_fraction"], 1.0, atol=1e-6)

    # top_k_fraction picks brightest positive pixels even when values are below 0.5
    low_hm = np.zeros((10, 10), dtype=np.float32)
    low_mask = np.zeros((10, 10), dtype=np.uint8)
    low_mask[2:4, 2:7] = 1  # 10 pixels (10% of 100)
    low_hm[2:4, 2:7] = 0.3  # Below 0.5 fixed threshold
    assert compute_heatmap_iou(low_hm, low_mask, threshold=0.5) == 0.0
    assert np.isclose(compute_heatmap_iou(low_hm, low_mask, top_k_fraction=0.10), 1.0)
    assert np.isclose(compute_dice_coefficient(low_hm, low_mask, top_k_fraction=0.10), 1.0)

    # All-zero heatmap under top_k_fraction yields 0.0 overlap against non-empty mask
    assert compute_heatmap_iou(np.zeros((10, 10), dtype=np.float32), low_mask, top_k_fraction=0.2) == 0.0

    # Verify EF-stratified summary and p-value fields
    records = [
        {
            "True_EF": ef,
            "EF_Abs_Error": err,
            "ED_IoU": iou, "ES_IoU": iou, "Mean_IoU": iou,
            "ED_Dice": iou, "ES_Dice": iou, "Mean_Dice": iou,
            "ED_Pointing_Hit": 1, "ES_Pointing_Hit": 1, "Mean_Pointing_Hit": 1.0,
            "ED_Energy_Fraction": en, "ES_Energy_Fraction": en, "Mean_Energy_Fraction": en,
            "ED_Wall_IoU": min(1.0, iou + 0.2), "ES_Wall_IoU": min(1.0, iou + 0.2), "Mean_Wall_IoU": min(1.0, iou + 0.2),
            "ED_Wall_Dice": min(1.0, iou + 0.2), "ES_Wall_Dice": min(1.0, iou + 0.2), "Mean_Wall_Dice": min(1.0, iou + 0.2),
            "ED_Wall_Pointing_Hit": 1, "ES_Wall_Pointing_Hit": 1, "Mean_Wall_Pointing_Hit": 1.0,
            "ED_Wall_Energy_Fraction": min(1.0, en + 0.2), "ES_Wall_Energy_Fraction": min(1.0, en + 0.2), "Mean_Wall_Energy_Fraction": min(1.0, en + 0.2),
        }
        for ef, err, iou, en in [(55.0, 2.0, 0.5, 0.6), (45.0, 4.0, 0.3, 0.4), (30.0, 6.0, 0.1, 0.2)]
    ]
    summary = _summarize_mask_group(records, prefix="")
    ov = summary["overall_fidelity"]
    for key in (
        "pearson_p_value_iou_vs_ef_error",
        "spearman_p_value_iou_vs_ef_error",
        "pearson_p_value_energy_vs_ef_error",
        "spearman_p_value_energy_vs_ef_error",
    ):
        assert key in ov and 0.0 <= ov[key] <= 1.0
    assert _summarize_ef_stratum([r for r in records if r["True_EF"] >= 50.0])["count"] == 1
    assert _summarize_ef_stratum([])["count"] == 0


if __name__ == "__main__":
    import inspect
    import traceback

    test_functions = [
        (name, fn)
        for name, fn in inspect.getmembers(sys.modules[__name__], inspect.isfunction)
        if name.startswith("test_")
    ]

    passed = 0
    failed = 0
    for name, fn in test_functions:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except Exception:
            print(f"[FAIL] {name}")
            traceback.print_exc()
            failed += 1

    print(f"\nSummary: {passed}/{len(test_functions)} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)


