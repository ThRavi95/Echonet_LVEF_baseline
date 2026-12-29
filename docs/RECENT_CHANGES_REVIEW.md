# Recent Changes Technical Review (Dec 27–29, 2026)

**Review Scope:** Commits `c0427a6` through `ca11655` (4 commits) + uncommitted working tree diff on `outputs/test_metrics.json`  
**Branch:** `main` (`0` ahead / `0` behind `origin/main`)  
**Mode:** Strict read-only codebase audit

---

## 1. Change-by-Change Diff Audit

### Commit `c0427a6` (`2026-12-28 10:53:35 +0530`) — Runtime & UI Hardening
- **`app.py`:** Replaced deprecated `cm.get_cmap("jet")` with `matplotlib.colormaps["jet"]` (with fallback). Replaced ad-hoc multipart parsing with stdlib `email.parser.BytesParser`. Switched `HTTPServer` to `ThreadingHTTPServer`, added `_UPLOAD_LOCK` and `_ESTIMATOR_LOCK`, added `GET /api/samples`, raw cineloop preview after `/api/predict`, and reset of stale XAI state on new prediction.
- **`src/metrics/explainability.py`:** Updated `overlay_heatmap_on_video()` to use `matplotlib.colormaps[colormap]` with fallback.
- **`src/inference.py`, `src/training/engine.py`, `scripts/evaluate_xai_fidelity.py`:** Wrapped `torch.load(..., weights_only=False)` in `try/except TypeError` for older PyTorch versions.
- **`tests/test_xai_fidelity.py`:** Added `sys.path` setup and standalone `__main__` test runner.
- **Assessment:** Clean, targeted compatibility fixes. Remaining minor gaps noted in Section 3 (in-memory `_UPLOAD_STORE` growth and inconsistent `weights_only` fallback in two scripts).

### Commit `fe6e285` (`2026-12-28 21:18:49 +0530`) — Objective 4 Rasterization, Grad-CAM Modes & Fidelity Metrics
- **`src/data/rasterizer.py`:** Added `_principal_axis()` and `_detect_longitudinal_axis_row()` to exclude EchoNet-Dynamic row 0 (apex-to-base axis) when drawing the closed LV polygon, preventing an interior vertical slit. Added consistent lateral side assignment (`+normal` vs `-normal`) to avoid bowtie crossings and optional apex/base cap endpoints only when strictly outside chord span.
- **`src/metrics/explainability.py`:** Added `VALID_CAM_MODES = ("relu", "abs", "neg_relu")`, dotted-string `target_layer` resolution (`"layer4"`, `"layer3"`), and per-call `cam_mode` override.
- **`src/metrics/iou.py`:** Added `build_myocardial_ring_mask(cavity_mask, dilation_px=6)` and `_binarize_heatmap(..., top_k_fraction=...)` across `compute_heatmap_iou`, `compute_dice_coefficient`, and `compute_comprehensive_fidelity_metrics`.
- **`scripts/evaluate_xai_fidelity.py`:** Added `_compute_correlations()` (with exact p-values), `_summarize_mask_group()`, `_summarize_ef_stratum()`, myocardial wall metrics alongside cavity metrics, EF-stratified summaries (`>=50`, `40–50`, `<40`), visualization overlays with cyan dotted wall contour, and CLI flags `--output_name`, `--target_layer`, `--cam_mode`, `--top_k`.
- **Assessment:** Sound mathematical and geometric fixes; well covered by unit tests. However, existing `outputs/xai_metrics.json` predates this commit and is now stale/incompatible with the new schema.

### Commit `362404d` (`2026-12-28 23:15:06 +0530`) — Objective 1 Degradation Physics & Hardened Benchmark
- **`src/data/degradation.py`:** Enforced `[0.0, 1.0]` / `uint8` domain via `validate_unit_range()` (rejects z-scored negative values and NaN/Inf). Registered 8 standardized regimes (`DEGRADATION_REGIMES`), deterministic BLAKE2b seeding (`derive_video_seed`), explicit shape/layout inference (`_infer_layout`) for `BCTHW`, `CTHW`, `THWC`, `THW`, and `degrade_and_normalize()`.
- **`scripts/benchmark_degradation_robustness.py`:** Replaced legacy benchmark with `RawEchoNetMultiClipDataset` (loads raw `[0,1]` via `mean=0.0, std=1.0`), `DataLoader`, CUDA AMP (`torch.amp.autocast("cuda")`), frozen model evaluation under `torch.no_grad()`, paired Wilcoxon signed-rank test, `degradation_metrics.json`, and 2-panel `degradation_robustness.png`.
- **`tests/test_degradation_physics.py`:** Added 7 focused unit tests including a 2-video CPU benchmark smoke test.
- **Assessment:** Physically rigorous and cleanly engineered. Needs actual execution against the EchoNet-Dynamic `TEST` split to populate `outputs/degradation_metrics.json` and `outputs/degradation_robustness.png`.

### Commit `ca11655` (`2026-12-28 23:44:59 +0530`) — Grad-CAM `abs` Mode Anti-Cancellation Fix
- **`src/metrics/explainability.py`:** Updated `active_mode == "abs"` branch to compute `weights = torch.mean(torch.abs(gradients), dim=(2,3,4), keepdim=True)` and `cam = torch.sum(weights * torch.abs(activations), dim=1, keepdim=True)` so opposing-sign channels do not cancel prior to taking absolute value.
- **`scripts/evaluate_xai_fidelity.py`:** Explicitly passed `cam_mode=args.cam_mode` into `grad_cam.generate_heatmap_with_prediction(...)`.
- **`tests/test_xai_fidelity.py`:** Added `_OpposingChannelsModel` regression test verifying pre-weighting `abs` differs from `relu` and preserves opposing-sign channel magnitude.
- **Assessment:** Correct fix for negative-weight cancellation in regression heads.

### Uncommitted Working-Tree Diff (`outputs/test_metrics.json`)
- Committed `HEAD` `outputs/test_metrics.json` has `sample_count: 1288`, `mae: 4.0706`, `rmse: 5.4864`, `pearson_r: 0.8960`, `r2: 0.8012` — **exact match** to untracked `outputs/val_metrics.json` and `best_r2plus1d_lvef.pt` `best_val_mae`.
- Local working tree modifies `outputs/test_metrics.json` to `sample_count: 1277`, `mae: 4.1808`, `rmse: 5.6848`, `pearson_r: 0.8892`, `r2: 0.7838`, `binary_low_ef_sensitivity: 0.6842`.

---

## 2. Cross-Module Integration & Compatibility Check

| Check | Status | Notes |
| :--- | :--- | :--- |
| Normalization order (`[0,1]` degrade → clamp → `(x-0.12)/0.18`) | PASS | `src/config.py`, `src/data/io.py`, `src/data/degradation.py`, `scripts/benchmark_degradation_robustness.py`, and `src/inference.py` all use `mean=0.12`, `std=0.18`. `RawEchoNetMultiClipDataset` passes `mean=0.0, std=1.0` to avoid double normalization. |
| `torch.load` PyTorch compatibility | PARTIAL | `src/inference.py:65`, `src/training/engine.py:249`, `scripts/evaluate_xai_fidelity.py:124`, and `scripts/benchmark_degradation_robustness.py:143` have `try/except TypeError` around `weights_only=False`. `kaggle/train_kaggle.py:336` and `scripts/test_training_engine_smoketest.py:126` do not. |
| Matplotlib 3.9+ colormap API | PASS | Both `app.py:92-96` and `src/metrics/explainability.py:284-288` prefer `matplotlib.colormaps[name]` with fallback to `cm.get_cmap`. |
| `GradCAM3D` API consistency (`inference.py` vs `evaluate_xai_fidelity.py`) | PARTIAL | `evaluate_xai_fidelity.py` exposes `--target_layer` and `--cam_mode`; `src/inference.py:169` hardcodes `target_layer=self.model.layer4` and default `cam_mode="relu"`. |
| `ClinicalReportGenerator` integration | PASS (API) / GAP (calibration) | `app.py` and `inference.py` invoke `generate_report(...)` consistently. `assess_explanation_fidelity()` thresholds (`0.40`/`0.25`) have not been validated against post-fix `layer3`/`layer4` Grad-CAM metrics. |
| `outputs/xai_metrics.json` schema vs `evaluate_xai_fidelity.py` | FAIL (stale artifact) | Existing JSON lacks `target_layer`, `cam_mode`, `top_k_fraction`, `myocardial_wall_metrics`, `normal_ef_metrics`, `mild_ef_metrics`, `reduced_ef_metrics`, and p-values. |
| `scripts/benchmark_degradation_robustness.py` vs `outputs/` | GAP (not yet run) | `outputs/degradation_metrics.json` and `outputs/degradation_robustness.png` do not exist. |

---

## 3. Ranked Findings

### High

1. **Uncommitted `VAL`/`TEST` Metric Swap in `outputs/test_metrics.json`** *(Verified data mismatch)*
   - **Location:** `outputs/test_metrics.json` (lines 1–15) vs `outputs/val_metrics.json` (lines 1–14)
   - **Evidence:** `HEAD` committed `VAL` metrics (`sample_count: 1288`, `mae: 4.0706`) under `outputs/test_metrics.json`. The working tree now has true `TEST` metrics (`sample_count: 1277`, `mae: 4.1808`), uncommitted, alongside untracked `outputs/val_metrics.json`.
   - **Minimal Fix:** Stage and commit both `outputs/test_metrics.json` and `outputs/val_metrics.json` together after verifying the split source.

2. **Stale Pre-Fix `outputs/xai_metrics.json` and Fidelity PNGs** *(Verified data mismatch)*
   - **Location:** `outputs/xai_metrics.json` (`evaluation_timestamp: "2026-12-28 14:55:19"`), `outputs/0X*_fidelity.png`
   - **Evidence:** Generated 6–9 hours before commits `fe6e285` (slit-free LV rasterizer, `cam_mode`, `layer3`, myocardial wall, EF strata) and `ca11655` (pre-weighting `abs` fix). Reports `iou_mean: 0.0726`, `pointing_game_accuracy: 0.0078`, and lacks the new schema fields.
   - **Minimal Fix:** Re-run `scripts/evaluate_xai_fidelity.py` on the `TEST` split for target configurations (e.g., `layer4+relu`, `layer4+abs`, `layer3+abs`) and overwrite/archive stale outputs.

3. **Objective 1 Robustness Benchmark Outputs Missing** *(Verified gap)*
   - **Location:** `outputs/` (missing `degradation_metrics.json` and `degradation_robustness.png`)
   - **Evidence:** `scripts/benchmark_degradation_robustness.py` passed unit smoke testing, but no full `TEST`-split EchoNet-Dynamic run artifact exists.
   - **Minimal Fix:** Run `scripts/benchmark_degradation_robustness.py --checkpoint outputs/best_r2plus1d_lvef.pt --data_dir <path> --output_dir outputs` on GPU.

### Medium

4. **`LVEFEstimator.explain()` Hardcodes `layer4` and `relu` Mode** *(Verified integration gap)*
   - **Location:** `src/inference.py:169`
   - **Evidence:** Calls `GradCAM3D(model=self.model, target_layer=self.model.layer4)` without exposing `target_layer` or `cam_mode`, preventing `app.py` and callers from switching to `cam_mode="abs"` or `"layer3"` if post-fix Objective 4 evaluation favors them.
   - **Minimal Fix:** Add optional `target_layer: str = "layer4"` and `cam_mode: str = "relu"` parameters to `LVEFEstimator.explain()` and pass through to `GradCAM3D`.

5. **Unbounded In-Memory Upload Cache & Filename Collisions in `app.py`** *(Suspected/verified operational risk)*
   - **Location:** `app.py:1106` (`_UPLOAD_STORE[fname] = raw_bytes`), `app.py:1098`
   - **Evidence:** Uploaded video bytes are stored in process memory indefinitely with no eviction or size cap, and keyed solely by `os.path.basename(part_filename)`.
   - **Minimal Fix:** Enforce a max upload count/byte cap (or store temp files with TTL cleanup) and key entries by a generated UUID.

### Low

6. **Minor `torch.load` Fallback Inconsistency** *(Verified inconsistency)*
   - **Location:** `kaggle/train_kaggle.py:336`, `scripts/test_training_engine_smoketest.py:126`
   - **Evidence:** Both call `torch.load(..., weights_only=False)` directly without the `except TypeError:` fallback used in `src/inference.py:65`, `src/training/engine.py:249`, `scripts/evaluate_xai_fidelity.py:124`, and `scripts/benchmark_degradation_robustness.py:143`.
   - **Minimal Fix:** Extract a tiny shared loader helper or add the same `try/except TypeError` guard.

7. **PyTorch `UserWarning` in `GradCAM3D` Backward Hook** *(Verified warning)*
   - **Location:** `src/metrics/explainability.py:134, 246`
   - **Evidence:** `test_xai_fidelity.py` emits `UserWarning: Full backward hook is firing when gradients are computed with respect to module outputs since no inputs require gradients.` Harmless functionally, noisy in evaluation logs.
   - **Minimal Fix:** Leave as-is (or register a tensor hook on `output_tensor.register_hook(...)` inside `_forward_hook` if clean logs are desired).

---

## 4. Verified Test Results

| Command | Exit Code | Result | Duration |
| :--- | :---: | :--- | :--- |
| `.\.venv\Scripts\python.exe tests\test_degradation_physics.py` | `0` | **7/7 passed** (`OK`) | `0.602s` |
| `.\.venv\Scripts\python.exe tests\test_xai_fidelity.py` | `0` | **13/13 passed, 0 failed** (1 PyTorch `UserWarning` from `register_full_backward_hook`) | `~64s` |

---

## 5. Remaining Blockers / Next Actions (Prioritized)

1. **Commit corrected split metrics:** Review and commit `outputs/test_metrics.json` (`N=1,277`, MAE `4.18%`) and `outputs/val_metrics.json` (`N=1,288`, MAE `4.07%`).
2. **Re-run Objective 4 (`scripts/evaluate_xai_fidelity.py`)** on GPU against EchoNet-Dynamic `TEST` split to replace stale `outputs/xai_metrics.json` and `outputs/0X*_fidelity.png` (compare `layer4`/`layer3` × `relu`/`abs`).
3. **Run Objective 1 (`scripts/benchmark_degradation_robustness.py`)** on GPU against EchoNet-Dynamic `TEST` split to generate `outputs/degradation_metrics.json` and `outputs/degradation_robustness.png`.
4. **Sync `src/inference.py` defaults** if post-fix Objective 4 evaluation shows `cam_mode="abs"` or `layer3` outperforms `layer4+relu`.

