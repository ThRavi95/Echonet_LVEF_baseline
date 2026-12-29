# EchoNet-Dynamic Baseline — Master Project Context

**Snapshot Date:** December 29, 2026  
**Repository:** `https://github.com/ThRavi95/Echonet_LVEF_baseline.git`  
**Workspace Root:** `c:\Developer\Projects\Major Project\BASELINE`

---

## 1. Repository & Branch State

| Field | Value |
| :--- | :--- |
| Active Branch | `main` |
| `HEAD` Commit | `ca1165550b2e89823652c649bef3c29aa620a549` (`ca11655`) |
| `HEAD` Subject | `fix(xai): apply abs to gradients and activations before pooling/weighting in GradCAM3D` |
| `HEAD` Date | `2026-12-28 23:44:59 +0530` |
| Local Branches | `* main` |
| Remote Branches | `remotes/origin/main` |
| Remote Sync Status | `main...origin/main` — `0` ahead, `0` behind (`git rev-list --left-right --count HEAD...origin/main` → `0 0`) |

### Uncommitted & Untracked Files (`git status --short`)

| Status | Path | Notes |
| :--- | :--- | :--- |
| `M` | `outputs/test_metrics.json` | Modified locally from `VAL` metrics (`sample_count=1288`, MAE `4.0706`) to `TEST` metrics (`sample_count=1277`, MAE `4.1808`). **Not yet committed.** |
| `??` | `outputs/val_metrics.json` | Matches previously committed `outputs/test_metrics.json` (`sample_count=1288`, MAE `4.0706`). |
| `??` | `outputs/xai_metrics.json` | Stale pre-fix Objective 4 output (`evaluation_timestamp: 2026-12-28 14:55:19`, before commits `fe6e285` and `ca11655`). |
| `??` | `outputs/0X100CF05D141FF143_fidelity.png` | 271,173 bytes — pre-fix fidelity overlay PNG. |
| `??` | `outputs/0X1012703CDC1436FE_fidelity.png` | 312,541 bytes — pre-fix fidelity overlay PNG. |
| `??` | `outputs/0X102CFB07F752AAE6_fidelity.png` | 292,036 bytes — pre-fix fidelity overlay PNG. |
| `??` | `outputs/0X105B9EF57DE45DCB_fidelity.png` | 310,880 bytes — pre-fix fidelity overlay PNG. |
| `??` | `outputs/0X10A28877E97DF540_fidelity.png` | 275,863 bytes — pre-fix fidelity overlay PNG. |

*(Note: `outputs/best_r2plus1d_lvef.pt` and root `best_r2plus1d_lvef.pt` are ignored or untracked via `.gitignore`; both exist on disk at 375,890,828 bytes.)*

---

## 2. Complete Chronological Timeline

### Phase A — Before Dec 27, 2026 (15 Commits)

| Commit | Date | Summary |
| :--- | :--- | :--- |
| `ea980f1` | 2026-10-30 22:28 +0530 | Complete Phase 1 foundation and data pipeline with CPU smoke test. |
| `eadbd18` | 2026-10-30 22:29 +0530 | Add video loader, annotation parser, LV rasterizer, and PyTorch dataset. |
| `96a42e7` | 2026-10-30 22:56 +0530 | Add R(2+1)D-18 regression architecture and clinical evaluation metrics. |
| `8db34bf` | 2026-10-30 23:28 +0530 | Add training engine, AMP support, and Kaggle GPU pipeline with notebook. |
| `55a041c` | 2026-10-31 09:10 +0530 | Add robust Kaggle dataset auto-discovery and instant demo mode. |
| `4dadd3c` | 2026-10-31 16:05 +0530 | Add zero-dependency clinical demonstration dashboard and inference pipeline. |
| `38ee283` | 2026-11-09 22:44 +0530 | Refactor to enforce Nature 2020 scientific rigor (purge demos, `stride=2`, bounded IO, area-based ED/ES, multi-clip eval). |
| `9dc724e` | 2026-11-10 18:33 +0530 | Align phase masks with random crop, parallelize multiclip eval, add `last_checkpoint` resume, fix Kaggle notebook. |
| `6594327` | 2026-11-10 19:05 +0530 | Defensively resolve `.avi`/`.AVI` paths and drop missing videos from Kaggle dataset. |
| `d98c42c` | 2026-11-10 19:18 +0530 | Scan disk case-insensitively, drop missing/corrupted files, add corrupted video recovery fallback. |
| `12f6602` | 2026-11-10 22:49 +0530 | Implement 3D Grad-CAM, IoU fidelity evaluation, ultrasound degradation engine, and clinical NLP reporting. |
| `3c35aaf` | 2026-11-10 22:54 +0530 | Upgrade dashboard with 3D Grad-CAM animated player, clinical NLP reporting, and POCUS degradation controls. |
| `cbd9e42` | 2026-11-11 00:10 +0530 | Support root `best_r2plus1d_lvef.pt` path in dashboard resolution. |
| `9166a5b` | 2026-11-11 00:55 +0530 | Ultra-modern clinical workstation UI with report downloads and native video decoder. |
| `6fa25bf` | 2026-11-11 08:26 +0530 | Minimalist dual-mode workstation with LVEF and Heart Risk stratification. |

### Phase B — Last 2 Days: Dec 27–29, 2026 (4 Commits)

| Commit | Timestamp (IST) | Files Changed | Exact Behavior Changes |
| :--- | :--- | :--- | :--- |
| `c0427a6` | 2026-12-28 10:53:35 +0530 | `app.py`, `scripts/evaluate_xai_fidelity.py`, `src/inference.py`, `src/metrics/explainability.py`, `src/training/engine.py`, `tests/test_xai_fidelity.py` | Matplotlib 3.9+ `matplotlib.colormaps[name]` compatibility (fallback to `cm.get_cmap`). Added `email.parser.BytesParser` multipart upload parser, `_UPLOAD_LOCK` / `_ESTIMATOR_LOCK`, `GET /api/samples`, raw cineloop preview & stale XAI reset, and switched `HTTPServer` → `ThreadingHTTPServer`. Added `try/except TypeError` fallback for `torch.load(..., weights_only=False)`. Added standalone `__main__` test runner in `tests/test_xai_fidelity.py`. |
| `fe6e285` | 2026-12-28 21:18:49 +0530 | `src/data/rasterizer.py`, `src/metrics/explainability.py`, `src/metrics/iou.py`, `scripts/evaluate_xai_fidelity.py`, `scripts/test_pipeline_smoketest.py`, `tests/test_xai_fidelity.py` | **Objective 4 overhaul:** (1) Fixed EchoNet-Dynamic row-0 longitudinal major-axis slit bug in `rasterizer.py` via SVD-based axis detection and monotonic chord sorting. (2) Added `cam_mode` (`"relu"`, `"abs"`, `"neg_relu"`) and string `target_layer` resolution (`"layer4"`, `"layer3"`) to `GradCAM3D`. (3) Added `build_myocardial_ring_mask(dilation_px=6)` and `top_k_fraction` binarization to `iou.py`. (4) Extended `evaluate_xai_fidelity.py` with myocardial wall metrics, EF-stratified summaries (`normal`/`mild`/`reduced`), exact Pearson/Spearman p-values, and new CLI flags (`--output_name`, `--target_layer`, `--cam_mode`, `--top_k`). |
| `362404d` | 2026-12-28 23:15:06 +0530 | `src/data/degradation.py`, `scripts/benchmark_degradation_robustness.py`, `tests/test_degradation_physics.py` | **Objective 1 overhaul:** Enforced strict unnormalized `[0.0, 1.0]` pre-normalization physics (`validate_unit_range` rejects z-score negative inputs). Registered 8 standardized regimes in `DEGRADATION_REGIMES`. Added BLAKE2b deterministic per-video/regime seeding (`derive_video_seed`), explicit 4D/5D/3D layout inference (`THWC`, `CTHW`, `BCTHW`, `THW`) fixing temporal-axis handling for `(C, T, H, W)` tensors. Rewrote `benchmark_degradation_robustness.py` with `RawEchoNetMultiClipDataset`, `DataLoader`, CUDA AMP, paired Wilcoxon signed-rank tests, and 2-panel robustness plotting. Added `tests/test_degradation_physics.py` (7 unit tests). |
| `ca11655` | 2026-12-28 23:44:59 +0530 | `src/metrics/explainability.py`, `scripts/evaluate_xai_fidelity.py`, `tests/test_xai_fidelity.py` | Changed `GradCAM3D` `cam_mode="abs"` from post-sum `torch.abs(sum(mean(grad) * act))` to pre-pooling/pre-weighting `sum(mean(|grad|) * |act|)` so opposing-sign channels do not cancel. Passed `cam_mode=args.cam_mode` explicitly in `evaluate_xai_fidelity.py`. Added `_OpposingChannelsModel` anti-cancellation regression test. |

---

## 3. Architecture & File Map

### Global Preprocessing & Tensor Contract
All active modules align with Ouyang et al. (*Nature* 2020):
1. Decode video frames as `uint8` `[0, 255]`, spatial size `112 × 112`, RGB (`C = 3`), `num_frames = 32`, `frame_stride = 2` (64-frame window).
2. Scale to `float32` `[0.0, 1.0]` by dividing by `255.0`.
3. *(Objective 1 degradations MUST run here, in `[0.0, 1.0]`, and clamp back to `[0.0, 1.0]`.)*
4. Z-score normalize: `(x - 0.12) / 0.18`.
5. Model input tensor layout: `(B, 3, 32, 112, 112)` → output `(B,)` scalar LVEF %.

### `src/` Modules

| File | Public Classes / Functions | Key Contracts & I/O |
| :--- | :--- | :--- |
| `src/config.py` | `DatasetConfig`, `VideoConfig`, `TrainingConfig` | `VideoConfig`: `num_frames=32`, `frame_stride=2`, `image_size=112`, `channels=3`, `padding=12`, `mean=0.12`, `std=0.18`. `TrainingConfig`: `seed=42`, `batch_size=16`, `lr=1e-4`, `weight_decay=1e-2`, `max_epochs=30`, `smooth_l1_beta=1.0`, `early_stopping_patience=7`. |
| `src/models/r2plus1d.py` | `EchoNetR2Plus1D(pretrained, dropout_rate, freeze_backbone)` | Wraps `torchvision.models.video.r2plus1d_18`; replaces `fc` with `Dropout → Linear(512, 1)`. Exposes `.layer4` property and `.get_last_conv_layer()`. Input `(B, 3, 32, 112, 112)` → `(B,)`. |
| `src/data/io.py` | `load_video_clip`, `get_video_total_frames`, `load_multiclip_video`, `list_test_videos`, `get_random_sample_video` | Prefers companion `.npy` if present; falls back to OpenCV (`_cv2_load_clip`) then imageio (`_imageio_load_clip`). Returns `(T, H, W, 3)` (or `(K, T, H, W, 3)` for multi-clip) normalized with `(x - mean) / std`. Pass `mean=0.0, std=1.0` for raw `[0, 1]` loading. |
| `src/data/parser.py` | `EchoNetParser(file_list_csv, volume_tracings_csv)` | Methods: `get_split(split)`, `get_cardiac_phase_frames(filename)`, `get_tracing_coordinates(filename, frame)`. Matches filenames case-insensitively via `_clean_stem`. |
| `src/data/rasterizer.py` | `coordinates_to_polygon`, `rasterize_lv_mask` | Auto-detects and excludes EchoNet row-0 longitudinal axis segment (`exclude_axis_row=None`) to prevent interior vertical slit; orders transverse Simpson chords monotonically. Returns `(H, W)` `uint8` binary mask `{0, 1}`. |
| `src/data/dataset.py` | `EchoNetVideoDataset`, `EchoNetMultiClipDataset` | Training dataset applies 12 px zero-padding + random crop (aligned with phase masks); validation uses center crop. Multi-clip returns `(K, 3, T, H, W)` normalized tensors. |
| `src/data/degradation.py` | `DEGRADATION_REGIMES`, `DEFAULT_REGIMES`, `ECHO_MEAN`, `ECHO_STD`, `derive_video_seed`, `validate_unit_range`, `normalize_echonet`, `UltrasoundDegradation` | Strict `[0.0, 1.0]` / `uint8` domain (raises `ValueError` on z-scored/negative or non-finite inputs). Supports `BCTHW`, `CTHW`, `THWC`, `THW`. `degrade_and_normalize()` guarantees `[0,1]` degrade → clamp → `(x - 0.12)/0.18`. |
| `src/metrics/clinical.py` | `compute_regression_metrics`, `plot_scatter_correlation`, `plot_bland_altman` | Computes MAE, RMSE, Pearson `r`/`p`, R², Bland-Altman bias & 95% LoA, and binary `<50%` EF accuracy/sensitivity/specificity. |
| `src/metrics/explainability.py` | `GradCAM3D(model, target_layer, cam_mode)` | Supports `target_layer` as `nn.Module` or dotted string (e.g. `"layer4"`, `"layer3"`). `cam_mode` ∈ `("relu", "abs", "neg_relu")`. Single-sample `(1, 3, T, H, W)` or `(3, T, H, W)` → normalized `(T, H, W)` in `[0, 1]` via trilinear interpolation. Also provides `overlay_heatmap_on_video` and `compute_chamber_attention_fraction`. |
| `src/metrics/iou.py` | `build_myocardial_ring_mask`, `compute_heatmap_iou`, `compute_dice_coefficient`, `compute_pointing_game_hit`, `compute_attention_energy_fraction`, `compute_comprehensive_fidelity_metrics` | Supports fixed `threshold` (default `0.5`) or `top_k_fraction` in `(0, 1]`. `build_myocardial_ring_mask(dilation_px=6)` creates disk-dilated cavity+wall mask. |
| `src/clinical/report.py` | `ClinicalReportGenerator` | `classify_lvef(lvef, gender)`, `assess_explanation_fidelity(iou_ed, iou_es, pointing_hit, energy_fraction)`, `generate_report(...)`. Produces ASE/EACVI category, risk level, clinical alerts, narrative, and markdown report. |
| `src/training/engine.py` | `train_one_epoch`, `evaluate`, `evaluate_multiclip`, `BaselineTrainer` | AdamW + CosineAnnealingLR + SmoothL1 + AMP training loop with `last_checkpoint.pt` resume and early stopping on validation MAE. |
| `src/inference.py` | `LVEFEstimator(checkpoint_path, device, num_clips=4)` | `predict(video_path)` runs 4-clip average + `ClinicalReportGenerator`. `explain(video_path, start_frame=0)` runs single-clip `GradCAM3D(target_layer=self.model.layer4)` (implicit `cam_mode="relu"`) and returns `(raw_frames [0,1], heatmap_3d [0,1], clip_ef)`. |

### `app.py` (Web Workstation)
- Zero-dependency `ThreadingHTTPServer` on `127.0.0.1:<port>` (default `8501`). CLI: `python app.py [port] [checkpoint_path]`.
- Endpoints: `GET /`, `GET /api/samples`, `GET /api/random_sample`, `POST /api/upload` (multipart `video` field via `BytesParser`), `POST /api/predict` (`{filename}`), `POST /api/explain` (`{filename}`).
- Checkpoint lookup order: CLI arg → `outputs/best_r2plus1d_lvef.pt` → `best_r2plus1d_lvef.pt` → `checkpoints/best_r2plus1d_lvef.pt`.

### `scripts/`, `kaggle/`, and `tests/`

| File | Role / Key CLI Flags |
| :--- | :--- |
| `kaggle/train_kaggle.py` | GPU baseline training entrypoint. Flags: `--data_dir`, `--output_dir`, `--epochs` (25), `--batch_size`, `--lr`, `--weight_decay`, `--patience`, `--num_workers`, `--seed`, `--resume`, `--skip_training`, `--num_test_clips` (4). |
| `scripts/evaluate_xai_fidelity.py` | Objective 4 evaluation pipeline on `TEST` split. Flags: `--checkpoint` (`outputs/best_r2plus1d_lvef.pt`), `--data_dir`, `--output_dir` (`outputs`), `--output_name` (`xai_metrics.json`), `--target_layer` (`layer4`/`layer3`), `--cam_mode` (`relu`/`abs`/`neg_relu`), `--threshold` (`0.5`), `--top_k` (`None`), `--device` (`cuda`), `--max_samples` (`0`), `--save_visualizations`, `--vis_count` (`5`). |
| `scripts/benchmark_degradation_robustness.py` | Objective 1 inference-only robustness benchmark. Flags: `--checkpoint` (`best_r2plus1d_lvef.pt`), `--data_dir`, `--output_dir` (`outputs`), `--split` (`TEST`), `--regimes` (default: all 8), `--num_clips` (4), `--num_frames` (32), `--stride` (2), `--image_size` (112), `--batch_size` (8), `--num_workers` (4), `--seed` (42), `--max_samples` (`0`), `--device` (`cuda`), `--no_amp`. Writes `degradation_metrics.json` + `degradation_robustness.png`. |
| `scripts/test_model_and_metrics.py` | Model and clinical metrics smoke test. |
| `scripts/test_pipeline_smoketest.py` | End-to-end synthetic AVI data pipeline smoke test (updated in `fe6e285`). |
| `scripts/test_training_engine_smoketest.py` | Training engine smoke test with synthetic mock data. |
| `tests/test_degradation_physics.py` | 7 `unittest` tests covering Objective 1 regimes, shadow attenuation, z-score rejection, `THWC`/`CTHW` bounds, temporal-axis dropout, deterministic seeding, and 2-video CPU benchmark smoke test. |
| `tests/test_xai_fidelity.py` | 13 standalone tests covering IoU/Dice/Pointing/Energy, `GradCAM3D` shape/range/`cam_mode`/layer3+layer4/anti-cancellation, slit-free LV rasterization, myocardial wall + `top_k` + EF-strata summaries, `UltrasoundDegradation`, `ClinicalReportGenerator`, and `LVEFEstimator`. |

---

## 4. Objective 1–5 Completion Matrix

| Objective | Scope | Code Status | Verified Empirical Metrics | Remaining Gaps |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline** | R(2+1)D-18 LVEF Regression | Complete (`src/`, `kaggle/train_kaggle.py`) | **VAL (`N=1,288`):** MAE `4.07%`, RMSE `5.49%`, `r=0.896`, `R²=0.801`. **TEST (`N=1,277`, uncommitted):** MAE `4.18%`, RMSE `5.68%`, `r=0.889`, `R²=0.784`, Sens `<50%` `0.684`, Spec `0.974`. | Commit updated `outputs/test_metrics.json` and `outputs/val_metrics.json`. |
| **Obj 1** | Ultrasound Degradation Robustness | Complete & hardened (`362404d`); `tests/test_degradation_physics.py` 7/7 pass | None yet on EchoNet-Dynamic TEST split | Run `scripts/benchmark_degradation_robustness.py` on GPU/dataset to generate `outputs/degradation_metrics.json` and `outputs/degradation_robustness.png`. |
| **Obj 2** | Clinical NLP Report Generation | Complete (`src/clinical/report.py`) | Unit tested in `test_clinical_report_generator` | Integrated into `inference.py` and `app.py`; XAI fidelity thresholds (`0.40`/`0.25`) uncalibrated against post-fix Objective 4 scores. |
| **Obj 3** | Interactive Clinical Workstation UI | Complete (`app.py`, `c0427a6`) | Manual/runtime fixes applied (Matplotlib 3.9+, multipart parser, `ThreadingHTTPServer`) | Degradation controls & `cam_mode`/`target_layer` selectors not wired to current `app.py` endpoints; unbounded `_UPLOAD_STORE`. |
| **Obj 4** | Quantitative 3D Grad-CAM Fidelity | Complete & fixed (`fe6e285`, `ca11655`); `tests/test_xai_fidelity.py` 13/13 pass | **Stale pre-fix only (`outputs/xai_metrics.json`, `2026-12-28 14:55:19`, `N=1,276`):** Cavity IoU `0.0726`, Dice `0.1293`, Pointing Hit `0.78%`, Energy `8.67%` | Re-run `scripts/evaluate_xai_fidelity.py` on `TEST` split (`layer4`/`layer3` × `relu`/`abs`) to produce valid post-fix metrics and overlays. |
| **Obj 5** | End-to-End Integration & Validation | Partial | Unit tests pass locally (`7/7` physics, `13/13` XAI) | Final post-fix artifacts for Obj 1 and Obj 4 missing; `outputs/test_metrics.json` dirty. |

---

## 5. Exact Artifact & Metric Ledger (`outputs/`, Root Checkpoints & `data/`)

| Path | Size (Bytes) | Split / `sample_count` | Key Metadata & Headline Metrics |
| :--- | ---: | :--- | :--- |
| `best_r2plus1d_lvef.pt` | 375,890,828 | Checkpoint (Epoch 15) | Keys: `epoch`, `model_state_dict`, `optimizer_state_dict`, `best_val_mae`, `val_metrics`. `best_val_mae = 4.07057569708143`. |
| `outputs/best_r2plus1d_lvef.pt` | 375,890,828 | Checkpoint (Epoch 15) | Identical metadata (`epoch=15`, `best_val_mae = 4.07057569708143`). |
| `outputs/val_metrics.json` | 467 | `VAL` / `1,288` | MAE `4.0706`, RMSE `5.4864`, Pearson `r = 0.8960` (`p = 0.0`), `R² = 0.8012`, Bias `+0.4359` (LoA `-10.29` to `+11.16`), Low-EF `<50%` Acc `0.9169`, Sens `0.7059`, Spec `0.9780`. |
| `outputs/test_metrics.json` *(modified, uncommitted)* | 458 | `TEST` / `1,277` | MAE `4.1808`, RMSE `5.6848`, Pearson `r = 0.8892` (`p = 0.0`), `R² = 0.7838`, Bias `+0.7946` (LoA `-10.24` to `+11.83`), Low-EF `<50%` Acc `0.9092`, Sens `0.6842`, Spec `0.9738`. *(Previously committed version at `HEAD` was a duplicate of `val_metrics.json` with `sample_count=1288`.)* |
| `outputs/xai_metrics.json` *(stale)* | 667,031 | `TEST` / `1,276` eval (`1,277` total, `1` skipped) | Timestamp `2026-12-28 14:55:19` (**pre-`fe6e285` & pre-`ca11655`**), `threshold=0.5`, LVEF MAE `4.2927`, RMSE `5.8804`. ED IoU `0.0974` / Dice `0.1698` / Hit `0.94%` / Energy `11.18%`. ES IoU `0.0478` / Dice `0.0888` / Hit `0.63%` / Energy `6.15%`. Overall IoU `0.0726` / Dice `0.1293` / Hit `0.78%` / Energy `8.67%`. Pearson `r` (IoU vs error) `-0.1440`, Spearman `ρ` `-0.1335`. Missing `myocardial_wall_metrics`, EF strata, `target_layer`, `cam_mode`, and p-values. |
| `outputs/0X100CF05D141FF143_fidelity.png` | 271,173 | `TEST` sample | Pre-fix visualization PNG. |
| `outputs/0X1012703CDC1436FE_fidelity.png` | 312,541 | `TEST` sample | Pre-fix visualization PNG. |
| `outputs/0X102CFB07F752AAE6_fidelity.png` | 292,036 | `TEST` sample | Pre-fix visualization PNG. |
| `outputs/0X105B9EF57DE45DCB_fidelity.png` | 310,880 | `TEST` sample | Pre-fix visualization PNG. |
| `outputs/0X10A28877E97DF540_fidelity.png` | 275,863 | `TEST` sample | Pre-fix visualization PNG. |
| `data/test_videos/0X10094BA0A028EAC3.mp4` | 132,099 | Sample video | Single local demo echocardiogram. |
| `data/test_videos/0X10094BA0A028EAC3.npy` | 7,789,952 | Sample video | Pre-decoded companion `.npy` for `0X10094BA0A028EAC3`. |
| **Missing:** `outputs/degradation_metrics.json` | — | — | Not yet generated. |
| **Missing:** `outputs/degradation_robustness.png` | — | — | Not yet generated. |

