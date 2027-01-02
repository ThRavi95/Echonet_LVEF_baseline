"""
EchoNet-Dynamic Clinical AI Workstation
========================================
Minimalist, Modern Research-Screening Interface for:
  • Automated Matched 4-Clip LVEF Estimation
  • Dynamic VAL-Fitted Calibration & Screening Flags (when present)
  • Input Sector / Contrast / Motion Quality Gate
  • On-Demand Single-Clip `dir_layercam` (`layer3`) Explainability
  • One-Click Report Export (JSON / TXT / GIF)

Usage:
    python app.py [port] [checkpoint_path]     # default: 8501
"""
import atexit
import base64
import io
import json
import mimetypes
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Tuple
from urllib.parse import unquote, urlparse

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.clinical.report import ClinicalReportGenerator
from src.data.degradation import DEGRADATION_REGIMES, UltrasoundDegradation
from src.data.io import get_random_sample_video, list_test_videos, load_video_clip
from src.inference import LVEFEstimator


# ---------------------------------------------------------------------------
# Checkpoint Resolution
# ---------------------------------------------------------------------------
def _find_checkpoint(cli_arg: str = "") -> str:
    if cli_arg and os.path.exists(cli_arg):
        return cli_arg
    candidates = [
        os.path.join(REPO_ROOT, "outputs", "best_r2plus1d_lvef.pt"),
        os.path.join(REPO_ROOT, "best_r2plus1d_lvef.pt"),
        os.path.join(REPO_ROOT, "checkpoints", "best_r2plus1d_lvef.pt"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "No trained checkpoint found. Expected best_r2plus1d_lvef.pt in root or outputs/"
    )


# ---------------------------------------------------------------------------
# Upload Validation & Disk-Backed Temp Cache
# ---------------------------------------------------------------------------
_ALLOWED_UPLOAD_EXTS = (".mp4", ".avi", ".npy")
_MAX_UPLOAD_FILES = 10
_UPLOAD_TTL_SECONDS = 30 * 60  # 30 minutes
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
_MAX_JSON_BYTES = 1 * 1024 * 1024  # 1 MB

_UPLOAD_CACHE_DIR = tempfile.mkdtemp(prefix="cardioai_uploads_")
_UPLOAD_INDEX: OrderedDict = OrderedDict()
_UPLOAD_LOCK = threading.Lock()
_ESTIMATOR_LOCK = threading.Lock()
estimator: Optional[LVEFEstimator] = None


def _cleanup_upload_cache_dir() -> None:
    shutil.rmtree(_UPLOAD_CACHE_DIR, ignore_errors=True)


atexit.register(_cleanup_upload_cache_dir)


def _safe_unlink(path: str) -> None:
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def _validate_upload_bytes(filename: str, raw_bytes: bytes) -> Tuple[bool, str]:
    """Validate upload extension (.mp4, .avi, .npy) and header magic bytes."""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in _ALLOWED_UPLOAD_EXTS:
        return (
            False,
            f"Unsupported file extension '{ext or '(none)'}'. Allowed: .mp4, .avi, .npy",
        )
    if not raw_bytes:
        return False, "Uploaded file is empty."

    if ext == ".mp4":
        if len(raw_bytes) < 12 or raw_bytes[4:8] != b"ftyp":
            return False, "Invalid .mp4 file header (missing 'ftyp' box signature)."
    elif ext == ".avi":
        if len(raw_bytes) < 12 or raw_bytes[0:4] != b"RIFF" or raw_bytes[8:12] != b"AVI ":
            return False, "Invalid .avi file header (missing 'RIFF' / 'AVI ' signature)."
    elif ext == ".npy":
        if len(raw_bytes) < 10 or raw_bytes[0:6] != b"\x93NUMPY":
            return False, "Invalid .npy file header (missing NumPy magic signature)."

    return True, ""


def _prune_upload_cache_locked(now: Optional[float] = None) -> None:
    """Evict expired (>30 min TTL) and excess (>10 files) upload entries. Caller holds _UPLOAD_LOCK."""
    ts = time.time() if now is None else now
    expired_ids = [
        uid
        for uid, entry in _UPLOAD_INDEX.items()
        if (ts - entry["created_at"]) > _UPLOAD_TTL_SECONDS
    ]
    for uid in expired_ids:
        entry = _UPLOAD_INDEX.pop(uid)
        _safe_unlink(entry["path"])

    while len(_UPLOAD_INDEX) > _MAX_UPLOAD_FILES:
        _, oldest = _UPLOAD_INDEX.popitem(last=False)
        _safe_unlink(oldest["path"])


def _store_upload_on_disk(filename: str, raw_bytes: bytes) -> str:
    """Persist validated upload bytes to bounded disk-backed temp cache under UUID key."""
    safe_name = os.path.basename(filename) or "upload.avi"
    ext = os.path.splitext(safe_name)[1].lower()
    upload_id = str(uuid.uuid4())
    disk_path = os.path.join(_UPLOAD_CACHE_DIR, f"{upload_id}{ext}")
    with open(disk_path, "wb") as f:
        f.write(raw_bytes)

    now = time.time()
    with _UPLOAD_LOCK:
        _prune_upload_cache_locked(now)
        _UPLOAD_INDEX[upload_id] = {
            "filename": safe_name,
            "path": disk_path,
            "created_at": now,
            "size": len(raw_bytes),
        }
        _UPLOAD_INDEX.move_to_end(upload_id)
        _prune_upload_cache_locked(now)

    return upload_id


# ---------------------------------------------------------------------------
# GIF Rendering Helpers
# ---------------------------------------------------------------------------
def _render_raw_gif(raw_frames: np.ndarray, duration_ms: int = 55) -> str:
    pil_frames = [
        Image.fromarray(np.clip(f * 255.0, 0, 255).astype(np.uint8)).resize(
            (240, 240), Image.Resampling.BILINEAR
        )
        for f in raw_frames
    ]
    buf = io.BytesIO()
    pil_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _render_gradcam_gif(
    raw_frames: np.ndarray,
    heatmap_3d: np.ndarray,
    alpha: float = 0.70,
    duration_ms: int = 55,
    colormap: str = "inferno",
    threshold: float = 0.35,
) -> str:
    """
    Overlay 3D saliency onto grayscale echocardiogram frames using the
    perceptually uniform ``inferno`` colormap with thresholded alpha blending
    so pixels below ``threshold`` remain pure B-mode grayscale.
    """
    T, H, W, _ = raw_frames.shape
    if hasattr(matplotlib, "colormaps"):
        cmap = matplotlib.colormaps[colormap]
    else:
        import matplotlib.cm as cm
        cmap = cm.get_cmap(colormap)
    pil_frames = []

    denom = max(1.0 - threshold, 1e-6)
    for t in range(T):
        gray_frame = raw_frames[t]
        hm_slice = np.clip(heatmap_3d[t], 0.0, 1.0)
        colored_hm = cmap(hm_slice)[:, :, :3]

        norm_sal = np.clip((hm_slice - threshold) / denom, 0.0, 1.0)
        alpha_map = (norm_sal * alpha)[..., np.newaxis]

        blend = (1.0 - alpha_map) * gray_frame + alpha_map * colored_hm
        blend_uint8 = np.clip(blend * 255.0, 0, 255).astype(np.uint8)
        img = Image.fromarray(blend_uint8).resize((240, 240), Image.Resampling.BILINEAR)
        pil_frames.append(img)

    buf = io.BytesIO()
    pil_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# Static Frontend Configuration
# ---------------------------------------------------------------------------
STATIC_DIR = os.path.join(REPO_ROOT, "static")
_STATIC_MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


class _PayloadTooLargeError(Exception):
    pass


# ---------------------------------------------------------------------------
# HTTP Server Handler
# ---------------------------------------------------------------------------
class MinimalClinicalHandler(BaseHTTPRequestHandler):

    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if status == 413:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        content_length_hdr = self.headers.get("Content-Length")
        if content_length_hdr is None:
            return {}
        try:
            length = int(content_length_hdr)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0:
            raise ValueError("Negative Content-Length header")
        if length == 0:
            return {}
        if length > _MAX_JSON_BYTES:
            raise _PayloadTooLargeError(
                f"JSON body exceeds maximum size of {_MAX_JSON_BYTES // (1024 * 1024)} MB."
            )
        raw = self.rfile.read(length)
        if len(raw) > _MAX_JSON_BYTES:
            raise _PayloadTooLargeError(
                f"JSON body exceeds maximum size of {_MAX_JSON_BYTES // (1024 * 1024)} MB."
            )
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._serve_static_file("index.html")
        elif parsed.path.startswith("/static/"):
            rel_path = parsed.path[len("/static/"):]
            self._serve_static_file(rel_path)
        elif parsed.path == "/api/samples":
            self._handle_list_samples()
        elif parsed.path == "/api/random_sample":
            self._handle_random_sample()
        elif parsed.path == "/api/benchmarks":
            self._handle_benchmarks()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/upload":
            self._handle_upload()
        elif parsed.path == "/api/predict":
            self._handle_predict()
        elif parsed.path == "/api/explain":
            self._handle_explain()
        else:
            self.send_response(404)
            self.end_headers()

    def _serve_static_file(self, raw_rel_path: str) -> None:
        rel_path = unquote(raw_rel_path)
        if not rel_path or "\x00" in rel_path or os.path.isabs(rel_path):
            self._send_json({"error": "Invalid static path"}, 403)
            return
        normalized_rel = rel_path.replace("\\", "/").lstrip("/")
        if not normalized_rel or ".." in normalized_rel.split("/"):
            self._send_json({"error": "Forbidden path"}, 403)
            return

        real_static = os.path.realpath(STATIC_DIR)
        real_target = os.path.realpath(os.path.join(real_static, normalized_rel))
        try:
            common = os.path.commonpath([real_static, real_target])
        except ValueError:
            self._send_json({"error": "Forbidden path"}, 403)
            return
        if common != real_static:
            self._send_json({"error": "Forbidden path"}, 403)
            return
        if not os.path.isfile(real_target):
            self._send_json({"error": "Static asset not found"}, 404)
            return

        ext = os.path.splitext(real_target)[1].lower()
        content_type = (
            _STATIC_MIME_OVERRIDES.get(ext)
            or mimetypes.guess_type(real_target)[0]
            or "application/octet-stream"
        )
        with open(real_target, "rb") as f:
            payload = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def _handle_benchmarks(self) -> None:
        outputs_dir = os.path.join(REPO_ROOT, "outputs")

        def _load_json(filename: str) -> Optional[dict]:
            fpath = os.path.join(outputs_dir, filename)
            if not os.path.isfile(fpath):
                return None
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return None

        payload: dict = {}
        for key, fname in (
            ("test_metrics", "test_metrics.json"),
            ("val_metrics", "val_metrics.json"),
            ("degradation_metrics", "degradation_metrics.json"),
            ("calibration_4clip", "calibration_4clip.json"),
            ("joint_degradation_xai", "joint_degradation_xai.json"),
        ):
            data = _load_json(fname)
            if data is not None:
                payload[key] = data

        camus = _load_json("camus_external_validation.json")
        if camus is not None:
            # Strip bulky per_patient list for fast UI delivery while preserving all summary stats
            payload["camus_external_validation"] = {
                k: v for k, v in camus.items() if k != "per_patient"
            }

        # Strict faithful XAI policy: ONLY serve xai_metrics_dir_layercam.json
        dir_xai = _load_json("xai_metrics_dir_layercam.json")
        if dir_xai is not None:
            payload["xai_metrics"] = dir_xai
            payload["xai_status"] = "available"
        else:
            payload["xai_metrics"] = None
            payload["xai_status"] = "pending_dir_layercam"

        self._send_json(payload)

    def _handle_list_samples(self) -> None:
        test_dir = os.path.join(REPO_ROOT, "data", "test_videos")
        samples = list_test_videos(test_dir)
        self._send_json({"samples": samples, "count": len(samples)})

    def _handle_random_sample(self) -> None:
        sample_path = get_random_sample_video()
        if not sample_path or not os.path.exists(sample_path):
            self._send_json({"error": "No test videos found in data/test_videos/"}, 404)
            return

        fname = os.path.basename(sample_path)
        try:
            clip = load_video_clip(
                sample_path, start_frame=0, num_frames=16, stride=2, target_size=112
            )
            clip_unnorm = np.clip(clip * 0.18 + 0.12, 0.0, 1.0)
            gif_b64 = _render_raw_gif(clip_unnorm, duration_ms=55)
            self._send_json({"filename": fname, "gif": gif_b64})
        except Exception as exc:
            self._send_json({"filename": fname, "gif": "", "warning": str(exc)})

    def _handle_upload(self) -> None:
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type.lower():
            self._send_json({"error": "Expected multipart/form-data"}, 400)
            return

        content_length_hdr = self.headers.get("Content-Length")
        if content_length_hdr is None:
            self._send_json({"error": "Missing Content-Length header"}, 400)
            return
        try:
            content_length = int(content_length_hdr)
        except ValueError:
            self._send_json({"error": "Invalid Content-Length header"}, 400)
            return
        if content_length <= 0:
            self._send_json({"error": "Empty upload body"}, 400)
            return
        if content_length > _MAX_UPLOAD_BYTES:
            self._send_json({"error": "Upload exceeds maximum size of 50 MB"}, 413)
            return

        body = self.rfile.read(content_length)
        header_bytes = (
            f"Content-Type: {content_type}\r\n"
            "MIME-Version: 1.0\r\n\r\n"
        ).encode("latin-1")
        msg = BytesParser(policy=policy.default).parsebytes(header_bytes + body)
        if not msg.is_multipart():
            self._send_json({"error": "Invalid multipart/form-data payload"}, 400)
            return

        fname = ""
        raw_bytes = None
        for part in msg.iter_parts():
            if part.get_content_disposition() != "form-data":
                continue
            field_name = part.get_param("name", header="content-disposition")
            if field_name == "video":
                part_filename = part.get_filename() or ""
                fname = os.path.basename(part_filename)
                raw_bytes = part.get_payload(decode=True)
                break

        if not fname or raw_bytes is None:
            self._send_json({"error": "No file uploaded"}, 400)
            return
        if len(raw_bytes) > _MAX_UPLOAD_BYTES:
            self._send_json({"error": "Upload exceeds maximum size of 50 MB"}, 413)
            return

        valid, err_msg = _validate_upload_bytes(fname, raw_bytes)
        if not valid:
            self._send_json({"error": err_msg}, 400)
            return

        upload_id = _store_upload_on_disk(fname, raw_bytes)
        self._send_json({"status": "ok", "upload_id": upload_id, "filename": fname})

    def _resolve_video_path(self, fname: str, upload_id: str = "") -> Tuple[str, Optional[str]]:
        if upload_id:
            with _UPLOAD_LOCK:
                _prune_upload_cache_locked()
                entry = _UPLOAD_INDEX.get(upload_id)
                if entry is not None and os.path.isfile(entry["path"]):
                    _UPLOAD_INDEX.move_to_end(upload_id)
                    safe_name = os.path.basename(entry["filename"]) or "upload.avi"
                    tmp_dir = tempfile.mkdtemp(prefix="cardioai_req_")
                    tmp_path = os.path.join(tmp_dir, safe_name)
                    shutil.copy2(entry["path"], tmp_path)
                    return tmp_path, tmp_dir

        safe_name = os.path.basename(fname)
        if not safe_name:
            raise FileNotFoundError("Video filename or upload_id is required.")

        test_dir = os.path.join(REPO_ROOT, "data", "test_videos")
        candidate = os.path.join(test_dir, safe_name)
        if os.path.exists(candidate):
            return candidate, None

        stem = os.path.splitext(safe_name)[0]
        candidate_npy = os.path.join(test_dir, f"{stem}.npy")
        if os.path.exists(candidate_npy):
            return candidate_npy, None

        with _UPLOAD_LOCK:
            _prune_upload_cache_locked()
            for uid in reversed(list(_UPLOAD_INDEX.keys())):
                entry = _UPLOAD_INDEX[uid]
                if os.path.basename(entry["filename"]) == safe_name and os.path.isfile(entry["path"]):
                    _UPLOAD_INDEX.move_to_end(uid)
                    tmp_dir = tempfile.mkdtemp(prefix="cardioai_req_")
                    tmp_path = os.path.join(tmp_dir, safe_name)
                    shutil.copy2(entry["path"], tmp_path)
                    return tmp_path, tmp_dir

        raise FileNotFoundError(f"Video file '{safe_name}' not found.")

    def _handle_predict(self) -> None:
        try:
            body = self._read_json_body()
        except _PayloadTooLargeError as exc:
            self._send_json({"error": str(exc)}, 413)
            return
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, 400)
            return

        fname = body.get("filename", "")
        upload_id = body.get("upload_id", "")
        degradation_regime = body.get("degradation_regime", "clean") or "clean"

        if not fname and not upload_id:
            self._send_json({"error": "Missing filename or upload_id"}, 400)
            return
        if degradation_regime not in DEGRADATION_REGIMES:
            self._send_json(
                {
                    "error": f"Unknown degradation_regime '{degradation_regime}'. "
                             f"Available: {list(DEGRADATION_REGIMES.keys())}"
                },
                400,
            )
            return

        tmp_dir = None
        try:
            target_path, tmp_dir = self._resolve_video_path(fname, upload_id=upload_id)
            with _ESTIMATOR_LOCK:
                result = estimator.predict(
                    target_path,
                    degradation_regime=degradation_regime,
                )

            cfg = getattr(estimator, "cfg", None)
            num_frames = cfg.num_frames if cfg is not None else 32
            stride = cfg.frame_stride if cfg is not None else 2
            target_size = cfg.image_size if cfg is not None else 112
            mean = cfg.mean if cfg is not None else 0.12
            std = cfg.std if cfg is not None else 0.18

            clip = load_video_clip(
                target_path,
                start_frame=0,
                num_frames=num_frames,
                stride=stride,
                target_size=target_size,
                mean=mean,
                std=std,
            )
            clip_unnorm = np.clip(clip * std + mean, 0.0, 1.0)
            if degradation_regime != "clean":
                degrader = UltrasoundDegradation.for_video(
                    base_seed=42,
                    video_id=os.path.basename(target_path),
                    regime=degradation_regime,
                )
                clip_unnorm = degrader.apply_regime(clip_unnorm, regime=degradation_regime)
            result["raw_gif"] = _render_raw_gif(clip_unnorm, duration_ms=55)
            self._send_json(result)
        except FileNotFoundError as exc:
            self._send_json({"error": str(exc)}, 404)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)
        finally:
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    def _handle_explain(self) -> None:
        try:
            body = self._read_json_body()
        except _PayloadTooLargeError as exc:
            self._send_json({"error": str(exc)}, 413)
            return
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, 400)
            return

        fname = body.get("filename", "")
        upload_id = body.get("upload_id", "")
        degradation_regime = body.get("degradation_regime", "clean") or "clean"
        clip_index = body.get("clip_index")
        start_frame = body.get("start_frame")

        if not fname and not upload_id:
            self._send_json({"error": "Missing filename or upload_id"}, 400)
            return
        if degradation_regime not in DEGRADATION_REGIMES:
            self._send_json(
                {
                    "error": f"Unknown degradation_regime '{degradation_regime}'. "
                             f"Available: {list(DEGRADATION_REGIMES.keys())}"
                },
                400,
            )
            return

        tmp_dir = None
        try:
            target_path, tmp_dir = self._resolve_video_path(fname, upload_id=upload_id)
            with _ESTIMATOR_LOCK:
                details = estimator.explain_detailed(
                    target_path,
                    start_frame=int(start_frame) if start_frame is not None else None,
                    clip_index=int(clip_index) if clip_index is not None else None,
                    target_layer="layer3",
                    cam_mode="dir_layercam",
                    degradation_regime=degradation_regime,
                )

            raw_frames = details["raw_frames"]
            heatmap_3d = details["heatmap_3d"]
            raw_gif = _render_raw_gif(raw_frames, duration_ms=55)
            xai_gif = _render_gradcam_gif(
                raw_frames,
                heatmap_3d,
                alpha=0.70,
                duration_ms=55,
                colormap="inferno",
                threshold=0.35,
            )

            report_gen = ClinicalReportGenerator()
            report_dict = report_gen.generate_report(
                patient_id=os.path.basename(target_path),
                predicted_ef=float(details["overall_lvef"]),
                degradation_applied=(
                    degradation_regime if degradation_regime != "clean" else None
                ),
                quality_warning=bool(details["quality_warning"]),
                quality_reason=details["quality_reason"],
                calibrated_lvef=details["calibrated_lvef"],
            )

            classification = report_dict["classification"]
            response_data = {
                "overall_lvef": details["overall_lvef"],
                "explained_clip_lvef": details["explained_clip_lvef"],
                "predicted_lvef": details["overall_lvef"],  # Keep alias aligned to 4-clip overall
                "clip_index": details["clip_index"],
                "start_frame": details["start_frame"],
                "num_clips": details["num_clips"],
                "target_layer": details["target_layer"],
                "cam_mode": details["cam_mode"],
                "calibration_available": details["calibration_available"],
                "calibrated_lvef": details["calibrated_lvef"],
                "calibration_source": details["calibration_source"],
                "screening_flags": details["screening_flags"],
                "quality_warning": details["quality_warning"],
                "quality_reason": details["quality_reason"],
                "quality_metrics": details["quality_metrics"],
                "heart_risk_level": classification.get("heart_risk_level", "Undetermined"),
                "clinical_category": classification["phenotype"],
                "badge_color": classification["badge_color"],
                "ase_classification": classification["category"],
                "summary": report_dict["narrative"],
                "report": report_dict,
                "degradation_regime": degradation_regime,
                "spatial_focus": details["spatial_focus"],
                "raw_gif": raw_gif,
                "xai_gif": xai_gif,
            }
            self._send_json(response_data)
        except FileNotFoundError as exc:
            self._send_json({"error": str(exc)}, 404)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)
        finally:
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    def log_message(self, fmt, *args):
        pass


# ---------------------------------------------------------------------------
# Server Launch
# ---------------------------------------------------------------------------
def run_server(port: int = 8501, checkpoint_arg: str = "") -> None:
    global estimator
    checkpoint_path = _find_checkpoint(checkpoint_arg)
    print(f"[*] Initializing LVEFEstimator from: {checkpoint_path}")
    estimator = LVEFEstimator(checkpoint_path=checkpoint_path)

    server = ThreadingHTTPServer(("127.0.0.1", port), MinimalClinicalHandler)
    print("=" * 65)
    print("  CARDIOAI · MINIMALIST CLINICAL LVEF WORKSTATION")
    print(f"  -> Local Web UI:    http://127.0.0.1:{port}")
    print(f"  -> Checkpoint Path: {checkpoint_path}")
    print("=" * 65)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[app] Server shutdown requested.")
        server.server_close()


if __name__ == "__main__":
    port_arg = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8501
    ckpt_arg = sys.argv[2] if len(sys.argv) > 2 else ""
    run_server(port=port_arg, checkpoint_arg=ckpt_arg)
