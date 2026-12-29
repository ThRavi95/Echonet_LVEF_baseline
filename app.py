"""
EchoNet-Dynamic Clinical AI Workstation
========================================
Minimalist, Modern Diagnostic Interface for:
  • Automated Continuous LVEF Estimation (R(2+1)D-18)
  • Heart Failure Risk Stratification & Clinical Alerts
  • Dual Input Modes: Upload Cineloop & Select Random Sample
  • On-Demand 3D Grad-CAM Explainability Visualization
  • One-Click Diagnostic Report Export (JSON / TXT / GIF)

Usage:
    python app.py [port] [checkpoint_path]     # default: 8501
"""
import base64
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import uuid
from collections import OrderedDict
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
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
    Overlay 3D Grad-CAM saliency onto grayscale echocardiogram frames using
    a single perceptually uniform colormap (``inferno``) and thresholded alpha
    blending so pixels below ``threshold`` stay pure B-mode grayscale
    (alpha = 0.0) while opacity ramps smoothly from 0.0 to ``alpha`` over
    high-influence regions (``threshold`` to 1.0).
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

        # Thresholded alpha mask: untouched B-mode below threshold, smooth ramp above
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


# ---------------------------------------------------------------------------
# HTTP Server Handler
# ---------------------------------------------------------------------------
_MAX_UPLOAD_ITEMS = 20
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
_UPLOAD_STORE: OrderedDict = OrderedDict()
_UPLOAD_LOCK = threading.Lock()
_ESTIMATOR_LOCK = threading.Lock()
estimator: LVEFEstimator = None


class MinimalClinicalHandler(BaseHTTPRequestHandler):

    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        content_length_hdr = self.headers.get("Content-Length")
        if content_length_hdr is None:
            return {}
        length = int(content_length_hdr)
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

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
        candidates = {
            "test_metrics": ["test_metrics.json"],
            "xai_metrics": ["xai_metrics_layer3_abs_v2.json", "xai_metrics.json"],
            "degradation_metrics": ["degradation_metrics.json"],
        }
        payload = {}
        for key, filenames in candidates.items():
            for fname in filenames:
                fpath = os.path.join(outputs_dir, fname)
                if os.path.exists(fpath):
                    try:
                        with open(fpath, "r", encoding="utf-8") as f:
                            payload[key] = json.load(f)
                        break
                    except Exception:
                        continue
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
            clip = load_video_clip(sample_path, start_frame=0, num_frames=16, stride=2, target_size=112)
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

        upload_id = str(uuid.uuid4())
        with _UPLOAD_LOCK:
            _UPLOAD_STORE[upload_id] = {"filename": fname, "data": raw_bytes}
            _UPLOAD_STORE.move_to_end(upload_id)
            while len(_UPLOAD_STORE) > _MAX_UPLOAD_ITEMS:
                _UPLOAD_STORE.popitem(last=False)

        # Only return status - no upfront video sample shown for upload mode
        self._send_json({"status": "ok", "upload_id": upload_id, "filename": fname})

    def _resolve_video_path(self, fname: str, upload_id: str = "") -> tuple:
        # Check UUID-keyed upload store first
        if upload_id:
            with _UPLOAD_LOCK:
                entry = _UPLOAD_STORE.get(upload_id)
                if entry is not None:
                    _UPLOAD_STORE.move_to_end(upload_id)
                    safe_name = os.path.basename(entry["filename"]) or "upload.avi"
                    tmp_dir = tempfile.mkdtemp(prefix="cardioai_")
                    tmp_path = os.path.join(tmp_dir, safe_name)
                    with open(tmp_path, "wb") as f:
                        f.write(entry["data"])
                    return tmp_path, tmp_dir

        safe_name = os.path.basename(fname)
        if not safe_name:
            raise FileNotFoundError("Video filename or upload_id is required.")

        # Check in test_videos directory
        test_dir = os.path.join(REPO_ROOT, "data", "test_videos")
        candidate = os.path.join(test_dir, safe_name)
        if os.path.exists(candidate):
            return candidate, None

        stem = os.path.splitext(safe_name)[0]
        candidate_npy = os.path.join(test_dir, f"{stem}.npy")
        if os.path.exists(candidate_npy):
            return candidate_npy, None

        # Fallback: match most recent entry by filename inside bounded upload store
        with _UPLOAD_LOCK:
            for uid in reversed(list(_UPLOAD_STORE.keys())):
                entry = _UPLOAD_STORE[uid]
                if os.path.basename(entry["filename"]) == safe_name:
                    _UPLOAD_STORE.move_to_end(uid)
                    tmp_dir = tempfile.mkdtemp(prefix="cardioai_")
                    tmp_path = os.path.join(tmp_dir, safe_name)
                    with open(tmp_path, "wb") as f:
                        f.write(entry["data"])
                    return tmp_path, tmp_dir

        raise FileNotFoundError(f"Video file '{safe_name}' not found.")

    def _handle_predict(self) -> None:
        try:
            body = self._read_json_body()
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
                raw_frames, heatmap_3d, clip_ef, spatial_focus = estimator.explain(
                    target_path,
                    start_frame=0,
                    degradation_regime=degradation_regime,
                    return_spatial_focus=True,
                )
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
                predicted_ef=clip_ef,
                degradation_applied=(
                    degradation_regime if degradation_regime != "clean" else None
                ),
            )

            classification = report_dict["classification"]
            response_data = {
                "predicted_lvef": round(clip_ef, 1),
                "heart_risk_level": classification.get("heart_risk_level", "Undetermined"),
                "clinical_category": classification["phenotype"],
                "badge_color": classification["badge_color"],
                "ase_classification": classification["category"],
                "summary": report_dict["narrative"],
                "report": report_dict,
                "degradation_regime": degradation_regime,
                "spatial_focus": spatial_focus,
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
