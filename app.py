"""Automated Attendance via Face Recognition — Streamlit Application (Phase 3).

Provides a CPU-friendly, Privacy-by-Design web interface with 4 tabs:
  1. Live & Class Photo Attendance (Active Blink/Head-Turn, Passive Texture/FFT, Cascaded)
  2. Student Enrollment (Consent-Gated, Encrypted 512-D Templates Only)
  3. Teacher Admin Panel (Filters, Low-Confidence Review Queue, Manual Edit, CSV Export)
  4. Privacy & Data Governance (Right to Erasure, Retention Purge, Audit Logs)
"""

from __future__ import annotations

import gc
import os
import tempfile
import threading
import time
from collections import deque
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.config import (
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    DEFAULT_PASSIVE_LIVENESS_THRESHOLD,
    EXPORTS_DIR,
    LIVENESS_STRATEGY_ACTIVE,
    LIVENESS_STRATEGY_BOTH,
    LIVENESS_STRATEGY_PASSIVE,
    STATUS_FLAGGED,
    STATUS_PRESENT,
    STATUS_UNKNOWN,
    ensure_project_directories,
)
from src.database import AttendanceDatabase
from src.liveness import LivenessManager, PassiveLivenessDetector
from src.recognition import FaceRecognitionEngine

LIVENESS_MODE_LABELS: dict[str, str] = {
    "Strategy A: Blink/Head-Turn": LIVENESS_STRATEGY_ACTIVE,
    "Strategy B: Texture/FFT": LIVENESS_STRATEGY_PASSIVE,
    "Both (Cascaded)": LIVENESS_STRATEGY_BOTH,
    "Disabled (Demo Comparison)": "disabled",
}


# ---------------------------------------------------------------------------
# Cached Backend Resources
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading Face Recognition Engine (MTCNN + InceptionResnetV1)...")
def get_recognition_engine() -> FaceRecognitionEngine:
    """Load and cache the CPU face detection & recognition engine."""
    return FaceRecognitionEngine(lazy_load=False)


@st.cache_resource(show_spinner="Loading Liveness Detectors (MediaPipe + Texture/FFT)...")
def get_liveness_manager() -> LivenessManager:
    """Load and cache the unified LivenessManager."""
    return LivenessManager(
        strategy=LIVENESS_STRATEGY_BOTH,
        passive_detector=PassiveLivenessDetector(
            liveness_threshold=DEFAULT_PASSIVE_LIVENESS_THRESHOLD
        ),
        fail_fast=True,
    )


@st.cache_resource(show_spinner="Connecting to Encrypted Attendance Database...")
def get_database() -> AttendanceDatabase:
    """Initialize and cache the Privacy-by-Design SQLite + Fernet database."""
    ensure_project_directories()
    return AttendanceDatabase()


# ---------------------------------------------------------------------------
# Image & Drawing Helpers
# ---------------------------------------------------------------------------


def _uploaded_file_to_bgr(uploaded_file: Any) -> np.ndarray:
    """Decode an uploaded Streamlit file into a contiguous uint8 BGR NumPy array."""
    uploaded_file.seek(0)
    pil_img = Image.open(uploaded_file)
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    rgb = np.asarray(pil_img, dtype=np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _select_sharpest_frame(frames_bgr: list[np.ndarray]) -> np.ndarray:
    """Select the sharpest frame (highest Laplacian variance) from a burst."""
    if len(frames_bgr) == 1:
        return frames_bgr[0]
    best_frame = frames_bgr[len(frames_bgr) // 2]
    best_var = -1.0
    for frame in frames_bgr:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if var > best_var:
            best_var = var
            best_frame = frame
    return best_frame


def _annotate_frame_bgr(
    frame_bgr: np.ndarray,
    annotations: list[dict[str, Any]],
) -> np.ndarray:
    """Draw color-coded bounding boxes and labels onto a copy of ``frame_bgr``.

    Colors (in RGB for display, converted via BGR):
      - Green: PRESENT
      - Yellow: FLAGGED_MANUAL_REVIEW
      - Red: UNKNOWN or SPOOF REJECTED
    """
    canvas = frame_bgr.copy()
    for item in annotations:
        x1, y1, x2, y2 = item["bbox"]
        category = item["box_category"]
        if category == "PRESENT":
            color = (0, 200, 0)       # BGR Green
        elif category == "FLAGGED":
            color = (0, 200, 255)     # BGR Yellow/Amber
        else:
            color = (40, 40, 220)     # BGR Red

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = item["label"]
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(canvas, (x1, y_top), (x1 + tw + 8, y1), color, -1)
        text_color = (0, 0, 0) if category == "FLAGGED" else (255, 255, 255)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            text_color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def _open_webcam_capture(
    camera_index: Optional[int] = None,
) -> tuple[Optional[cv2.VideoCapture], Optional[int], str]:
    """Probe Windows backends (CAP_DSHOW, CAP_MSMF, default) across camera indices.

    Verifies both ``cap.isOpened()`` and a test ``cap.read()`` before returning.
    """
    if os.environ.get("AUTOMATED_ATTENDANCE_HEADLESS_TEST") == "1":
        return None, None, ""

    indices = [0, 1, 2] if camera_index is None else [int(camera_index)]
    backends: list[tuple[Optional[int], str]] = [
        (getattr(cv2, "CAP_DSHOW", None), "CAP_DSHOW"),
        (getattr(cv2, "CAP_MSMF", None), "CAP_MSMF"),
        (None, "default"),
    ]

    for idx in indices:
        for backend_id, backend_name in backends:
            cap = cv2.VideoCapture(idx) if backend_id is None else cv2.VideoCapture(idx, backend_id)
            try:
                if cap is not None and cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    test_frame = None
                    ok = False
                    for _ in range(3):
                        ok, frame = cap.read()
                        if ok and frame is not None and frame.size > 0:
                            test_frame = frame
                            if float(np.mean(frame)) >= 5.0:
                                break
                    if ok and test_frame is not None and test_frame.size > 0:
                        # In Auto mode, skip completely black / infrared sensors
                        if camera_index is None and float(np.mean(test_frame)) < 5.0:
                            cap.release()
                            continue
                        return cap, idx, backend_name
            except Exception:
                pass
            if cap is not None:
                cap.release()
    return None, None, ""


class WebcamStream:
    """Thread-safe background OpenCV webcam reader for lag-free MJPEG & instant burst capture."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._frame_buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=30)
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self.requested_index: Optional[int] = None
        self.resolved_index: Optional[int] = None
        self.backend_name: str = ""
        self.running: bool = False

    def ensure_started(self, camera_index: Optional[int] = None) -> bool:
        """Start the stream if stopped, or restart if ``camera_index`` changed."""
        if self.running and self.requested_index == camera_index:
            return True
        self.stop()
        return self.start(camera_index=camera_index)

    def start(self, camera_index: Optional[int] = None) -> bool:
        """Probe and open the webcam, then start the background reader thread."""
        cap, resolved_idx, backend_name = _open_webcam_capture(camera_index=camera_index)
        if cap is None:
            self.running = False
            self.requested_index = camera_index
            self.resolved_index = None
            self.backend_name = ""
            return False

        ok, initial_frame = cap.read()
        now = time.monotonic()
        clean_init = (
            np.ascontiguousarray(initial_frame, dtype=np.uint8)
            if ok and initial_frame is not None and initial_frame.size > 0
            else None
        )

        with self._lock:
            self._cap = cap
            self._frame_buffer.clear()
            self._latest_frame = clean_init
            if clean_init is not None:
                self._frame_buffer.append((now, clean_init))
            self._frame_seq = 1 if clean_init is not None else 0

        self.requested_index = camera_index
        self.resolved_index = resolved_idx
        self.backend_name = backend_name
        self._stop_event.clear()
        self.running = True

        self._thread = threading.Thread(
            target=self._reader_loop,
            name="WebcamStreamReader",
            daemon=True,
        )
        self._thread.start()
        return True

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None or not cap.isOpened():
                break
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                now = time.monotonic()
                clean = np.ascontiguousarray(frame, dtype=np.uint8)
                with self._lock:
                    self._latest_frame = clean
                    self._frame_buffer.append((now, clean))
                    self._frame_seq += 1
            time.sleep(0.01)

    def read(self) -> Optional[np.ndarray]:
        """Return a copy of the latest raw BGR frame (never annotated)."""
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def capture_burst(
        self,
        num_frames: int = 24,
        duration_sec: float = 1.5,
        prompt_text: str = "Capturing live burst... Please blink naturally or turn your head slightly.",
    ) -> list[np.ndarray]:
        """Collect fresh raw frames from the active stream without freezing the UI.

        Uses the pre-filled ring buffer immediately when >= 18 frames spanning >= 1.2s
        are already available; otherwise samples over ``duration_sec``.
        """
        if not self.running:
            return []

        now = time.monotonic()
        with self._lock:
            buffered = list(self._frame_buffer)

        if (
            len(buffered) >= min(18, num_frames)
            and (buffered[-1][0] - buffered[0][0]) >= 1.2
            and (now - buffered[-1][0]) <= 0.35
        ):
            return [f.copy() for _, f in buffered[-num_frames:]]

        frames: list[np.ndarray] = []
        progress_bar = st.progress(0, text=prompt_text)
        interval = duration_sec / max(1, num_frames)

        try:
            for i in range(num_frames):
                t_start = time.perf_counter()
                frame = self.read()
                if frame is not None:
                    frames.append(frame)
                progress_bar.progress(
                    int(((i + 1) / num_frames) * 100),
                    text=f"{prompt_text} ({i + 1}/{num_frames})",
                )
                elapsed = time.perf_counter() - t_start
                if elapsed < interval:
                    time.sleep(interval - elapsed)
        finally:
            progress_bar.empty()

        return frames

    def stop(self) -> None:
        """Signal the reader thread to stop and release the underlying camera handle."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._frame_buffer.clear()
            self._latest_frame = None
            self._frame_seq = 0
        self.running = False
        self.resolved_index = None
        self.backend_name = ""


@st.cache_resource
def get_webcam_stream() -> WebcamStream:
    """Return a shared, thread-safe WebcamStream manager across Streamlit reruns."""
    return WebcamStream()


def _render_preview_bgr_with_guide(raw_bgr: np.ndarray) -> np.ndarray:
    """Create a mirrored BGR preview copy with a subtle center alignment guide box.

    Never mutates ``raw_bgr``.
    """
    mirrored = cv2.flip(raw_bgr, 1)
    h, w = mirrored.shape[:2]

    box_w = int(w * 0.42)
    box_h = int(h * 0.64)
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h

    guide_color = (180, 220, 0)  # BGR Teal-Green
    dash_len = 14
    gap_len = 10
    for x in range(x1, x2, dash_len + gap_len):
        cv2.line(mirrored, (x, y1), (min(x + dash_len, x2), y1), guide_color, 2)
        cv2.line(mirrored, (x, y2), (min(x + dash_len, x2), y2), guide_color, 2)
    for y in range(y1, y2, dash_len + gap_len):
        cv2.line(mirrored, (x1, y), (x1, min(y + dash_len, y2)), guide_color, 2)
        cv2.line(mirrored, (x2, y), (x2, min(y + dash_len, y2)), guide_color, 2)

    label = "Align face here"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    tx = max(8, (w - tw) // 2)
    ty = max(th + 8, y1 - 10)
    cv2.putText(
        mirrored,
        label,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        guide_color,
        2,
        cv2.LINE_AA,
    )
    return mirrored


def _render_preview_with_guide(raw_bgr: np.ndarray) -> np.ndarray:
    """Return an RGB mirrored preview copy with alignment guide (used by helpers/tests)."""
    return cv2.cvtColor(_render_preview_bgr_with_guide(raw_bgr), cv2.COLOR_BGR2RGB)


class _MjpegStreamHandler(BaseHTTPRequestHandler):
    """Serve ``/stream.mjpg`` as multipart/x-mixed-replace directly from WebcamStream."""

    def do_GET(self) -> None:  # noqa: N802
        route = self.path.split("?", 1)[0]
        if route != "/stream.mjpg":
            self.send_response(404)
            self.end_headers()
            return

        self.send_response(200)
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        stream = get_webcam_stream()
        try:
            while stream.running:
                raw = stream.read()
                if raw is not None:
                    annotated_bgr = _render_preview_bgr_with_guide(raw)
                    ok, buf = cv2.imencode(
                        ".jpg",
                        annotated_bgr,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 75],
                    )
                    if ok:
                        jpg_bytes = buf.tobytes()
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg_bytes)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header)
                        self.wfile.write(jpg_bytes)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                time.sleep(0.04)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Silence per-request HTTP stderr logging."""
        return


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


@st.cache_resource
def get_mjpeg_server_port() -> int:
    """Start a single daemon ThreadingHTTPServer on 127.0.0.1 and return its port."""
    try:
        server = _ReusableThreadingHTTPServer(("127.0.0.1", 8502), _MjpegStreamHandler)
    except OSError:
        server = _ReusableThreadingHTTPServer(("127.0.0.1", 0), _MjpegStreamHandler)

    port = int(server.server_address[1])
    thread = threading.Thread(
        target=server.serve_forever,
        name="MjpegStreamServer",
        daemon=True,
    )
    thread.start()
    return port


def _load_uploaded_video_frames(uploaded_video: Any, max_frames: int = 36) -> list[np.ndarray]:
    """Decode up to ``max_frames`` evenly spaced BGR frames from an uploaded video clip."""
    suffix = Path(getattr(uploaded_video, "name", "clip.mp4")).suffix or ".mp4"
    tmp_path: Optional[str] = None
    frames: list[np.ndarray] = []

    try:
        uploaded_video.seek(0)
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(uploaded_video.read())
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return []
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            step = max(1, total // max_frames) if total > max_frames else 1
            idx = 0
            while len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx % step == 0:
                    frames.append(np.ascontiguousarray(frame, dtype=np.uint8))
                idx += 1
        finally:
            cap.release()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    return frames


def _capture_webcam_burst(
    num_frames: int = 30,
    duration_sec: float = 2.5,
    prompt_text: str = "Capturing live burst... Please blink naturally or turn your head slightly.",
    camera_index: Optional[int] = None,
) -> list[np.ndarray]:
    """Capture a short burst of frames from the local webcam using OpenCV."""
    active_stream = get_webcam_stream()
    if active_stream.running and camera_index in (None, active_stream.requested_index):
        return active_stream.capture_burst(
            num_frames=num_frames,
            duration_sec=duration_sec,
            prompt_text=prompt_text,
        )

    cap, resolved_idx, backend_name = _open_webcam_capture(camera_index=camera_index)
    if cap is None:
        return []

    frames: list[np.ndarray] = []
    preview_slot = st.empty()
    progress_bar = st.progress(0, text=prompt_text)
    interval = duration_sec / max(1, num_frames)

    try:
        for i in range(num_frames):
            t_start = time.perf_counter()
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(np.ascontiguousarray(frame, dtype=np.uint8))
            progress_bar.progress(
                int(((i + 1) / num_frames) * 100),
                text=f"{prompt_text} ({i + 1}/{num_frames})",
            )
            elapsed = time.perf_counter() - t_start
            if elapsed < interval:
                time.sleep(interval - elapsed)
    finally:
        cap.release()
        progress_bar.empty()
        preview_slot.empty()

    return frames


def _record_face_attendance(
    db: AttendanceDatabase,
    student_id: Optional[str],
    student_name: str,
    course_code: str,
    similarity_score: float,
    decision_status: str,
    liveness_method: str,
    is_live: bool,
) -> dict[str, Any]:
    """Persist attendance for a recognized, liveness-verified face."""
    if not is_live or student_id is None or decision_status == STATUS_UNKNOWN:
        return {"recorded": False, "duplicate": False, "status": "REJECTED"}

    return db.mark_attendance(
        student_id=student_id,
        course_code=course_code,
        confidence_score=similarity_score,
        liveness_method=liveness_method,
        status=decision_status,
        actor="streamlit_ui",
    )


# ---------------------------------------------------------------------------
# Biometric Dashboard Theme & Pure CSS Animations
# ---------------------------------------------------------------------------


def _inject_biometric_theme_css() -> None:
    """Inject dark biometric theme and GPU-accelerated CSS animations (zero polling)."""
    st.markdown(
        """
        <style>
        @keyframes pulseGlow {
            0%, 100% { opacity: 1; transform: scale(1); box-shadow: 0 0 8px #10b981; }
            50% { opacity: 0.55; transform: scale(0.92); box-shadow: 0 0 14px #34d399; }
        }
        @keyframes scanLaser {
            0% { top: 8%; opacity: 0.25; }
            50% { top: 88%; opacity: 0.9; }
            100% { top: 8%; opacity: 0.25; }
        }
        @keyframes fadeSlideIn {
            0% { opacity: 0; transform: translateY(10px); }
            100% { opacity: 1; transform: translateY(0); }
        }
        .hero-banner {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.92));
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 14px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
        }
        .hero-status {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #34d399;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .hero-dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: #10b981;
            display: inline-block;
            animation: pulseGlow 2s infinite ease-in-out;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 800;
            color: #f8fafc;
            margin: 0;
            line-height: 1.2;
        }
        .hero-sub {
            font-size: 0.9rem;
            color: #94a3b8;
            margin-top: 0.3rem;
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 1.15rem;
        }
        @media (max-width: 900px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        .kpi-card {
            background: rgba(15, 23, 42, 0.72);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        }
        .kpi-card:hover {
            transform: translateY(-3px);
            border-color: rgba(56, 189, 248, 0.45);
            box-shadow: 0 8px 20px rgba(2, 132, 199, 0.18);
        }
        .kpi-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #f1f5f9;
        }
        .guide-steps {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            align-items: center;
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(56, 189, 248, 0.2);
            border-radius: 10px;
            padding: 0.55rem 0.9rem;
            margin-bottom: 0.85rem;
            font-size: 0.86rem;
            color: #cbd5e1;
        }
        .scanner-frame {
            position: relative;
            display: inline-block;
            width: 100%;
            max-width: 560px;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid rgba(56, 189, 248, 0.35);
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.35);
            background: #020617;
        }
        .scanner-frame img {
            display: block;
            width: 100%;
            height: auto;
        }
        .scanner-laser {
            position: absolute;
            left: 6%;
            right: 6%;
            height: 2px;
            background: linear-gradient(90deg, transparent, #38bdf8, #34d399, #38bdf8, transparent);
            box-shadow: 0 0 10px rgba(56, 189, 248, 0.85);
            pointer-events: none;
            animation: scanLaser 3.2s infinite ease-in-out;
        }
        .scanner-corner {
            position: absolute;
            width: 20px;
            height: 20px;
            border-color: #38bdf8;
            border-style: solid;
            pointer-events: none;
        }
        .sc-tl { top: 8px; left: 8px; border-width: 3px 0 0 3px; border-top-left-radius: 4px; }
        .sc-tr { top: 8px; right: 8px; border-width: 3px 3px 0 0; border-top-right-radius: 4px; }
        .sc-bl { bottom: 8px; left: 8px; border-width: 0 0 3px 3px; border-bottom-left-radius: 4px; }
        .sc-br { bottom: 8px; right: 8px; border-width: 0 3px 3px 0; border-bottom-right-radius: 4px; }
        .verdict-card {
            animation: fadeSlideIn 0.35s ease-out;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
            border: 1px solid rgba(148, 163, 184, 0.25);
        }
        .verdict-present {
            background: rgba(16, 185, 129, 0.14);
            border-color: rgba(16, 185, 129, 0.55);
            box-shadow: 0 0 18px rgba(16, 185, 129, 0.18);
        }
        .verdict-flagged {
            background: rgba(245, 158, 11, 0.14);
            border-color: rgba(245, 158, 11, 0.55);
            box-shadow: 0 0 18px rgba(245, 158, 11, 0.16);
        }
        .verdict-reject {
            background: rgba(239, 68, 68, 0.14);
            border-color: rgba(239, 68, 68, 0.55);
            box-shadow: 0 0 18px rgba(239, 68, 68, 0.16);
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.4rem 0 0.75rem 0;
        }
        .pill {
            display: inline-block;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid rgba(148, 163, 184, 0.3);
            background: rgba(30, 41, 59, 0.75);
            color: #e2e8f0;
        }
        .pill-emerald { background: rgba(16, 185, 129, 0.16); border-color: rgba(16, 185, 129, 0.5); color: #6ee7b7; }
        .pill-amber { background: rgba(245, 158, 11, 0.16); border-color: rgba(245, 158, 11, 0.5); color: #fcd34d; }
        .pill-crimson { background: rgba(239, 68, 68, 0.16); border-color: rgba(239, 68, 68, 0.5); color: #fca5a5; }
        .pill-cyan { background: rgba(56, 189, 248, 0.15); border-color: rgba(56, 189, 248, 0.45); color: #7dd3fc; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Tab 1: Live & Class Photo Attendance
# ---------------------------------------------------------------------------


def _render_live_mjpeg_preview(stream: WebcamStream) -> None:
    """Render the native 25 FPS MJPEG camera stream inside an animated scanner frame."""
    port = get_mjpeg_server_port()
    st.markdown(
        f"""
        <div class="scanner-frame">
            <img src="http://127.0.0.1:{port}/stream.mjpg?t={time.time():.3f}" alt="Live Webcam Stream" />
            <div class="scanner-laser"></div>
            <div class="scanner-corner sc-tl"></div>
            <div class="scanner-corner sc-tr"></div>
            <div class="scanner-corner sc-bl"></div>
            <div class="scanner-corner sc-br"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Live Preview (cam {stream.resolved_index}, {stream.backend_name}) — mirrored MJPEG")


def render_attendance_tab(
    db: AttendanceDatabase,
    engine: FaceRecognitionEngine,
    liveness_mgr: LivenessManager,
    course_code: str,
    liveness_strategy: str,
    high_threshold: float,
    low_threshold: float,
) -> None:
    """Render Tab 1: Live Webcam Check & Class Photo Upload."""
    st.header("Live & Class Photo Attendance")

    if not course_code.strip():
        st.warning("Please enter a valid Course Code in the sidebar before marking attendance.")
        return

    students = db.get_all_students(include_embeddings=True, exclude_expired=True)
    if not students:
        st.info("No active enrolled students found in the database. Enroll students in Tab 2 first.")

    mode_1, mode_2 = st.tabs(["Mode 1: Live Webcam Check", "Mode 2: Class Photo Upload"])

    # --- Mode 1: Live Webcam Check ---
    with mode_1:
        st.subheader("Live Webcam Liveness & Attendance")
        st.markdown(
            '<div class="guide-steps">'
            '<span class="pill pill-cyan">1. Align Face</span> → '
            '<span class="pill pill-cyan">2. Blink Naturally</span> → '
            '<span class="pill pill-emerald">3. Click Capture</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        if "camera_index_choice" not in st.session_state:
            st.session_state["camera_index_choice"] = "Auto"

        col_cam, col_toggle, col_btn = st.columns([1, 1, 2])
        with col_cam:
            cam_options: list[Any] = ["Auto", 0, 1, 2]
            cam_choice = st.selectbox(
                "Camera Index",
                options=cam_options,
                index=cam_options.index(st.session_state["camera_index_choice"]),
                key="attendance_camera_index",
            )
            st.session_state["camera_index_choice"] = cam_choice
        with col_toggle:
            preview_enabled = st.toggle(
                "Live Camera Preview",
                value=True,
                key="live_camera_preview_toggle",
            )
        with col_btn:
            capture_clicked = st.button(
                "Capture Live Liveness & Mark Attendance",
                type="primary",
                width="stretch",
            )

        st.markdown(
            f"**Course:** `{course_code}` | **Liveness:** `{liveness_strategy}` | "
            f"**Thresholds:** High `{high_threshold:.2f}` / Low `{low_threshold:.2f}`"
        )

        selected_idx = None if cam_choice == "Auto" else int(cam_choice)
        stream = get_webcam_stream()

        if preview_enabled:
            if stream.ensure_started(camera_index=selected_idx):
                _render_live_mjpeg_preview(stream)
            else:
                st.warning(
                    "Live Camera Preview could not open a local webcam across CAP_DSHOW / CAP_MSMF / default. "
                    "You can toggle it OFF or use the Video Clip Upload / Single-Snapshot options below."
                )
        else:
            if stream.running:
                stream.stop()

        if capture_clicked:
            if preview_enabled and stream.running:
                frames = stream.capture_burst(num_frames=24, duration_sec=1.5)
            else:
                frames = _capture_webcam_burst(
                    num_frames=24,
                    duration_sec=1.5,
                    camera_index=selected_idx,
                )

            if not frames:
                st.error(
                    "Could not access local webcam across CAP_DSHOW / CAP_MSMF / default backends. "
                    "Ensure camera permissions are enabled and no other app is using it, or use the "
                    "Video Clip Upload / Single-Snapshot options below."
                )
            else:
                best_frame = _select_sharpest_frame(frames)
                _process_single_subject_frames(
                    db=db,
                    engine=engine,
                    liveness_mgr=liveness_mgr,
                    frames=frames,
                    best_frame=best_frame,
                    course_code=course_code,
                    liveness_strategy=liveness_strategy,
                    high_threshold=high_threshold,
                    low_threshold=low_threshold,
                    students=students,
                )

        with st.expander("Upload Short Video Clip (.mp4 / .mov / .webm) for Active / Cascaded Liveness"):
            st.caption(
                "Upload a short ~3-second phone-recorded video showing a natural blink or slight head turn "
                "to run full Strategy A or Cascaded liveness without a laptop webcam."
            )
            uploaded_video = st.file_uploader(
                "Upload Short Video Clip",
                type=["mp4", "mov", "webm"],
                key="attendance_video_uploader",
            )
            if uploaded_video is not None and st.button(
                "Analyze Video Clip & Mark Attendance",
                key="analyze_video_clip_btn",
                width="stretch",
            ):
                video_frames = _load_uploaded_video_frames(uploaded_video, max_frames=36)
                if not video_frames:
                    st.error("Could not decode frames from the uploaded video clip.")
                else:
                    best_frame = _select_sharpest_frame(video_frames)
                    _process_single_subject_frames(
                        db=db,
                        engine=engine,
                        liveness_mgr=liveness_mgr,
                        frames=video_frames,
                        best_frame=best_frame,
                        course_code=course_code,
                        liveness_strategy=liveness_strategy,
                        high_threshold=high_threshold,
                        low_threshold=low_threshold,
                        students=students,
                    )

        with st.expander("Fallback: Single-Snapshot Camera Input (for Passive / Disabled tests)"):
            snap = st.camera_input("Take a single snapshot", key="attendance_camera_snap")
            if snap is not None:
                if liveness_strategy in (LIVENESS_STRATEGY_ACTIVE, LIVENESS_STRATEGY_BOTH):
                    st.warning(
                        "Single snapshots cannot verify blink/head-turn movement. "
                        "Running Passive Texture/FFT fallback for this snapshot."
                    )
                    effective_strategy = LIVENESS_STRATEGY_PASSIVE
                else:
                    effective_strategy = liveness_strategy

                snap_bgr = _uploaded_file_to_bgr(snap)
                _process_single_subject_frames(
                    db=db,
                    engine=engine,
                    liveness_mgr=liveness_mgr,
                    frames=[snap_bgr],
                    best_frame=snap_bgr,
                    course_code=course_code,
                    liveness_strategy=effective_strategy,
                    high_threshold=high_threshold,
                    low_threshold=low_threshold,
                    students=students,
                )

    # --- Mode 2: Class Photo Upload ---
    with mode_2:
        st.subheader("Class / Group Photo Attendance")
        st.caption(
            "Detects all faces in an uploaded classroom photo, runs Passive Texture/FFT liveness + "
            "face recognition on each face, and annotates results."
        )
        uploaded_photo = st.file_uploader(
            "Upload Class / Group Photo",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="class_photo_uploader",
        )

        if uploaded_photo is not None:
            frame_bgr = _uploaded_file_to_bgr(uploaded_photo)
            rec_out = engine.recognize_faces(
                image=frame_bgr,
                known_embeddings=students,
                color_space="BGR",
                high_threshold=high_threshold,
                low_threshold=low_threshold,
            )

            if not rec_out.faces:
                st.warning("No faces were detected in the uploaded image.")
                st.image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
                return

            passive_detector: PassiveLivenessDetector = liveness_mgr.passive_detector
            rows: list[dict[str, Any]] = []
            annotations: list[dict[str, Any]] = []
            already_marked_names: list[str] = []

            for idx, face in enumerate(rec_out.faces, start=1):
                if liveness_strategy == "disabled":
                    is_live = True
                    liveness_verdict = "DISABLED"
                    liveness_reason = "Liveness check disabled (demo comparison)."
                    liveness_ms = 0.0
                    liveness_tag = "disabled"
                else:
                    p_res = passive_detector.evaluate(frame_bgr, bbox=face.bbox, color_space="BGR")
                    is_live = p_res.is_live
                    liveness_verdict = f"LIVE ({p_res.liveness_score:.2f})" if is_live else f"SPOOF ({p_res.liveness_score:.2f})"
                    liveness_reason = p_res.reason
                    liveness_ms = p_res.latency_ms
                    liveness_tag = "passive"

                if not is_live:
                    box_cat = "RED"
                    final_status = "SPOOF_REJECTED"
                    label = f"SPOOF ({face.predicted_identity})"
                elif face.decision_status == STATUS_PRESENT:
                    box_cat = "PRESENT"
                    final_status = STATUS_PRESENT
                    label = f"{face.predicted_identity} ({face.similarity_score:.2f})"
                elif face.decision_status == STATUS_FLAGGED:
                    box_cat = "FLAGGED"
                    final_status = STATUS_FLAGGED
                    label = f"{face.predicted_identity}? ({face.similarity_score:.2f})"
                else:
                    box_cat = "RED"
                    final_status = STATUS_UNKNOWN
                    label = f"UNKNOWN ({face.similarity_score:.2f})"

                att_res = _record_face_attendance(
                    db=db,
                    student_id=face.student_id,
                    student_name=face.predicted_identity,
                    course_code=course_code,
                    similarity_score=face.similarity_score,
                    decision_status=face.decision_status,
                    liveness_method=liveness_tag,
                    is_live=is_live,
                )
                if att_res.get("duplicate"):
                    already_marked_names.append(f"{face.predicted_identity} ({face.student_id})")

                annotations.append({"bbox": face.bbox, "box_category": box_cat, "label": label})
                rows.append(
                    {
                        "Face #": idx,
                        "Student ID": face.student_id or "-",
                        "Name": face.predicted_identity,
                        "Similarity Score": round(face.similarity_score, 4),
                        "Liveness Verdict": liveness_verdict,
                        "Explainable Reason": liveness_reason,
                        "Decision": final_status,
                        "Latency (ms)": round(face.inference_time_ms + liveness_ms, 2),
                    }
                )

            annotated_bgr = _annotate_frame_bgr(frame_bgr, annotations)
            st.image(
                cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
                caption=f"Annotated Class Photo ({len(rec_out.faces)} face(s) detected)",
                channels="RGB",
                width="stretch",
            )

            if already_marked_names:
                st.info(
                    "Already marked present today for "
                    f"`{course_code}` (same-day deduplication): " + ", ".join(already_marked_names)
                )

            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _process_single_subject_frames(
    db: AttendanceDatabase,
    engine: FaceRecognitionEngine,
    liveness_mgr: LivenessManager,
    frames: list[np.ndarray],
    best_frame: np.ndarray,
    course_code: str,
    liveness_strategy: str,
    high_threshold: float,
    low_threshold: float,
    students: list[dict[str, Any]],
) -> None:
    """Run liveness + recognition on a single-subject burst/snapshot and display results."""
    rec_out = engine.recognize_faces(
        image=best_frame,
        known_embeddings=students,
        color_space="BGR",
        high_threshold=high_threshold,
        low_threshold=low_threshold,
    )
    primary_bbox = rec_out.faces[0].bbox if rec_out.faces else None

    if liveness_strategy == "disabled":
        is_live = True
        liveness_score = 1.0
        liveness_reason = "Liveness check disabled (demo comparison)."
        liveness_ms = 0.0
    else:
        is_live, eval_res = liveness_mgr.allow_attendance(
            frames=frames,
            frame=best_frame,
            bbox=primary_bbox,
            color_space="BGR",
            strategy=liveness_strategy,
            challenge="any",
        )
        liveness_score = eval_res.liveness_score
        liveness_reason = eval_res.reason
        liveness_ms = eval_res.latency_ms

    if not rec_out.faces:
        st.warning(f"No face detected in the captured frame. Liveness status: {liveness_reason}")
        st.image(cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
        return

    face = rec_out.faces[0]
    if not is_live:
        box_cat = "RED"
        label = f"SPOOF REJECTED ({liveness_score:.2f})"
        verdict_cls = "verdict-reject"
        verdict_title = "SPOOF_SUSPECTED — Attendance Blocked"
        pill_cls = "pill-crimson"
    elif face.decision_status == STATUS_PRESENT:
        box_cat = "PRESENT"
        label = f"{face.predicted_identity} ({face.similarity_score:.2f})"
        verdict_cls = "verdict-present"
        verdict_title = f"PRESENT — {face.predicted_identity}"
        pill_cls = "pill-emerald"
    elif face.decision_status == STATUS_FLAGGED:
        box_cat = "FLAGGED"
        label = f"{face.predicted_identity}? ({face.similarity_score:.2f})"
        verdict_cls = "verdict-flagged"
        verdict_title = f"FLAGGED_MANUAL_REVIEW — {face.predicted_identity}"
        pill_cls = "pill-amber"
    else:
        box_cat = "RED"
        label = f"UNKNOWN ({face.similarity_score:.2f})"
        verdict_cls = "verdict-reject"
        verdict_title = "UNKNOWN — Unenrolled Subject"
        pill_cls = "pill-crimson"

    st.markdown(
        f"""
        <div class="verdict-card {verdict_cls}">
            <div style="font-size:1.08rem; font-weight:700; color:#f8fafc;">{verdict_title}</div>
            <div class="pill-row">
                <span class="pill {pill_cls}">Cosine: {face.similarity_score:.4f}</span>
                <span class="pill pill-cyan">Liveness: {f"{liveness_score:.3f}" if liveness_strategy != "disabled" else "Disabled"}</span>
                <span class="pill">Rec: {rec_out.total_inference_time_ms:.1f} ms | Live: {liveness_ms:.1f} ms</span>
            </div>
            <div style="font-size:0.86rem; color:#cbd5e1;">{liveness_reason}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    annotated = _annotate_frame_bgr(
        best_frame,
        [{"bbox": face.bbox, "box_category": box_cat, "label": label}],
    )
    col_img, col_metrics = st.columns([1, 1])
    with col_img:
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")

    with col_metrics:
        st.metric("Predicted Identity", face.predicted_identity)
        st.progress(
            float(np.clip(face.similarity_score, 0.0, 1.0)),
            text=f"Cosine Similarity Confidence: {face.similarity_score:.4f}",
        )
        st.metric("Liveness Score", f"{liveness_score:.3f}" if liveness_strategy != "disabled" else "N/A")
        st.caption(f"**Liveness Verdict:** {liveness_reason}")
        st.caption(
            f"**Latency:** Recognition `{rec_out.total_inference_time_ms:.1f} ms` | "
            f"Liveness `{liveness_ms:.1f} ms`"
        )

    if is_live and face.student_id is not None and face.decision_status != STATUS_UNKNOWN:
        att_res = _record_face_attendance(
            db=db,
            student_id=face.student_id,
            student_name=face.predicted_identity,
            course_code=course_code,
            similarity_score=face.similarity_score,
            decision_status=face.decision_status,
            liveness_method=liveness_strategy,
            is_live=is_live,
        )
        if att_res.get("duplicate"):
            st.info(att_res["message"])
        elif att_res.get("recorded"):
            if face.decision_status == STATUS_PRESENT:
                st.success(f"Marked PRESENT: {face.predicted_identity} ({face.student_id}) for {course_code}.")
            else:
                st.warning(
                    f"Marked FLAGGED_MANUAL_REVIEW: {face.predicted_identity} ({face.student_id}) "
                    f"for {course_code}. Teacher review required in Tab 3."
                )


# ---------------------------------------------------------------------------
# Tab 2: Student Enrollment (Privacy-Compliant)
# ---------------------------------------------------------------------------


def render_enrollment_tab(
    db: AttendanceDatabase,
    engine: FaceRecognitionEngine,
) -> None:
    """Render Tab 2: Consent-gated biometric enrollment & Enrolled Students Directory."""
    st.header("Student Enrollment (Privacy-Compliant)")
    st.caption(
        "Raw face images are processed strictly in memory to compute an averaged 512-D L2-normalized "
        "embedding, encrypted with Fernet before SQLite storage, and immediately discarded."
    )

    if "enroll_snapshots" not in st.session_state:
        st.session_state["enroll_snapshots"] = []
    if "camera_index_choice" not in st.session_state:
        st.session_state["camera_index_choice"] = "Auto"

    enrolled_list = db.get_all_students(include_embeddings=False)
    stream = get_webcam_stream()

    sub_enroll, sub_directory = st.tabs(
        [
            "➕ Enroll New Student",
            f"📋 Enrolled Students (Total: {len(enrolled_list)})",
        ]
    )

    with sub_enroll:
        col_left, col_right = st.columns(2)
        with col_left:
            student_id = st.text_input("Student ID", placeholder="e.g., S2026-001")
            full_name = st.text_input("Full Name", placeholder="e.g., Ayesha Khan")
            retention_days = st.number_input(
                "Retention Period (days)",
                min_value=1,
                max_value=1825,
                value=120,
                step=1,
            )
            overwrite_existing = st.checkbox("Overwrite existing template if Student ID already exists", value=False)
            consent_confirmed = st.checkbox(
                "I confirm written informed consent has been obtained from this participant",
                value=False,
            )

        with col_right:
            enroll_source = st.radio(
                "Enrollment Image Source",
                ["Upload Multiple Photos (5–15 images)", "Quick Webcam Snapshots"],
                horizontal=True,
            )
            uploaded_files: list[Any] = []
            if enroll_source.startswith("Upload"):
                if stream.running:
                    stream.stop()
                uploaded_files = st.file_uploader(
                    "Upload 5–15 clear face photos (varied slight angles/lighting)",
                    type=["jpg", "jpeg", "png", "bmp", "webp"],
                    accept_multiple_files=True,
                    key="enroll_uploader",
                ) or []
                st.caption(f"Selected {len(uploaded_files)} uploaded image(s).")
            else:
                cam_options: list[Any] = ["Auto", 0, 1, 2]
                cam_choice = st.selectbox(
                    "Camera Index",
                    options=cam_options,
                    index=cam_options.index(st.session_state["camera_index_choice"]),
                    key="enroll_camera_index",
                )
                st.session_state["camera_index_choice"] = cam_choice
                selected_idx = None if cam_choice == "Auto" else int(cam_choice)

                if stream.ensure_started(camera_index=selected_idx):
                    _render_live_mjpeg_preview(stream)
                else:
                    st.warning(
                        "Could not open a local webcam across CAP_DSHOW / CAP_MSMF / default. "
                        "Switch to 'Upload Multiple Photos' or check camera permissions."
                    )

                c_add, c_burst, c_clear = st.columns(3)
                with c_add:
                    if st.button("Capture Snapshot", type="primary", disabled=(not stream.running), width="stretch"):
                        frame = stream.read()
                        if frame is not None:
                            st.session_state["enroll_snapshots"].append(frame)
                        else:
                            st.warning("Waiting for webcam frame; try again in a moment.")
                with c_burst:
                    if st.button("Auto-Capture 6 Frames", disabled=(not stream.running), width="stretch"):
                        burst = stream.capture_burst(
                            num_frames=6,
                            duration_sec=1.5,
                            prompt_text="Capturing enrollment frames...",
                        )
                        if burst:
                            st.session_state["enroll_snapshots"].extend(burst)
                        else:
                            st.error("Webcam not available for auto-capture.")
                with c_clear:
                    if st.button("Clear Snapshots", width="stretch"):
                        st.session_state["enroll_snapshots"].clear()

                st.caption(f"Buffered webcam snapshots in memory: {len(st.session_state['enroll_snapshots'])}")

        if st.button("Enroll Student (Encrypt & Save Template)", type="primary"):
            if not consent_confirmed:
                st.error(
                    "Enrollment blocked: You must confirm written informed consent has been obtained "
                    "from this participant."
                )
            elif not student_id.strip() or not full_name.strip():
                st.error("Please provide both Student ID and Full Name.")
            else:
                images_bgr: list[np.ndarray] = []
                try:
                    if enroll_source.startswith("Upload"):
                        if not uploaded_files:
                            st.error("Please upload face photos before enrolling.")
                            return
                        if len(uploaded_files) < 5:
                            st.warning("Fewer than 5 images provided; proceeding, though 5–15 images are recommended.")
                        images_bgr = [_uploaded_file_to_bgr(f) for f in uploaded_files]
                    else:
                        images_bgr = list(st.session_state["enroll_snapshots"])
                        if not images_bgr:
                            st.error("Please capture at least one webcam snapshot before enrolling.")
                            return

                    with st.spinner("Extracting 512-D embeddings and encrypting biometric template..."):
                        enroll_res = engine.enroll_from_images(images_bgr, color_space="BGR")
                        record = db.enroll_student(
                            student_id=student_id.strip(),
                            name=full_name.strip(),
                            embedding=enroll_res.embedding,
                            consent_given=True,
                            retention_days=int(retention_days),
                            actor="streamlit_ui",
                            overwrite=overwrite_existing,
                        )
                    st.success(
                        f"Enrolled **{record['name']}** (`{record['student_id']}`) using "
                        f"{enroll_res.num_images_used}/{enroll_res.num_images_total} image(s) "
                        f"(consistency={enroll_res.consistency_score:.3f}, retention expires {record['retention_expiry_date']}). "
                        "Raw images have been discarded from memory."
                    )
                except Exception as exc:
                    st.error(f"Enrollment failed: {exc}")
                finally:
                    # Privacy-by-Design: immediately discard raw images from memory
                    images_bgr.clear()
                    st.session_state["enroll_snapshots"].clear()
                    gc.collect()

    with sub_directory:
        st.metric("Total Enrolled Students", len(enrolled_list))
        search_q = st.text_input(
            "Search by Name or Roll Number",
            placeholder="Type student name or ID...",
            key="enrolled_directory_search",
        ).strip().lower()

        roster_rows = [
            {
                "Roll Number / Student ID": s["student_id"],
                "Full Name": s["name"],
                "Enrollment Timestamp": s["enrollment_date"],
                "Retention Expiry Date": s["retention_expiry_date"],
                "Template Status": "Encrypted 512-D Fernet",
            }
            for s in enrolled_list
            if not search_q
            or search_q in str(s["student_id"]).lower()
            or search_q in str(s["name"]).lower()
        ]

        if roster_rows:
            roster_df = pd.DataFrame(roster_rows)
            st.dataframe(roster_df, width="stretch", hide_index=True)
            st.download_button(
                label="Download Enrolled Roster (CSV)",
                data=roster_df.to_csv(index=False).encode("utf-8"),
                file_name="enrolled_students_roster.csv",
                mime="text/csv",
            )
        else:
            st.info("No enrolled students match your search query." if search_q else "No students enrolled yet.")


# ---------------------------------------------------------------------------
# Tab 3: Teacher Admin Panel
# ---------------------------------------------------------------------------


def render_admin_tab(db: AttendanceDatabase) -> None:
    """Render Tab 3: Filterable attendance log, Review Queue, Manual Edit, and CSV Export."""
    st.header("Teacher Admin Panel")

    # Filters
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        filter_course = st.text_input("Filter by Course Code (optional)", value="", key="admin_course_filter")
    with f_col2:
        use_date_filter = st.checkbox("Filter by Date", value=False, key="admin_use_date")
        filter_date_val = st.date_input(
            "Attendance Date",
            value=date.today(),
            disabled=not use_date_filter,
            key="admin_date_filter",
        )
    with f_col3:
        filter_status = st.selectbox(
            "Filter by Status",
            options=["ALL", STATUS_PRESENT, STATUS_FLAGGED],
            key="admin_status_filter",
        )

    course_arg = filter_course.strip() or None
    date_arg = filter_date_val.isoformat() if use_date_filter else None
    status_arg = None if filter_status == "ALL" else filter_status

    records = db.get_attendance(
        course_code=course_arg,
        date=date_arg,
        status=status_arg,
    )

    present_cnt = sum(1 for r in records if r["status"] == STATUS_PRESENT)
    flagged_cnt = sum(1 for r in records if r["status"] == STATUS_FLAGGED)
    override_cnt = len(db.get_access_logs(action="UPDATE_ATTENDANCE_STATUS", limit=500))
    st.markdown(
        f"""
        <div class="pill-row">
            <span class="pill pill-cyan">Total Marked: {len(records)}</span>
            <span class="pill pill-emerald">Auto-Present: {present_cnt}</span>
            <span class="pill pill-amber">Flagged: {flagged_cnt}</span>
            <span class="pill">Manual Overrides: {override_cnt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader(f"Attendance Records ({len(records)})")
    if records:
        st.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)
    else:
        st.info("No attendance records match the current filters.")

    # Export to CSV
    exp_col1, exp_col2 = st.columns([1, 2])
    with exp_col1:
        if st.button("Export to CSV", width="stretch"):
            csv_path = db.export_attendance_csv(
                course_code=course_arg,
                date=date_arg,
                status=status_arg,
                actor="teacher_admin",
            )
            st.session_state["last_exported_csv"] = str(csv_path)
            st.success(f"Exported to `{csv_path.relative_to(EXPORTS_DIR.parent)}`")
    with exp_col2:
        last_csv = st.session_state.get("last_exported_csv")
        if last_csv and Path(last_csv).is_file():
            csv_bytes = Path(last_csv).read_bytes()
            st.download_button(
                label=f"Download {Path(last_csv).name}",
                data=csv_bytes,
                file_name=Path(last_csv).name,
                mime="text/csv",
            )

    st.divider()

    # Dedicated Low-Confidence Review Queue
    st.subheader("Low-Confidence Review Queue (FLAGGED_MANUAL_REVIEW)")
    flagged_records = db.get_attendance(
        course_code=course_arg,
        date=date_arg,
        status=STATUS_FLAGGED,
    )
    if not flagged_records:
        st.success("No flagged records awaiting manual review.")
    else:
        for rec in flagged_records:
            with st.container(border=True):
                c_info, c_approve, c_reject = st.columns([3, 1, 1])
                with c_info:
                    st.markdown(
                        f"**ID #{rec['id']}** — {rec.get('student_name') or 'Unknown'} (`{rec['student_id']}`) | "
                        f"Course: `{rec['course_code']}` | Score: `{rec['confidence_score']:.4f}` | "
                        f"Liveness: `{rec['liveness_method']}` | Time: `{rec['timestamp']}`"
                    )
                with c_approve:
                    if st.button("Approve (PRESENT)", key=f"approve_{rec['id']}", width="stretch"):
                        db.update_attendance_status(
                            attendance_id=rec["id"],
                            new_status=STATUS_PRESENT,
                            actor="teacher_admin",
                            reason="Approved from Low-Confidence Review Queue",
                        )
                        st.rerun()
                with c_reject:
                    if st.button("Reject (ABSENT)", key=f"reject_{rec['id']}", width="stretch"):
                        db.delete_attendance_record(
                            attendance_id=rec["id"],
                            actor="teacher_admin",
                            reason="Rejected as ABSENT from Low-Confidence Review Queue",
                        )
                        st.rerun()

    st.divider()

    # Manual Status Edit Form
    st.subheader("Manual Status Edit")
    all_records = db.get_attendance()
    if not all_records:
        st.caption("No attendance records available to edit.")
    else:
        with st.form("manual_status_edit_form"):
            record_map = {
                f"#{r['id']} | {r['student_id']} ({r.get('student_name') or 'N/A'}) | {r['course_code']} | {r['status']}": r["id"]
                for r in all_records
            }
            selected_label = st.selectbox("Select Attendance Record", options=list(record_map.keys()))
            new_status_choice = st.selectbox(
                "New Status",
                options=[STATUS_PRESENT, STATUS_FLAGGED, "ABSENT (Remove Record)"],
            )
            edit_reason = st.text_input("Audit Reason (optional)", value="Manual teacher override")
            submitted = st.form_submit_button("Apply Status Update")
            if submitted:
                target_id = record_map[selected_label]
                if new_status_choice.startswith("ABSENT"):
                    db.delete_attendance_record(
                        attendance_id=target_id,
                        actor="teacher_admin",
                        reason=edit_reason,
                    )
                else:
                    db.update_attendance_status(
                        attendance_id=target_id,
                        new_status=new_status_choice,
                        actor="teacher_admin",
                        reason=edit_reason,
                    )
                st.success(f"Updated record #{target_id}.")
                st.rerun()


# ---------------------------------------------------------------------------
# Tab 4: Privacy & Data Governance
# ---------------------------------------------------------------------------


def render_privacy_tab(db: AttendanceDatabase) -> None:
    """Render Tab 4: Right to Erasure, Retention Purge, and Access & Audit Logs."""
    st.header("Privacy & Data Governance")
    st.markdown(
        """
        <div class="pill-row">
            <span class="pill pill-emerald">🔒 Fernet AES-128 Active</span>
            <span class="pill pill-cyan">🚫 Zero Raw Image Storage</span>
            <span class="pill pill-emerald">🛡️ SQLite Secure Delete ON</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_erase, col_purge = st.columns(2)

    with col_erase:
        st.subheader("Delete Student Data (Right to Erasure)")
        enrolled = db.get_all_students(include_embeddings=False)
        enrolled_ids = [s["student_id"] for s in enrolled]
        erase_id = st.text_input(
            "Student ID to Erase",
            placeholder="Enter Student ID",
            key="erase_student_id_input",
        )
        if enrolled_ids:
            st.caption("Enrolled IDs: " + ", ".join(f"`{sid}`" for sid in enrolled_ids))
        erase_reason = st.text_input(
            "Erasure Reason",
            value="Student right-to-erasure request",
            key="erase_reason_input",
        )
        confirm_erase = st.checkbox(
            "I confirm permanent erasure of this student's encrypted template and attendance history",
            value=False,
            key="confirm_erase_checkbox",
        )
        if st.button("Execute Right to Erasure", type="primary", key="execute_erase_btn"):
            if not erase_id.strip():
                st.error("Please enter a Student ID.")
            elif not confirm_erase:
                st.error("Please check the confirmation box before executing permanent erasure.")
            else:
                res = db.delete_student_data(
                    student_id=erase_id.strip(),
                    actor="privacy_admin",
                    reason=erase_reason,
                )
                if res["student_deleted"] or res["attendance_records_deleted"] > 0:
                    st.success(
                        f"Erased data for `{res['student_id']}`: "
                        f"student_deleted={res['student_deleted']}, "
                        f"attendance_deleted={res['attendance_records_deleted']}."
                    )
                else:
                    st.warning(f"No records found for Student ID `{erase_id.strip()}`.")

    with col_purge:
        st.subheader("Retention Policy Enforcement")
        st.caption(
            "Deletes all student biometric templates and linked attendance rows whose "
            "`retention_expiry_date` has passed, then runs SQLite `VACUUM`."
        )
        if st.button("Purge Expired Retention Records", width="stretch", key="purge_expired_btn"):
            purge_res = db.purge_expired_records(actor="privacy_admin")
            st.success(
                f"Purge completed at `{purge_res['reference_time']}`: "
                f"{purge_res['students_deleted']} student(s) and "
                f"{purge_res['attendance_records_deleted']} attendance record(s) removed."
            )

    st.divider()
    st.subheader("Access & Audit Logs (Read-Only)")
    log_limit = st.slider("Max Log Entries", min_value=10, max_value=250, value=50, step=10)
    logs = db.get_access_logs(limit=log_limit)
    if logs:
        st.dataframe(pd.DataFrame(logs), width="stretch", hide_index=True)
    else:
        st.info("No audit log entries recorded yet.")


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Automated Attendance via Face Recognition",
        page_icon="🎓",
        layout="wide",
    )
    _inject_biometric_theme_css()

    with st.sidebar:
        st.header("Session Controls")
        course_code = st.text_input("Course Code", value="CS-301", key="sidebar_course_code")
        liveness_label = st.selectbox(
            "Liveness Mode",
            options=list(LIVENESS_MODE_LABELS.keys()),
            index=2,  # Default: Both (Cascaded)
            key="sidebar_liveness_mode",
        )
        liveness_strategy = LIVENESS_MODE_LABELS[liveness_label]

        high_threshold = st.slider(
            "High Threshold (PRESENT)",
            min_value=0.50,
            max_value=0.95,
            value=DEFAULT_HIGH_THRESHOLD,
            step=0.01,
            key="sidebar_high_threshold",
        )
        low_threshold = st.slider(
            "Low Threshold (MANUAL REVIEW)",
            min_value=0.30,
            max_value=float(round(high_threshold - 0.01, 2)),
            value=min(DEFAULT_LOW_THRESHOLD, float(round(high_threshold - 0.01, 2))),
            step=0.01,
            key="sidebar_low_threshold",
        )
        passive_threshold = st.slider(
            "Passive Liveness Threshold",
            min_value=0.20,
            max_value=0.80,
            value=DEFAULT_PASSIVE_LIVENESS_THRESHOLD,
            step=0.01,
            key="sidebar_passive_threshold",
        )

    db = get_database()
    engine = get_recognition_engine()
    liveness_mgr = get_liveness_manager()
    liveness_mgr.passive_detector.liveness_threshold = float(passive_threshold)

    enrolled_count = len(db.get_all_students(include_embeddings=False))
    today_iso = date.today().isoformat()
    today_course_records = db.get_attendance(
        course_code=course_code.strip() or None,
        date=today_iso,
    )
    today_present_cnt = sum(1 for r in today_course_records if r["status"] == STATUS_PRESENT)
    flagged_review_cnt = len(db.get_attendance(status=STATUS_FLAGGED))
    short_liveness = liveness_label.split(":", 1)[0]

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-status"><span class="hero-dot"></span> SYSTEM ONLINE — EDGE CPU BIOMETRICS</div>
            <div class="hero-title">Automated Attendance via Face Recognition</div>
            <div class="hero-sub">Privacy-by-Design (Fernet AES-128 Templates) · Dual Anti-Spoofing (Active + Passive) · Native 25 FPS MJPEG</div>
        </div>
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Total Enrolled Students</div>
                <div class="kpi-value">{enrolled_count}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Today's Present ({course_code or "ALL"})</div>
                <div class="kpi-value">{today_present_cnt}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Flagged for Review</div>
                <div class="kpi-value">{flagged_review_cnt}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Active Liveness Mode</div>
                <div class="kpi-value" style="font-size:1.05rem;">{short_liveness}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_options = [
        "1. Live & Class Photo Attendance",
        "2. Student Enrollment",
        "3. Teacher Admin Panel",
        "4. Privacy & Data Governance",
    ]
    if hasattr(st, "segmented_control"):
        active_tab = st.segmented_control(
            "Navigation",
            options=nav_options,
            default=nav_options[0],
            label_visibility="collapsed",
            width="stretch",
            key="main_nav_tab",
        )
        if active_tab is None:
            active_tab = nav_options[0]
    else:
        active_tab = st.radio(
            "Navigation",
            options=nav_options,
            index=0,
            horizontal=True,
            label_visibility="collapsed",
            key="main_nav_tab",
        )

    if active_tab == nav_options[0]:
        render_attendance_tab(
            db=db,
            engine=engine,
            liveness_mgr=liveness_mgr,
            course_code=course_code,
            liveness_strategy=liveness_strategy,
            high_threshold=high_threshold,
            low_threshold=low_threshold,
        )
    elif active_tab == nav_options[1]:
        render_enrollment_tab(db=db, engine=engine)
    elif active_tab == nav_options[2]:
        stream = get_webcam_stream()
        if stream.running:
            stream.stop()
        render_admin_tab(db=db)
    else:
        stream = get_webcam_stream()
        if stream.running:
            stream.stop()
        render_privacy_tab(db=db)


if __name__ == "__main__":
    main()
