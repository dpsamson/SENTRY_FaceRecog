"""Hikvision IP camera capture sources (RTSP latest-frame & ISAPI HTTP snapshot).

Supports two standard Hikvision LAN interfaces with zero extra third-party packages:
  1. RTSP (`CAMERA_TRANSPORT=rtsp`, default):
     `rtsp://<user>:<pass>@<host>:<rtsp_port>/Streaming/Channels/<channel>`
     Uses TCP transport and a lightweight background grabber thread that keeps only
     the latest frame (eliminates OpenCV's multi-second RTSP buffer lag) with automatic
     reconnect on drop.
  2. ISAPI HTTP Snapshot (`CAMERA_TRANSPORT=isapi`):
     `http://<host>:<http_port>/ISAPI/Streaming/channels/<channel>/picture`
     Fetches on-demand JPEG snapshots using HTTP Digest (or Basic) authentication via
     Python stdlib `urllib.request`, consuming zero CPU while idle.

Credentials are URL-encoded automatically and NEVER appear in `repr()` or logs.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
import threading
import time
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import (
    HTTPBasicAuthHandler,
    HTTPDigestAuthHandler,
    HTTPPasswordMgrWithDefaultRealm,
    ProxyHandler,
    Request,
    build_opener,
)

import cv2
import numpy as np

from .capture import CameraDisconnectedError, CaptureError, CapturedFrame, CaptureRegion

VALID_TRANSPORTS = ("rtsp", "isapi")


def redact_url_credentials(url: str) -> str:
    """Return `url` with any embedded username/password replaced by `***`."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<redacted-url>"
    if parts.username is None and parts.password is None:
        return url
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"***:***@{host}"
    if parts.port is not None:
        netloc = f"{netloc}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


@dataclass(frozen=True)
class HikvisionConfig:
    """Private Hikvision camera settings loaded from `.env` / environment."""

    transport: str = "rtsp"
    host: str = ""
    username: str = "admin"
    password: str = ""
    channel: str = "102"
    rtsp_port: int = 554
    http_port: int = 80
    raw_source: str = ""
    timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        t = self.transport.strip().lower()
        if t not in VALID_TRANSPORTS:
            raise CaptureError(f"CAMERA_TRANSPORT must be one of {VALID_TRANSPORTS}, got {self.transport!r}")
        object.__setattr__(self, "transport", t)

    def __repr__(self) -> str:
        return (
            f"HikvisionConfig(transport={self.transport!r}, host={self.host!r}, "
            f"channel={self.channel!r}, rtsp_port={self.rtsp_port}, http_port={self.http_port}, "
            f"url={self.redacted_url!r})"
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.raw_source.strip() or self.host.strip())

    def build_rtsp_url(self) -> str:
        raw = self.raw_source.strip()
        if raw.lower().startswith("rtsp://"):
            return raw
        if not self.host.strip():
            raise CaptureError("HIKVISION_HOST (or CAMERA_SOURCE) is not configured")
        user_q = quote(self.username, safe="")
        pass_q = quote(self.password, safe="")
        auth = f"{user_q}:{pass_q}@" if self.username else ""
        return f"rtsp://{auth}{self.host.strip()}:{int(self.rtsp_port)}/Streaming/Channels/{self.channel.strip()}"

    def build_isapi_url(self) -> str:
        raw = self.raw_source.strip()
        if raw.lower().startswith(("http://", "https://")):
            return raw
        if not self.host.strip():
            raise CaptureError("HIKVISION_HOST (or CAMERA_SOURCE) is not configured")
        return f"http://{self.host.strip()}:{int(self.http_port)}/ISAPI/Streaming/channels/{self.channel.strip()}/picture"

    @property
    def redacted_url(self) -> str:
        if not self.is_configured:
            return "<unconfigured>"
        url = self.build_isapi_url() if self.transport == "isapi" else self.build_rtsp_url()
        return redact_url_credentials(url)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "HikvisionConfig":
        src = os.environ if env is None else env
        raw_source = str(src.get("CAMERA_SOURCE", "")).strip()
        transport = str(src.get("CAMERA_TRANSPORT", "")).strip().lower()
        if not transport:
            if raw_source.lower().startswith(("http://", "https://")):
                transport = "isapi"
            else:
                transport = "rtsp"
        return cls(
            transport=transport,
            host=str(src.get("HIKVISION_HOST", "")).strip(),
            username=str(src.get("HIKVISION_USER", "admin")).strip(),
            password=str(src.get("HIKVISION_PASS", "")),
            channel=str(src.get("HIKVISION_CHANNEL", "102")).strip() or "102",
            rtsp_port=int(src.get("HIKVISION_RTSP_PORT", "554") or 554),
            http_port=int(src.get("HIKVISION_HTTP_PORT", "80") or 80),
            raw_source=raw_source,
            timeout_seconds=float(src.get("HIKVISION_TIMEOUT_SECONDS", "5.0") or 5.0),
        )


class RtspLatestFrameSource:
    """Low-latency RTSP `FrameSource` with a background latest-frame reader thread.

    Forces RTSP over TCP (avoids UDP packet drops on campus LANs), discards stale
    buffered frames so callers always receive the most recent frame, and reconnects
    automatically on stream dropouts.
    """

    def __init__(
        self,
        *,
        rtsp_url: str,
        lane_id: str = "lane-car-in",
        camera_alias: str = "camera-entry-car",
        capture_region: CaptureRegion | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        monotonic: Callable[[], float] = time.monotonic,
        reconnect_delay_s: float = 1.5,
        opener: Callable[[str], Any] | None = None,
    ):
        self._rtsp_url = rtsp_url
        self._redacted_url = redact_url_credentials(rtsp_url)
        self._lane_id = lane_id
        self._camera_alias = camera_alias
        self._capture_region = capture_region
        self._clock = clock
        self._monotonic = monotonic
        self._reconnect_delay_s = max(0.05, float(reconnect_delay_s))
        self._opener = opener or self._default_open

        self._lock = threading.Lock()
        self._latest_bgr: np.ndarray | None = None
        self._latest_ts: datetime | None = None
        self._latest_mono: float = 0.0
        self._connected = False
        self._seq = 0
        self._dropped_frames = 0
        self._unread_latest = False
        self._stop_event = threading.Event()
        self._cap: Any = None
        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"rtsp-{camera_alias}",
            daemon=True,
        )
        self._thread.start()

    def __repr__(self) -> str:
        return (
            f"RtspLatestFrameSource(alias={self._camera_alias!r}, "
            f"url={self._redacted_url!r}, connected={self._connected})"
        )

    @staticmethod
    def _default_open(url: str) -> cv2.VideoCapture:
        # Prefer TCP transport and low-latency FFmpeg buffer settings.
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            cap = self._opener(self._rtsp_url)
            self._cap = cap
            if cap is None or not cap.isOpened():
                with self._lock:
                    self._connected = False
                if cap is not None:
                    cap.release()
                self._stop_event.wait(self._reconnect_delay_s)
                continue

            with self._lock:
                self._connected = True

            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    with self._lock:
                        self._connected = False
                    break
                now_utc = self._clock().astimezone(timezone.utc)
                now_mono = float(self._monotonic())
                with self._lock:
                    if self._unread_latest:
                        self._dropped_frames += 1
                    self._latest_bgr = frame
                    self._latest_ts = now_utc
                    self._latest_mono = now_mono
                    self._unread_latest = True

            cap.release()
            self._cap = None
            if not self._stop_event.is_set():
                self._stop_event.wait(self._reconnect_delay_s)

    @property
    def lane_id(self) -> str:
        return self._lane_id

    @property
    def camera_alias(self) -> str:
        return self._camera_alias

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def dropped_frames(self) -> int:
        with self._lock:
            return self._dropped_frames

    def read_frame(self, *, wait_seconds: float = 1.5) -> CapturedFrame | None:
        deadline = time.monotonic() + max(0.0, wait_seconds)
        while True:
            with self._lock:
                if self._latest_bgr is not None:
                    frame = self._latest_bgr.copy()
                    ts = self._latest_ts or self._clock().astimezone(timezone.utc)
                    mono = self._latest_mono or float(self._monotonic())
                    self._unread_latest = False
                    self._seq += 1
                    seq = self._seq
                    break
                is_conn = self._connected
            if time.monotonic() >= deadline:
                if not is_conn:
                    raise CameraDisconnectedError(
                        f"Hikvision RTSP stream not connected ({self._redacted_url})"
                    )
                return None
            time.sleep(0.02)

        cropped = self._capture_region.apply(frame) if self._capture_region else frame
        return CapturedFrame(
            image_bgr=cropped,
            captured_at_utc=ts,
            monotonic_s=mono,
            lane_id=self._lane_id,
            camera_alias=self._camera_alias,
            sequence_id=seq,
        )

    def reconnect(self) -> bool:
        self.reset_buffer()
        cap = self._cap
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        return self.connected

    def reset_buffer(self) -> None:
        with self._lock:
            self._latest_bgr = None
            self._latest_ts = None
            self._unread_latest = False

    def close(self) -> None:
        self._stop_event.set()
        cap = self._cap
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        with self._lock:
            self._connected = False


class HikvisionIsapiSnapshotSource:
    """On-demand Hikvision ISAPI HTTP JPEG snapshot `FrameSource`.

    Uses stdlib `HTTPDigestAuthHandler` (+ `HTTPBasicAuthHandler` fallback) to fetch
    `GET /ISAPI/Streaming/channels/<channel>/picture` only when a frame is requested.
    """

    def __init__(
        self,
        *,
        snapshot_url: str,
        username: str = "admin",
        password: str = "",
        lane_id: str = "lane-car-in",
        camera_alias: str = "camera-entry-car",
        capture_region: CaptureRegion | None = None,
        timeout_seconds: float = 5.0,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        monotonic: Callable[[], float] = time.monotonic,
    ):
        self._url = snapshot_url
        self._redacted_url = redact_url_credentials(snapshot_url)
        self._lane_id = lane_id
        self._camera_alias = camera_alias
        self._capture_region = capture_region
        self._timeout = float(timeout_seconds)
        self._clock = clock
        self._monotonic = monotonic
        self._connected = True
        self._seq = 0
        self._dropped_frames = 0

        mgr = HTTPPasswordMgrWithDefaultRealm()
        mgr.add_password(None, snapshot_url, username, password)
        self._opener = build_opener(
            ProxyHandler({}),  # LAN IP cameras must connect directly, never via system proxy
            HTTPDigestAuthHandler(mgr),
            HTTPBasicAuthHandler(mgr),
        )

    def __repr__(self) -> str:
        return (
            f"HikvisionIsapiSnapshotSource(alias={self._camera_alias!r}, "
            f"url={self._redacted_url!r}, connected={self._connected})"
        )

    @property
    def lane_id(self) -> str:
        return self._lane_id

    @property
    def camera_alias(self) -> str:
        return self._camera_alias

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def read_frame(self) -> CapturedFrame | None:
        req = Request(self._url, method="GET")
        try:
            with self._opener.open(req, timeout=self._timeout) as resp:
                raw = resp.read()
        except (HTTPError, URLError, OSError) as exc:
            self._connected = False
            raise CameraDisconnectedError(
                f"Hikvision ISAPI snapshot failed ({self._redacted_url}): {exc}"
            ) from exc

        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            self._connected = False
            raise CameraDisconnectedError(
                f"Hikvision ISAPI returned undecodable image ({self._redacted_url})"
            )

        self._connected = True
        self._seq += 1
        cropped = self._capture_region.apply(frame) if self._capture_region else frame
        return CapturedFrame(
            image_bgr=cropped,
            captured_at_utc=self._clock().astimezone(timezone.utc),
            monotonic_s=float(self._monotonic()),
            lane_id=self._lane_id,
            camera_alias=self._camera_alias,
            sequence_id=self._seq,
        )

    def reconnect(self) -> bool:
        try:
            self.read_frame()
            return True
        except CameraDisconnectedError:
            return False

    def reset_buffer(self) -> None:
        # On-demand HTTP snapshot has no internal frame buffer to drain.
        return

    def close(self) -> None:
        self._connected = False


def create_hikvision_source(
    cfg: HikvisionConfig,
    *,
    lane_id: str = "lane-car-in",
    camera_alias: str = "camera-entry-car",
    capture_region: CaptureRegion | None = None,
) -> RtspLatestFrameSource | HikvisionIsapiSnapshotSource:
    """Instantiate the configured Hikvision RTSP or ISAPI `FrameSource`."""
    if not cfg.is_configured:
        raise CaptureError("Hikvision camera is not configured (set HIKVISION_HOST in .env)")
    if cfg.transport == "isapi":
        return HikvisionIsapiSnapshotSource(
            snapshot_url=cfg.build_isapi_url(),
            username=cfg.username,
            password=cfg.password,
            lane_id=lane_id,
            camera_alias=camera_alias,
            capture_region=capture_region,
            timeout_seconds=cfg.timeout_seconds,
        )
    return RtspLatestFrameSource(
        rtsp_url=cfg.build_rtsp_url(),
        lane_id=lane_id,
        camera_alias=camera_alias,
        capture_region=capture_region,
    )
