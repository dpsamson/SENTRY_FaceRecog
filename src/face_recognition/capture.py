"""Timestamped, task-bound frame capture abstractions (Phase 7).

Provides:
- `FrameSource` protocol with bounded buffering and explicit reconnect/reset
- `SyntheticFrameSource` for deterministic tests and synthetic demos (supports
  scripted disconnects, reconnects, and dropped-frame tracking)
- `OpenCVCaptureSource` for separately approved local video/webcam/IP sources

Capture time is recorded in UTC (`captured_at_utc`) while local durations and
budgets use a monotonic clock (`monotonic_s`). Raw image arrays are hidden from
`repr` so frames never leak into logs.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
from typing import Any, Callable, Mapping, Protocol, Sequence

import cv2
import numpy as np


class CaptureError(RuntimeError):
    """Base error for camera/frame capture failures."""


class CameraDisconnectedError(CaptureError):
    """Raised when a camera/stream disconnects mid-task."""


@dataclass(frozen=True)
class CaptureRegion:
    """Configured pixel ROI (x, y, width, height) for a lane camera."""

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.x < 0 or self.y < 0 or self.width <= 0 or self.height <= 0:
            raise ValueError("CaptureRegion requires x>=0, y>=0, width>0, height>0")

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        x1 = min(w, self.x + self.width)
        y1 = min(h, self.y + self.height)
        if self.x >= w or self.y >= h or x1 <= self.x or y1 <= self.y:
            raise CaptureError("CaptureRegion falls outside frame bounds")
        return frame_bgr[self.y : y1, self.x : x1].copy()

    @classmethod
    def from_config(cls, raw: Any) -> "CaptureRegion | None":
        if raw is None:
            return None
        if isinstance(raw, Mapping):
            return cls(
                x=int(raw["x"]),
                y=int(raw["y"]),
                width=int(raw["width"]),
                height=int(raw["height"]),
            )
        if isinstance(raw, Sequence) and len(raw) == 4:
            return cls(x=int(raw[0]), y=int(raw[1]), width=int(raw[2]), height=int(raw[3]))
        raise ValueError("capture_region must be null, [x, y, w, h], or {x, y, width, height}")


@dataclass(frozen=True)
class CameraConfig:
    """Safe camera metadata loaded from `configs/cameras.yaml` (no real stream URLs)."""

    alias: str
    lane_id: str
    capture_region: CaptureRegion | None = None
    max_buffer_frames: int = 8


def load_cameras_config(config: Mapping[str, Any]) -> dict[str, CameraConfig]:
    """Parse `cameras:` section into a `lane_id -> CameraConfig` mapping."""
    cameras_section = config.get("cameras")
    if not isinstance(cameras_section, Mapping):
        return {}
    by_lane: dict[str, CameraConfig] = {}
    for _name, entry in cameras_section.items():
        if not isinstance(entry, Mapping):
            continue
        lane_id = str(entry.get("lane_id", "")).strip()
        alias = str(entry.get("alias", "")).strip()
        if not lane_id or not alias:
            continue
        by_lane[lane_id] = CameraConfig(
            alias=alias,
            lane_id=lane_id,
            capture_region=CaptureRegion.from_config(entry.get("capture_region")),
            max_buffer_frames=max(1, int(entry.get("max_buffer_frames", 8))),
        )
    return by_lane


@dataclass(frozen=True)
class CapturedFrame:
    """One timestamped BGR frame. Raw pixels are excluded from `repr`."""

    image_bgr: np.ndarray = field(repr=False)
    captured_at_utc: datetime
    monotonic_s: float
    lane_id: str
    camera_alias: str
    sequence_id: int


class FrameSource(Protocol):
    """Port for lane-bound timestamped frame capture."""

    @property
    def lane_id(self) -> str: ...

    @property
    def camera_alias(self) -> str: ...

    @property
    def connected(self) -> bool: ...

    @property
    def dropped_frames(self) -> int: ...

    def read_frame(self) -> CapturedFrame | None: ...

    def reconnect(self) -> bool: ...

    def reset_buffer(self) -> None: ...


class SyntheticFrameSource:
    """Injectable synthetic frame source with bounded ring buffer and fault injection.

    Queue items may be:
    - a BGR `np.ndarray` frame
    - the string `"disconnect"` to simulate a transport drop
    - `None` to indicate end-of-stream / no frame available
    """

    def __init__(
        self,
        *,
        lane_id: str,
        camera_alias: str,
        items: Sequence[np.ndarray | str | None] = (),
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        monotonic: Callable[[], float] = time.monotonic,
        max_buffer_frames: int = 8,
        reconnect_succeeds: bool = True,
        capture_region: CaptureRegion | None = None,
    ):
        if max_buffer_frames < 1:
            raise ValueError("max_buffer_frames must be >= 1")
        self._lane_id = lane_id
        self._camera_alias = camera_alias
        self._clock = clock
        self._monotonic = monotonic
        self._max_buffer_frames = max_buffer_frames
        self._reconnect_succeeds = reconnect_succeeds
        self._capture_region = capture_region
        self._connected = True
        self._seq = 0
        self._dropped_frames = 0
        self._reconnect_count = 0
        self._source_queue: deque[np.ndarray | str | None] = deque(items)
        self._buffer: deque[CapturedFrame] = deque(maxlen=max_buffer_frames)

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

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    def push_item(self, item: np.ndarray | str | None) -> None:
        self._source_queue.append(item)

    def buffer_frame(self, frame_bgr: np.ndarray) -> None:
        """Push a frame into the bounded buffer, dropping the oldest if full."""
        if len(self._buffer) >= self._max_buffer_frames:
            self._dropped_frames += 1
        self._seq += 1
        cropped = self._capture_region.apply(frame_bgr) if self._capture_region else frame_bgr
        self._buffer.append(
            CapturedFrame(
                image_bgr=cropped,
                captured_at_utc=self._clock().astimezone(timezone.utc),
                monotonic_s=float(self._monotonic()),
                lane_id=self._lane_id,
                camera_alias=self._camera_alias,
                sequence_id=self._seq,
            )
        )

    def read_frame(self) -> CapturedFrame | None:
        if not self._connected:
            raise CameraDisconnectedError(f"Camera {self._camera_alias} is disconnected")
        if self._buffer:
            return self._buffer.popleft()
        if not self._source_queue:
            return None
        nxt = self._source_queue.popleft()
        if isinstance(nxt, str) and nxt == "disconnect":
            self._connected = False
            self._buffer.clear()
            raise CameraDisconnectedError(f"Camera {self._camera_alias} disconnected")
        if nxt is None:
            return None
        self._seq += 1
        cropped = self._capture_region.apply(nxt) if self._capture_region else nxt
        return CapturedFrame(
            image_bgr=cropped,
            captured_at_utc=self._clock().astimezone(timezone.utc),
            monotonic_s=float(self._monotonic()),
            lane_id=self._lane_id,
            camera_alias=self._camera_alias,
            sequence_id=self._seq,
        )

    def reconnect(self) -> bool:
        self._buffer.clear()
        if not self._reconnect_succeeds:
            self._connected = False
            return False
        self._connected = True
        self._reconnect_count += 1
        return True

    def reset_buffer(self) -> None:
        """Clear any buffered frames so stale subjects never cross tasks or lanes."""
        self._buffer.clear()


class OpenCVCaptureSource:
    """Separately approved local video/webcam/IP frame source via OpenCV."""

    def __init__(
        self,
        *,
        source: int | str,
        lane_id: str,
        camera_alias: str,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        monotonic: Callable[[], float] = time.monotonic,
        capture_region: CaptureRegion | None = None,
    ):
        self._source = source
        self._lane_id = lane_id
        self._camera_alias = camera_alias
        self._clock = clock
        self._monotonic = monotonic
        self._capture_region = capture_region
        self._cap = cv2.VideoCapture(source)
        self._connected = bool(self._cap.isOpened())
        self._seq = 0
        self._dropped_frames = 0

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
        if not self._connected or not self._cap.isOpened():
            self._connected = False
            raise CameraDisconnectedError(f"Camera {self._camera_alias} is not open")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._connected = False
            raise CameraDisconnectedError(f"Camera {self._camera_alias} frame read failed")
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
        self.close()
        self._cap = cv2.VideoCapture(self._source)
        self._connected = bool(self._cap.isOpened())
        return self._connected

    def reset_buffer(self) -> None:
        # Drain up to a few buffered frames from OpenCV's internal grab queue.
        if self._connected and self._cap.isOpened():
            for _ in range(2):
                if self._cap.grab():
                    self._dropped_frames += 1

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._connected = False
