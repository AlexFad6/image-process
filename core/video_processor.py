from __future__ import annotations

from collections import OrderedDict

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal, Slot


def process_frame_difference(
    current: np.ndarray,
    previous: np.ndarray | None,
    display_mode: str,
    threshold: int,
    morphology: str,
    kernel_size: int,
) -> np.ndarray:
    """Create a displayable frame-difference image."""
    if previous is None:
        return np.zeros(current.shape[:2], dtype=np.uint8)

    current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    signed_difference = current_gray.astype(np.int16) - previous_gray.astype(np.int16)
    absolute_difference = np.abs(signed_difference).astype(np.uint8)

    if display_mode == "absolute":
        return absolute_difference
    if display_mode == "signed":
        return np.clip(signed_difference + 128, 0, 255).astype(np.uint8)

    _, mask = cv2.threshold(absolute_difference, threshold, 255, cv2.THRESH_BINARY)
    if display_mode == "morphology":
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (kernel_size, kernel_size)
        )
        if morphology == "open":
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        elif morphology == "close":
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        elif morphology == "open_close":
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


class VideoFrameWorker(QObject):
    opened = Signal(int, float)
    frame_ready = Signal(object, object, int)
    failed = Signal(str)
    closed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._capture: cv2.VideoCapture | None = None
        self._reference_capture: cv2.VideoCapture | None = None
        self._video_path: str | None = None
        self._next_index = 0
        self._frame_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_bytes = 0
        self._cache_limit = 64 * 1024 * 1024

    @Slot(str)
    def open_video(self, path: str) -> None:
        self._release_captures()
        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            capture.release()
            self.failed.emit("无法打开视频，请确认文件编码受当前解码器支持。")
            return

        self._capture = capture
        self._video_path = path
        self._next_index = 0
        self._clear_cache()
        frame_count = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0
        self.opened.emit(frame_count, fps)

    @Slot(int, int, str, int, str, int)
    def request_frame(
        self,
        frame_index: int,
        interval: int,
        display_mode: str,
        threshold: int,
        morphology: str,
        kernel_size: int,
    ) -> None:
        if self._capture is None:
            self.failed.emit("请先打开视频。")
            return
        try:
            current = self._read_frame(frame_index)
            previous = (
                self._get_frame(frame_index - interval)
                if frame_index >= interval
                else None
            )
            result = process_frame_difference(
                current, previous, display_mode, threshold, morphology, kernel_size
            )
            self.frame_ready.emit(current, result, frame_index)
        except (cv2.error, OSError, ValueError) as error:
            self.failed.emit(f"视频帧处理失败：{error}")

    def _read_frame(self, frame_index: int) -> np.ndarray:
        assert self._capture is not None
        if frame_index in self._frame_cache:
            return self._frame_cache[frame_index]
        if frame_index != self._next_index:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = self._capture.read()
        if not success or frame is None:
            raise ValueError(f"无法读取第 {frame_index + 1} 帧。")
        self._next_index = frame_index + 1
        self._cache_frame(frame_index, frame)
        return frame

    def _get_frame(self, frame_index: int) -> np.ndarray:
        if frame_index in self._frame_cache:
            return self._frame_cache[frame_index]
        if self._video_path is None:
            raise ValueError("视频尚未打开。")
        if self._reference_capture is None:
            self._reference_capture = cv2.VideoCapture(self._video_path)
        if not self._reference_capture.isOpened():
            raise ValueError("无法读取帧差参考帧。")
        self._reference_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = self._reference_capture.read()
        if not success or frame is None:
            raise ValueError(f"无法读取参考帧 {frame_index + 1}。")
        return frame

    def _cache_frame(self, frame_index: int, frame: np.ndarray) -> None:
        self._frame_cache[frame_index] = frame
        self._cache_bytes += frame.nbytes
        while self._cache_bytes > self._cache_limit and len(self._frame_cache) > 1:
            _, discarded = self._frame_cache.popitem(last=False)
            self._cache_bytes -= discarded.nbytes

    def _clear_cache(self) -> None:
        self._frame_cache.clear()
        self._cache_bytes = 0

    @Slot()
    def close_video(self) -> None:
        self._release_captures()
        self.closed.emit()

    def _release_captures(self) -> None:
        for capture in (self._capture, self._reference_capture):
            if capture is not None:
                capture.release()
        self._capture = None
        self._reference_capture = None
        self._video_path = None
        self._next_index = 0
        self._clear_cache()
