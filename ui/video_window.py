from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.video_processor import VideoFrameWorker
from .image_view import ImageView


class VideoProcessingWindow(QMainWindow):
    open_video_requested = Signal(str)
    frame_requested = Signal(int, int, str, int, str, int)
    export_requested = Signal(str, int, str, int, str, int)
    close_video_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("视频运动分割"))
        self.resize(1200, 760)
        self._frame_count = 0
        self._fps = 25.0
        self._current_frame = 0
        self._busy = False
        self._pending_frame: int | None = None
        self._closing = False
        self._exporting = False
        self._video_path: str | None = None

        self._setup_controls()
        self._setup_worker()

    def _setup_controls(self) -> None:
        central = QWidget(self)
        layout = QVBoxLayout(central)
        controls = QHBoxLayout()

        self.open_button = QPushButton(self.tr("打开视频"))
        self.open_button.clicked.connect(self._choose_video)
        controls.addWidget(self.open_button)

        self.save_button = QPushButton(self.tr("保存视频"))
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self._choose_export_path)
        controls.addWidget(self.save_button)

        self.play_button = QPushButton(self.tr("播放"))
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self._toggle_playback)
        controls.addWidget(self.play_button)

        self.previous_button = QPushButton(self.tr("上一帧"))
        self.previous_button.setEnabled(False)
        self.previous_button.clicked.connect(lambda: self._step_frame(-1))
        controls.addWidget(self.previous_button)
        self.next_button = QPushButton(self.tr("下一帧"))
        self.next_button.setEnabled(False)
        self.next_button.clicked.connect(lambda: self._step_frame(1))
        controls.addWidget(self.next_button)

        form = QFormLayout()
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(1, 600)
        self.interval_spin.setValue(1)
        self.interval_spin.setSuffix(self.tr(" 帧"))
        self.interval_spin.valueChanged.connect(self._refresh_current_frame)
        form.addRow(self.tr("帧差间隔"), self.interval_spin)

        self.display_combo = QComboBox()
        self.display_combo.addItem(self.tr("绝对差图"), "absolute")
        self.display_combo.addItem(self.tr("有符号差图"), "signed")
        self.display_combo.addItem(self.tr("二值差图"), "binary")
        self.display_combo.addItem(self.tr("形态学结果"), "morphology")
        self.display_combo.currentIndexChanged.connect(self._update_parameter_state)
        self.display_combo.currentIndexChanged.connect(self._refresh_current_frame)
        form.addRow(self.tr("结果显示"), self.display_combo)

        self.threshold_spin = QSpinBox()
        self.threshold_spin.setRange(0, 255)
        self.threshold_spin.setValue(25)
        self.threshold_spin.valueChanged.connect(self._refresh_current_frame)
        form.addRow(self.tr("二值阈值"), self.threshold_spin)

        self.morphology_combo = QComboBox()
        self.morphology_combo.addItem(self.tr("无"), "none")
        self.morphology_combo.addItem(self.tr("开操作"), "open")
        self.morphology_combo.addItem(self.tr("闭操作"), "close")
        self.morphology_combo.addItem(self.tr("开操作后闭操作"), "open_close")
        self.morphology_combo.currentIndexChanged.connect(self._refresh_current_frame)
        form.addRow(self.tr("形态学操作"), self.morphology_combo)

        self.kernel_spin = QSpinBox()
        self.kernel_spin.setRange(1, 31)
        self.kernel_spin.setSingleStep(2)
        self.kernel_spin.setValue(3)
        self.kernel_spin.valueChanged.connect(self._make_kernel_odd)
        self.kernel_spin.valueChanged.connect(self._refresh_current_frame)
        form.addRow(self.tr("结构元素尺寸"), self.kernel_spin)

        self.rate_combo = QComboBox()
        for label, rate in (
            ("0.25x", 0.25),
            ("0.5x", 0.5),
            ("1x", 1.0),
            ("1.5x", 1.5),
            ("2x", 2.0),
        ):
            self.rate_combo.addItem(label, rate)
        self.rate_combo.setCurrentIndex(2)
        self.rate_combo.currentIndexChanged.connect(self._update_timer_interval)
        form.addRow(self.tr("播放速率"), self.rate_combo)
        controls.addLayout(form, 1)

        self.status_label = QLabel(self.tr("请打开视频"))
        self.status_label.setMinimumWidth(180)
        self.status_label.setWordWrap(True)
        controls.addWidget(self.status_label, 1)
        layout.addLayout(controls)

        self.progress_slider = QSlider(Qt.Orientation.Horizontal)
        self.progress_slider.setRange(0, 0)
        self.progress_slider.setEnabled(False)
        self.progress_slider.setTracking(False)
        self.progress_slider.valueChanged.connect(self._seek_to_slider)
        layout.addWidget(self.progress_slider)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.original_view = ImageView()
        self.result_view = ImageView()
        self.original_view.set_partner(self.result_view)
        self.result_view.set_partner(self.original_view)
        splitter.addWidget(self._labeled_view(self.tr("原始视频"), self.original_view))
        splitter.addWidget(self._labeled_view(self.tr("处理结果"), self.result_view))
        splitter.setSizes([1, 1])
        layout.addWidget(splitter, 1)
        self.setCentralWidget(central)

        self.playback_timer = QTimer(self)
        self.playback_timer.timeout.connect(self._advance_playback)
        self._update_parameter_state()

    @staticmethod
    def _labeled_view(title: str, view: ImageView) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(QLabel(title))
        layout.addWidget(view, 1)
        return container

    def _setup_worker(self) -> None:
        self.worker_thread = QThread(self)
        self.worker = VideoFrameWorker()
        self.worker.moveToThread(self.worker_thread)
        self.open_video_requested.connect(self.worker.open_video)
        self.frame_requested.connect(self.worker.request_frame)
        self.export_requested.connect(self.worker.export_video)
        self.close_video_requested.connect(self.worker.close_video)
        self.worker.opened.connect(self._on_video_opened)
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.failed.connect(self._on_worker_error)
        self.worker.export_progress.connect(self._on_export_progress)
        self.worker.export_finished.connect(self._on_export_finished)
        self.worker.export_failed.connect(self._on_export_failed)
        self.worker.closed.connect(
            self.worker_thread.quit, Qt.ConnectionType.DirectConnection
        )
        self.worker_thread.finished.connect(self.worker.deleteLater)
        self.worker_thread.start()

    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("打开视频"),
            "",
            self.tr(
                "视频文件 (*.mp4 *.avi *.mov *.mkv *.webm *.m4v *.mpeg *.mpg);;所有文件 (*)"
            ),
        )
        if path:
            self._open_video(path)

    def _open_video(self, path: str) -> None:
        self._stop_playback()
        self._video_path = path
        self._frame_count = 0
        self._current_frame = 0
        self._pending_frame = None
        self._busy = False
        self.progress_slider.setRange(0, 0)
        self.progress_slider.setEnabled(False)
        self.play_button.setEnabled(False)
        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.original_view.clear_image()
        self.result_view.clear_image()
        self.open_button.setEnabled(False)
        self.status_label.setText(self.tr("正在打开视频…"))
        self.open_video_requested.emit(path)

    def _on_video_opened(self, frame_count: int, fps: float) -> None:
        self._frame_count = frame_count
        self._fps = fps
        self._current_frame = 0
        self.progress_slider.setRange(0, max(0, frame_count - 1))
        self.progress_slider.setEnabled(True)
        self.play_button.setEnabled(True)
        self.previous_button.setEnabled(True)
        self.next_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.open_button.setEnabled(True)
        self._request_frame(0)
        self._update_timer_interval()

    def _request_frame(self, frame_index: int) -> None:
        if self._closing:
            return
        maximum = max(0, self._frame_count - 1) if self._frame_count else frame_index
        frame_index = max(0, min(frame_index, maximum))
        self._current_frame = frame_index
        if self._busy:
            self._pending_frame = frame_index
            return

        self._busy = True
        self.frame_requested.emit(
            frame_index,
            self.interval_spin.value(),
            self.display_combo.currentData(),
            self.threshold_spin.value(),
            self.morphology_combo.currentData(),
            self.kernel_spin.value(),
        )

    def _on_frame_ready(self, original, result, frame_index: int) -> None:
        self._busy = False
        self._current_frame = frame_index
        self.progress_slider.blockSignals(True)
        self.progress_slider.setValue(frame_index)
        self.progress_slider.blockSignals(False)
        self.original_view.set_image(original, preserve_view=True)
        self.result_view.set_image(result, preserve_view=True)
        count_text = str(self._frame_count) if self._frame_count else "?"
        if not self._exporting:
            self.status_label.setText(
                self.tr("帧 %1 / %2 · %3 FPS")
                .replace("%1", str(frame_index + 1))
                .replace("%2", count_text)
                .replace("%3", f"{self._fps:g}")
            )
            if frame_index < self.interval_spin.value():
                self.status_label.setText(
                    self.tr("帧 %1 / %2 · 尚无间隔帧可供比较")
                    .replace("%1", str(frame_index + 1))
                    .replace("%2", count_text)
                )
        if self._pending_frame is not None:
            pending = self._pending_frame
            self._pending_frame = None
            self._request_frame(pending)

    def _on_worker_error(self, message: str) -> None:
        self._busy = False
        self._pending_frame = None
        self._stop_playback()
        self.open_button.setEnabled(True)
        if self._frame_count == 0:
            self._video_path = None
            self.progress_slider.setEnabled(False)
            self.play_button.setEnabled(False)
            self.previous_button.setEnabled(False)
            self.next_button.setEnabled(False)
            self.save_button.setEnabled(False)
        self.status_label.setText(message)
        if self._frame_count == 0:
            QMessageBox.warning(self, self.tr("视频处理"), message)

    def _toggle_playback(self) -> None:
        if self.playback_timer.isActive():
            self._stop_playback()
            return
        if self._frame_count and self._current_frame >= self._frame_count - 1:
            self._request_frame(0)
        self.play_button.setText(self.tr("暂停"))
        self._update_timer_interval()
        self.playback_timer.start()

    def _stop_playback(self) -> None:
        self.playback_timer.stop()
        self.play_button.setText(self.tr("播放"))

    def _advance_playback(self) -> None:
        if self._busy:
            return
        next_index = self._current_frame + 1
        if self._frame_count and next_index >= self._frame_count:
            self._stop_playback()
            return
        self._request_frame(next_index)

    def _step_frame(self, offset: int) -> None:
        self._stop_playback()
        self._request_frame(self._current_frame + offset)

    def _seek_to_slider(self) -> None:
        if not self.progress_slider.isEnabled():
            return
        self._stop_playback()
        self._request_frame(self.progress_slider.value())

    def _choose_export_path(self) -> None:
        if self._video_path is None or self._exporting:
            return
        source = Path(self._video_path)
        default_path = str(source.with_name(f"{source.stem}_processed.mp4"))
        output_path, _ = QFileDialog.getSaveFileName(
            self,
            self.tr("保存处理后的视频"),
            default_path,
            self.tr("视频文件 (*.mp4 *.avi)"),
        )
        if not output_path:
            return
        output = Path(output_path)
        if not output.suffix:
            output = output.with_suffix(".mp4")
        if output.suffix.lower() not in (".mp4", ".avi"):
            QMessageBox.warning(
                self, self.tr("视频处理"), self.tr("保存格式仅支持 MP4 或 AVI。")
            )
            return
        if os.path.normcase(str(source.resolve())) == os.path.normcase(
            str(output.resolve())
        ):
            QMessageBox.warning(
                self, self.tr("视频处理"), self.tr("输出视频不能覆盖源视频。")
            )
            return

        self._stop_playback()
        self._exporting = True
        self._set_export_controls_enabled(False)
        self.status_label.setText(self.tr("正在准备导出…"))
        self.export_requested.emit(
            str(output),
            self.interval_spin.value(),
            self.display_combo.currentData(),
            self.threshold_spin.value(),
            self.morphology_combo.currentData(),
            self.kernel_spin.value(),
        )

    def _set_export_controls_enabled(self, enabled: bool) -> None:
        self.open_button.setEnabled(enabled)
        self.save_button.setEnabled(enabled)
        self.play_button.setEnabled(enabled and self._frame_count > 0)
        self.previous_button.setEnabled(enabled and self._frame_count > 0)
        self.next_button.setEnabled(enabled and self._frame_count > 0)
        self.progress_slider.setEnabled(enabled and self._frame_count > 0)
        for control in (
            self.interval_spin,
            self.display_combo,
            self.threshold_spin,
            self.morphology_combo,
            self.kernel_spin,
            self.rate_combo,
        ):
            control.setEnabled(enabled)
        if enabled:
            self._update_parameter_state()

    def _on_export_progress(self, completed: int, total: int) -> None:
        self.status_label.setText(
            self.tr("正在保存视频：%1 / %2 帧")
            .replace("%1", str(completed))
            .replace("%2", str(total))
        )

    def _on_export_finished(self, output_path: str) -> None:
        self._exporting = False
        self._set_export_controls_enabled(True)
        self.status_label.setText(
            self.tr("视频已保存：%1").replace("%1", Path(output_path).name)
        )

    def _on_export_failed(self, message: str) -> None:
        self._exporting = False
        self._set_export_controls_enabled(True)
        self.status_label.setText(message)
        QMessageBox.warning(self, self.tr("视频处理"), message)

    def _refresh_current_frame(self, *_args) -> None:
        if self.progress_slider.isEnabled():
            self._request_frame(self._current_frame)

    def _update_parameter_state(self, *_args) -> None:
        binary_mode = self.display_combo.currentData() in ("binary", "morphology")
        self.threshold_spin.setEnabled(binary_mode)
        self.morphology_combo.setEnabled(self.display_combo.currentData() == "morphology")
        self.kernel_spin.setEnabled(self.display_combo.currentData() == "morphology")

    def _make_kernel_odd(self, value: int) -> None:
        if value % 2 == 0:
            self.kernel_spin.setValue(value + 1)

    def _update_timer_interval(self, *_args) -> None:
        rate = float(self.rate_combo.currentData())
        self.playback_timer.setInterval(max(1, round(1000 / (self._fps * rate))))

    def closeEvent(self, event) -> None:
        if self._exporting:
            QMessageBox.information(
                self,
                self.tr("视频处理"),
                self.tr("视频导出完成前无法关闭窗口。"),
            )
            event.ignore()
            return
        self._closing = True
        self._stop_playback()
        if self.worker_thread.isRunning():
            self.close_video_requested.emit()
            self.worker_thread.wait(3000)
        super().closeEvent(event)
