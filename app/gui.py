from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QThread, QUrl, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QFontDatabase,
    QImage,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.engine import (
    DEFAULT_OUTPUT_DIRECTORY,
    DEFAULT_MODEL,
    PROJECT_ROOT,
    ProcessingCancelled,
    ProcessingResult,
    ProcessingSettings,
    classify_source,
    process_media,
    resolve_output_root,
    resolve_scene,
    scene_notice,
    validate_input_file,
)


SCENE_OPTIONS = (
    ("自动识别", "auto"),
    ("池塘（保守估计）", "pond"),
    ("虹鳟", "trout"),
    ("其他场景", "other"),
)
MAX_IMAGE_FILES = 20
MAX_VIDEO_FILES = 5


def configure_fonts(app: QApplication) -> None:
    if QFontDatabase.families():
        return
    font_path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "msyh.ttc"
    if font_path.is_file():
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        families = QFontDatabase.applicationFontFamilies(font_id)
        if families:
            app.setFont(QFont(families[0], 10))


def bgr_to_qimage(image: np.ndarray) -> QImage:
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    height, width, channels = rgb.shape
    return QImage(
        rgb.data,
        width,
        height,
        channels * width,
        QImage.Format.Format_RGB888,
    ).copy()


def read_image_safely(path: Path) -> np.ndarray | None:
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


class SceneComboBox(QComboBox):
    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor("#53657a"))
        pen.setWidthF(1.8)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        center_x = self.width() - 13
        center_y = self.height() / 2
        painter.drawLine(QPointF(center_x - 4, center_y - 2), QPointF(center_x, center_y + 2))
        painter.drawLine(QPointF(center_x, center_y + 2), QPointF(center_x + 4, center_y - 2))


class ProcessingWorker(QThread):
    progress = Signal(int, str)
    preview = Signal(QImage)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        source: Path,
        scene_override: str,
        output_root: Path,
        settings: ProcessingSettings,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.source = source
        self.scene_override = scene_override
        self.output_root = output_root
        self.settings = settings

    def _on_progress(self, percent: int, image: np.ndarray | None, message: str) -> None:
        if image is not None:
            self.preview.emit(bgr_to_qimage(image))
        self.progress.emit(percent, message)

    def run(self) -> None:
        try:
            result = process_media(
                self.source,
                settings=self.settings,
                output_root=self.output_root,
                scene_override=self.scene_override,
                progress_callback=self._on_progress,
            )
            self.completed.emit(result)
        except Exception as error:
            self.failed.emit(str(error))


class BatchProcessingWorker(QThread):
    progress = Signal(int, str)
    preview = Signal(QImage)
    item_completed = Signal(object)
    batch_finished = Signal(object)

    def __init__(
        self,
        sources: list[Path],
        scene_override: str,
        output_root: Path,
        settings: ProcessingSettings,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.sources = [Path(source) for source in sources]
        self.scene_override = scene_override
        self.output_root = Path(output_root)
        self.settings = settings

    def _progress_callback(self, index: int):
        total = max(1, len(self.sources))
        source_name = self.sources[index].name

        def callback(percent: int, image: np.ndarray | None, message: str) -> None:
            if image is not None:
                self.preview.emit(bgr_to_qimage(image))
            bounded_percent = max(0, min(100, int(percent)))
            overall_percent = int((index * 100 + bounded_percent) / total)
            self.progress.emit(
                overall_percent,
                f"({index + 1}/{total}) {source_name}：{message}",
            )

        return callback

    def run(self) -> None:
        results: list[ProcessingResult] = []
        errors: list[dict[str, str]] = []
        cancelled = False
        try:
            for index, source in enumerate(self.sources):
                if self.isInterruptionRequested():
                    cancelled = True
                    break
                try:
                    result = process_media(
                        source,
                        settings=self.settings,
                        output_root=self.output_root,
                        scene_override=self.scene_override,
                        progress_callback=self._progress_callback(index),
                        cancel_check=self.isInterruptionRequested,
                    )
                    results.append(result)
                    self.item_completed.emit(result)
                except ProcessingCancelled:
                    cancelled = True
                    break
                except Exception as error:
                    errors.append({"source": str(source), "error": str(error)})
        finally:
            processed_count = len(results) + len(errors)
            if (
                not cancelled
                and self.isInterruptionRequested()
                and processed_count < len(self.sources)
            ):
                cancelled = True
            total = max(1, len(self.sources))
            final_percent = (
                int(len(results) * 100 / total)
                if cancelled
                else (100 if results else 0)
            )
            if cancelled:
                remaining = max(0, len(self.sources) - processed_count)
                summary = f"已取消处理：已完成 {len(results)} 个，未完成 {remaining} 个。"
            else:
                summary = f"批量处理结束：成功 {len(results)} 个，失败 {len(errors)} 个。"
            self.progress.emit(
                final_percent,
                summary,
            )
            self.batch_finished.emit(
                {
                    "results": results,
                    "errors": errors,
                    "output_root": self.output_root,
                    "cancelled": cancelled,
                }
            )


class StatCard(QFrame):
    def __init__(self, title: str, value: str = "—", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("statCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(3)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("statTitle")
        self.value_label = QLabel(value)
        self.value_label.setObjectName("statValue")
        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)

    def set_title(self, title: str) -> None:
        self.title_label.setText(title)

    def set_value(self, value: str) -> None:
        self.value_label.setText(value)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        app = QApplication.instance()
        if app is not None:
            configure_fonts(app)
        self.setWindowTitle("水产养殖鱼类检测与计数原型")
        self.setMinimumSize(1180, 760)
        self.resize(1280, 820)

        self.source_paths: list[Path] = []
        self.source_path: Path | None = None
        self.source_kind: str | None = None
        self.results: list[ProcessingResult] = []
        self.current_result: ProcessingResult | None = None
        self.worker: ProcessingWorker | BatchProcessingWorker | None = None
        self.batch_output_root: Path | None = None
        self.settings = ProcessingSettings()
        self.stat_cards: dict[str, StatCard] = {}

        self._build_ui()
        self._apply_stylesheet()
        self._set_result_controls(False)
        self.btn_start.setEnabled(False)

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(18, 16, 18, 16)
        root_layout.setSpacing(12)

        header = QFrame()
        header.setObjectName("header")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(22, 16, 22, 16)
        header_layout.setSpacing(16)
        title_column = QVBoxLayout()
        title_column.setSpacing(4)
        title = QLabel("水产养殖鱼类检测与计数原型")
        title.setObjectName("appTitle")
        subtitle = QLabel(
            "YOLOv8n 域适应 v1  ·  best_video_adapted.pt  ·  640 输入  ·  "
            "conf 0.25  ·  ByteTrack 两阶段"
        )
        subtitle.setObjectName("appSubtitle")
        title_column.addWidget(title)
        title_column.addWidget(subtitle)
        header_layout.addLayout(title_column, 1)
        badge = QLabel("课程设计原型")
        badge.setObjectName("badge")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_layout.addWidget(badge)
        root_layout.addWidget(header)

        self.notice_label = QLabel(
            "提示：池塘场景为保守估计/有限适用；稳定轨迹数不等于人工实测鱼数。"
        )
        self.notice_label.setObjectName("notice")
        self.notice_label.setWordWrap(True)
        root_layout.addWidget(self.notice_label)

        content = QHBoxLayout()
        content.setSpacing(14)
        content.addWidget(self._build_sidebar(), 0)
        content.addWidget(self._build_workspace(), 1)
        root_layout.addLayout(content, 1)

        self.status_label = QLabel("请选择图片或视频文件。")
        self.status_label.setObjectName("statusLabel")
        root_layout.addWidget(self.status_label)

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(310)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(4)

        layout.addWidget(self._section_label("输入文件"))
        self.btn_image = QPushButton("选择图片（可多选）")
        self.btn_image.setObjectName("secondaryButton")
        self.btn_video = QPushButton("选择视频（可多选）")
        self.btn_video.setObjectName("secondaryButton")
        self.btn_image.clicked.connect(lambda: self._select_file("image"))
        self.btn_video.clicked.connect(lambda: self._select_file("video"))
        layout.addWidget(self.btn_image)
        layout.addWidget(self.btn_video)

        self.file_label = QLabel("尚未选择文件")
        self.file_label.setObjectName("fileLabel")
        self.file_label.setWordWrap(True)
        layout.addWidget(self.file_label)

        layout.addSpacing(5)
        layout.addWidget(self._section_label("场景"))
        self.scene_combo = SceneComboBox()
        for text, value in SCENE_OPTIONS:
            self.scene_combo.addItem(text, value)
        self.scene_combo.setObjectName("combo")
        combo_palette = self.scene_combo.palette()
        combo_palette.setColor(QPalette.ColorRole.Text, QColor("#1f2937"))
        combo_palette.setColor(QPalette.ColorRole.ButtonText, QColor("#1f2937"))
        combo_palette.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
        combo_palette.setColor(QPalette.ColorRole.Window, QColor("#ffffff"))
        combo_palette.setColor(QPalette.ColorRole.Highlight, QColor("#dbeafe"))
        combo_palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#12263f"))
        self.scene_combo.setPalette(combo_palette)
        self.scene_combo.view().setPalette(combo_palette)
        self.scene_combo.currentIndexChanged.connect(self._scene_changed)
        layout.addWidget(self.scene_combo)

        output_row = QHBoxLayout()
        output_row.setSpacing(6)
        self.output_dir_edit = QLineEdit(DEFAULT_OUTPUT_DIRECTORY)
        self.output_dir_edit.setObjectName("pathEdit")
        self.output_dir_edit.setClearButtonEnabled(True)
        self.output_dir_edit.setToolTip(
            "输出目录；相对路径以原型所在目录为基准，默认 runs/gui。"
        )
        self.btn_output_dir = QPushButton("选择目录")
        self.btn_output_dir.setObjectName("secondaryButton")
        self.btn_output_dir.setToolTip("更改批量结果的输出根目录")
        self.btn_output_dir.clicked.connect(self._choose_output_dir)
        output_label = QLabel("输出目录")
        output_label.setObjectName("fileLabel")
        output_row.addWidget(output_label)
        output_row.addWidget(self.output_dir_edit, 1)
        output_row.addWidget(self.btn_output_dir)
        layout.addLayout(output_row)

        layout.addSpacing(5)
        layout.addWidget(self._section_label("处理控制"))
        self.btn_start = QPushButton("开始处理")
        self.btn_start.setObjectName("primaryButton")
        self.btn_start.clicked.connect(self._start_processing)
        self.btn_cancel = QPushButton("取消处理")
        self.btn_cancel.setObjectName("dangerButton")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_processing)
        self.btn_clear = QPushButton("清空")
        self.btn_clear.setObjectName("secondaryButton")
        self.btn_clear.clicked.connect(self._clear)
        control_row = QHBoxLayout()
        control_row.setSpacing(6)
        control_row.addWidget(self.btn_start, 1)
        control_row.addWidget(self.btn_cancel, 1)
        layout.addLayout(control_row)
        layout.addWidget(self.btn_clear)

        layout.addSpacing(5)
        layout.addWidget(self._section_label("导出结果"))
        self.btn_export_media = QPushButton("导出标注图/视频")
        self.btn_export_json = QPushButton("导出 JSON")
        self.btn_export_counts = QPushButton("导出计数 CSV")
        self.btn_export_tracks = QPushButton("导出轨迹 CSV")
        self.btn_export_curve = QPushButton("导出数量曲线")
        self.btn_open_dir = QPushButton("打开输出目录")
        self.export_buttons = (
            self.btn_export_media,
            self.btn_export_json,
            self.btn_export_counts,
            self.btn_export_tracks,
            self.btn_export_curve,
            self.btn_open_dir,
        )
        for button in self.export_buttons:
            button.setObjectName("secondaryButton")
        layout.addWidget(self.btn_export_media)
        export_grid = QGridLayout()
        export_grid.setHorizontalSpacing(8)
        export_grid.setVerticalSpacing(8)
        export_grid.addWidget(self.btn_export_json, 0, 0)
        export_grid.addWidget(self.btn_export_counts, 0, 1)
        export_grid.addWidget(self.btn_export_tracks, 1, 0)
        export_grid.addWidget(self.btn_export_curve, 1, 1)
        export_grid.addWidget(self.btn_open_dir, 2, 0, 1, 2)
        layout.addLayout(export_grid)
        self.btn_export_media.clicked.connect(lambda: self._export_artifact("media"))
        self.btn_export_json.clicked.connect(lambda: self._export_artifact("json"))
        self.btn_export_counts.clicked.connect(lambda: self._export_artifact("csv"))
        self.btn_export_tracks.clicked.connect(lambda: self._export_artifact("tracks_csv"))
        self.btn_export_curve.clicked.connect(lambda: self._export_artifact("count_curve"))
        self.btn_open_dir.clicked.connect(self._open_output_dir)

        layout.addStretch(1)
        return sidebar

    def _build_workspace(self) -> QFrame:
        workspace = QFrame()
        workspace.setObjectName("workspace")
        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        self.preview_label = QLabel("选择图片或视频后点击“开始处理”")
        self.preview_label.setObjectName("preview")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumHeight(300)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.preview_label, 1)

        stats_grid = QGridLayout()
        stats_grid.setHorizontalSpacing(10)
        stats_grid.setVerticalSpacing(10)
        definitions = (
            ("count", "检测 / 稳定数量"),
            ("raw_tracks", "原始轨迹"),
            ("stable_tracks", "稳定轨迹总数"),
            ("peak", "峰值稳定数"),
            ("elapsed", "处理耗时"),
            ("fps", "处理 FPS"),
        )
        for index, (key, title) in enumerate(definitions):
            card = StatCard(title)
            self.stat_cards[key] = card
            stats_grid.addWidget(card, index // 3, index % 3)
        layout.addLayout(stats_grid)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        layout.addWidget(self.progress_bar)
        return workspace

    def _section_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("sectionLabel")
        return label

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget#root {
                background: #eef2f7;
                color: #1f2937;
                font-family: "Microsoft YaHei UI", "Microsoft YaHei", Arial;
                font-size: 10pt;
            }
            QFrame#header {
                background: #112a46;
                border-radius: 14px;
            }
            QLabel#appTitle {
                color: #ffffff;
                font-size: 20pt;
                font-weight: 700;
            }
            QLabel#appSubtitle {
                color: #c8d7e8;
                font-size: 9.5pt;
            }
            QLabel#badge {
                background: #1b8f76;
                color: white;
                border-radius: 12px;
                padding: 6px 12px;
                font-weight: 600;
            }
            QLabel#notice {
                background: #fff7e6;
                color: #8a4b08;
                border: 1px solid #f3d19c;
                border-radius: 8px;
                padding: 9px 12px;
            }
            QFrame#sidebar, QFrame#workspace {
                background: #ffffff;
                border: 1px solid #dce4ee;
                border-radius: 12px;
            }
            QLabel#sectionLabel {
                color: #53657a;
                font-size: 9pt;
                font-weight: 700;
                padding-top: 4px;
            }
            QLabel#fileLabel, QLabel#statusLabel {
                color: #5b6b7d;
                font-size: 9pt;
            }
            QPushButton {
                min-height: 26px;
                border-radius: 7px;
                padding: 3px 8px;
                font-weight: 600;
            }
            QPushButton#primaryButton {
                background: #0f766e;
                color: white;
                border: 1px solid #0f766e;
            }
            QPushButton#primaryButton:hover {
                background: #0d625b;
            }
            QPushButton#secondaryButton {
                background: #f7f9fc;
                color: #25384e;
                border: 1px solid #cfd9e6;
            }
            QPushButton#secondaryButton:hover {
                background: #eaf2fb;
                border-color: #8fb2d6;
            }
            QPushButton#dangerButton {
                background: #fff1f2;
                color: #b91c1c;
                border: 1px solid #fecaca;
            }
            QPushButton#dangerButton:hover {
                background: #ffe4e6;
                border-color: #fda4af;
            }
            QPushButton:disabled {
                background: #edf1f5;
                color: #a8b3c1;
                border-color: #dfe5ec;
            }
            QPushButton#primaryButton:disabled,
            QPushButton#secondaryButton:disabled,
            QPushButton#dangerButton:disabled {
                background: #edf1f5;
                color: #a8b3c1;
                border-color: #dfe5ec;
            }
            QComboBox#combo {
                color: #1f2937;
                background-color: #ffffff;
                min-height: 28px;
                padding: 3px 28px 3px 8px;
                border: 1px solid #cfd9e6;
                border-radius: 7px;
            }
            QComboBox#combo::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 26px;
                border: none;
                border-left: 1px solid #dce4ee;
                background: #f7f9fc;
                border-top-right-radius: 6px;
                border-bottom-right-radius: 6px;
            }
            QComboBox#combo::down-arrow {
                image: none;
            }
            QComboBox#combo QAbstractItemView {
                color: #1f2937;
                background-color: #ffffff;
                border: 1px solid #cfd9e6;
                selection-background-color: #dbeafe;
                selection-color: #12263f;
                outline: 0;
                padding: 4px;
            }
            QLineEdit#pathEdit {
                color: #1f2937;
                background-color: #ffffff;
                min-height: 26px;
                padding: 3px 8px;
                border: 1px solid #cfd9e6;
                border-radius: 7px;
                selection-background-color: #dbeafe;
                selection-color: #12263f;
            }
            QLineEdit#pathEdit:disabled {
                color: #8a96a6;
                background-color: #edf1f5;
                border-color: #dfe5ec;
            }
            QLabel#preview {
                background: #0b1220;
                color: #aebdce;
                border: 1px solid #25364b;
                border-radius: 10px;
                padding: 10px;
                font-size: 11pt;
            }
            QFrame#statCard {
                background: #f7f9fc;
                border: 1px solid #dce4ee;
                border-radius: 8px;
            }
            QLabel#statTitle {
                color: #6b7b8e;
                font-size: 8.5pt;
            }
            QLabel#statValue {
                color: #12263f;
                font-size: 15pt;
                font-weight: 700;
            }
            QProgressBar {
                border: 1px solid #cfd9e6;
                border-radius: 6px;
                text-align: center;
                background: #f4f7fa;
                min-height: 18px;
            }
            QProgressBar::chunk {
                background: #1b8f76;
                border-radius: 5px;
            }
            """
        )

    def _set_result_controls(self, enabled: bool) -> None:
        for button in self.export_buttons:
            button.setEnabled(enabled)
        if not enabled:
            self.btn_export_tracks.setEnabled(False)
            self.btn_export_curve.setEnabled(False)
        else:
            is_video = self.current_result is not None and self.current_result.kind == "video"
            self.btn_export_tracks.setEnabled(is_video)
            self.btn_export_curve.setEnabled(is_video)

    def _set_busy(self, busy: bool) -> None:
        self.btn_image.setEnabled(not busy)
        self.btn_video.setEnabled(not busy)
        self.btn_start.setEnabled(not busy and bool(self.source_paths))
        self.btn_cancel.setEnabled(busy)
        self.btn_clear.setEnabled(not busy)
        self.scene_combo.setEnabled(not busy)
        self.output_dir_edit.setEnabled(not busy)
        self.btn_output_dir.setEnabled(not busy)
        if busy:
            self._set_result_controls(False)

    def _scene_changed(self, _index: int) -> None:
        if not self.source_paths:
            return
        scene = resolve_scene(self.source_paths[0], self.scene_combo.currentData())
        self.notice_label.setText(f"提示：{scene_notice(scene)}")

    def _select_file(self, expected_kind: str) -> None:
        if expected_kind == "image":
            file_filter = "图片文件 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)"
            title = "选择鱼类图片（可多选，最多 20 张）"
            limit = MAX_IMAGE_FILES
            limit_text = "张图片"
        else:
            file_filter = "视频文件 (*.mp4 *.avi *.mov *.mkv *.webm *.m4v)"
            title = "选择鱼类视频（可多选，最多 5 份）"
            limit = MAX_VIDEO_FILES
            limit_text = "份视频"
        values, _ = QFileDialog.getOpenFileNames(
            self,
            title,
            str(PROJECT_ROOT / "data" if (PROJECT_ROOT / "data").is_dir() else PROJECT_ROOT),
            file_filter,
        )
        if not values:
            return
        if len(values) > limit:
            self._show_error(f"一次最多选择 {limit} {limit_text}，当前选择了 {len(values)} 个文件。")
            return
        try:
            paths: list[Path] = []
            for value in values:
                path = Path(value)
                kind = validate_input_file(path)
                if kind != expected_kind:
                    raise ValueError(f"所选文件类型与按钮不匹配：{path.name}")
                paths.append(path)
        except Exception as error:
            self._show_error(str(error))
            return
        self._set_sources(paths, expected_kind)

    def _set_source(self, path: Path, kind: str) -> None:
        self._set_sources([path], kind)

    def _set_sources(self, paths: list[Path], kind: str) -> None:
        if not paths:
            return
        self.source_paths = [Path(path) for path in paths]
        self.source_path = self.source_paths[0]
        self.source_kind = kind
        self.results = []
        self.current_result = None
        self.batch_output_root = None
        self.progress_bar.setValue(0)
        self._set_result_controls(False)
        scene = resolve_scene(self.source_path, self.scene_combo.currentData())
        kind_text = "图片" if kind == "image" else "视频"
        total_kb = sum(path.stat().st_size for path in self.source_paths) / 1024
        if len(self.source_paths) == 1:
            summary = f"{self.source_path.name}\n{kind_text} · {total_kb:.1f} KB"
            status_text = f"已选择{kind_text}：{self.source_path.name}，点击“开始处理”。"
        else:
            unit = "张图片" if kind == "image" else "份视频"
            summary = (
                f"已选择 {len(self.source_paths)} {unit}\n"
                f"{self.source_path.name} 等 · {total_kb:.1f} KB"
            )
            status_text = f"已选择 {len(self.source_paths)} {unit}，点击“开始处理”。"
        self.file_label.setText(summary)
        self.file_label.setToolTip("\n".join(str(path) for path in self.source_paths))
        self.notice_label.setText(f"提示：{scene_notice(scene)}")
        self._reset_stats()
        self._show_source_preview(self.source_path, kind)
        self.status_label.setText(status_text)
        self.status_label.setToolTip("")
        self.btn_start.setEnabled(True)

    def _configured_output_root(self) -> Path:
        root = resolve_output_root(self.output_dir_edit.text())
        if root.exists() and not root.is_dir():
            raise ValueError(f"输出路径不是文件夹：{root}")
        return root

    def _choose_output_dir(self) -> None:
        try:
            start = self._configured_output_root()
        except Exception:
            start = PROJECT_ROOT
        if not start.exists():
            start = start.parent if start.parent.exists() else PROJECT_ROOT
        directory = QFileDialog.getExistingDirectory(
            self,
            "选择输出目录",
            str(start),
        )
        if directory:
            self.output_dir_edit.setText(str(Path(directory).resolve()))

    def _show_source_preview(self, path: Path, kind: str) -> None:
        try:
            if kind == "image":
                image = read_image_safely(path)
            else:
                capture = cv2.VideoCapture(str(path))
                okay, image = capture.read()
                capture.release()
                if not okay:
                    image = None
            if image is not None:
                self.set_preview_image(bgr_to_qimage(image))
        except Exception:
            pass

    def set_preview_image(self, image: QImage) -> None:
        pixmap = QPixmap.fromImage(image)
        if pixmap.isNull():
            return
        self.preview_label.setPixmap(
            pixmap.scaled(
                self.preview_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _reset_stats(self) -> None:
        self.stat_cards["count"].set_title("检测 / 稳定数量")
        for card in self.stat_cards.values():
            card.set_value("—")
        self.progress_bar.setValue(0)

    def _start_processing(self) -> None:
        if not self.source_paths:
            self._show_error("请先选择图片或视频文件。")
            return
        if self.worker is not None and self.worker.isRunning():
            return
        try:
            output_root = self._configured_output_root()
        except Exception as error:
            self._show_error(str(error))
            return
        self.results = []
        self.current_result = None
        self.batch_output_root = output_root
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"正在准备批量处理，共 {len(self.source_paths)} 个文件…")
        self.worker = BatchProcessingWorker(
            list(self.source_paths),
            str(self.scene_combo.currentData()),
            output_root,
            self.settings,
            self,
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.preview.connect(self.set_preview_image)
        self.worker.item_completed.connect(self._on_item_completed)
        self.worker.batch_finished.connect(self._on_batch_finished)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()

    def _on_progress(self, percent: int, message: str) -> None:
        self.progress_bar.setValue(percent)
        self.status_label.setText(message)

    def _cancel_processing(self) -> None:
        if self.worker is None or not self.worker.isRunning():
            return
        self.worker.requestInterruption()
        self.btn_cancel.setEnabled(False)
        self.status_label.setText("正在取消当前处理，等待当前帧结束…")

    def _apply_result_display(self, result: ProcessingResult) -> None:
        self.current_result = result
        self.notice_label.setText(f"提示：{result.scene_notice}")
        preview = result.artifacts.get("preview_image")
        if preview and preview.is_file():
            image = read_image_safely(preview)
            if image is not None:
                self.set_preview_image(bgr_to_qimage(image))
        if result.kind == "image":
            self.stat_cards["count"].set_title("检测数量")
            self.stat_cards["peak"].set_title("峰值稳定数")
            values = {
                "count": str(result.count),
                "raw_tracks": "—",
                "stable_tracks": "—",
                "peak": "—",
            }
        else:
            self.stat_cards["count"].set_title("峰值稳定数量")
            self.stat_cards["peak"].set_title("末帧稳定")
            values = {
                "count": str(result.count),
                "raw_tracks": str(result.raw_unique_tracks),
                "stable_tracks": str(result.stable_unique_tracks),
                "peak": str(result.last_stable_count),
            }
        values["elapsed"] = f"{result.elapsed_seconds:.2f} s"
        values["fps"] = f"{result.fps:.1f}"
        for key, value in values.items():
            self.stat_cards[key].set_value(value)
        self.status_label.setToolTip(str(result.output_dir))

    def _on_completed(self, result: ProcessingResult) -> None:
        self.results = [result]
        self._apply_result_display(result)
        self.progress_bar.setValue(100)
        self._set_busy(False)
        self._set_result_controls(True)
        self.status_label.setText("处理完成：已生成结果文件，可点击“打开输出目录”查看。")

    def _on_item_completed(self, result: ProcessingResult) -> None:
        self.results.append(result)
        self._apply_result_display(result)
        total = len(self.source_paths)
        self.status_label.setText(
            f"批量处理进行中：已完成 {len(self.results)}/{total} 个文件。"
        )

    def _on_batch_finished(self, payload: dict[str, object]) -> None:
        results = list(payload.get("results", []))
        errors = list(payload.get("errors", []))
        cancelled = bool(payload.get("cancelled", False))
        output_value = payload.get("output_root")
        self.results = results
        self.batch_output_root = (
            Path(output_value) if output_value is not None else self.batch_output_root
        )
        if results:
            self._apply_result_display(results[-1])
            if cancelled:
                total = max(1, len(self.source_paths))
                self.progress_bar.setValue(int(len(results) * 100 / total))
            else:
                self.progress_bar.setValue(100)
        else:
            self.current_result = None
            self.progress_bar.setValue(0)
        self._set_busy(False)
        self._set_result_controls(bool(results))

        if cancelled:
            if results:
                self.status_label.setText(
                    f"已取消处理：保留已完成 {len(results)} 个结果，其余任务未处理。"
                )
            else:
                self.status_label.setText("已取消处理：未生成结果。")
            root_text = str(self.batch_output_root) if self.batch_output_root else ""
            self.status_label.setToolTip(root_text)
            return

        if errors:
            details = "\n".join(
                f"- {Path(str(item.get('source', '未知文件'))).name}：{item.get('error', '未知错误')}"
                for item in errors
                if isinstance(item, dict)
            )
            if results:
                message = f"部分文件处理失败：\n{details}"
                self.status_label.setText(
                    f"批量处理完成：成功 {len(results)} 个，失败 {len(errors)} 个。"
                )
            else:
                message = f"文件处理失败：\n{details}"
                self.status_label.setText(f"批量处理失败：{len(errors)} 个文件均未成功。")
            self.status_label.setToolTip(details)
            self._show_error(message)
            return

        root_text = str(self.batch_output_root) if self.batch_output_root else ""
        if len(results) == 1:
            self.status_label.setText(
                f"处理完成：结果已保存到 {results[0].output_dir}，可点击“打开输出目录”查看。"
            )
        else:
            self.status_label.setText(
                f"批量处理完成：共 {len(results)} 个文件，结果已保存到 {root_text}。"
            )

    def _on_failed(self, message: str) -> None:
        self._set_busy(False)
        if self.current_result is None:
            self._set_result_controls(False)
        else:
            self._set_result_controls(True)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"处理失败：{message}")
        self._show_error(message)

    def _on_worker_finished(self) -> None:
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None

    def _clear(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        self.source_paths = []
        self.source_path = None
        self.source_kind = None
        self.results = []
        self.current_result = None
        self.batch_output_root = None
        self.file_label.setText("尚未选择文件")
        self.file_label.setToolTip("")
        self.preview_label.clear()
        self.preview_label.setText("选择图片或视频后点击“开始处理”")
        self.notice_label.setText(
            "提示：池塘场景为保守估计/有限适用；稳定轨迹数不等于人工实测鱼数。"
        )
        self.status_label.setText("请选择图片或视频文件。")
        self.status_label.setToolTip("")
        self.btn_start.setEnabled(False)
        self._reset_stats()
        self._set_result_controls(False)

    def _export_artifact(self, kind: str) -> None:
        result = self.current_result
        if result is None:
            return
        mapping = {
            "media": (
                "annotated",
                "导出标注结果",
                "视频文件 (*.mp4)" if result.kind == "video" else "图片文件 (*.jpg *.jpeg *.png)",
            ),
            "json": (
                "summary_json" if result.kind == "video" else "summary_json",
                "导出 JSON 结果",
                "JSON 文件 (*.json)",
            ),
            "csv": ("counts_csv", "导出计数 CSV", "CSV 文件 (*.csv)"),
            "tracks_csv": ("tracks_csv", "导出轨迹 CSV", "CSV 文件 (*.csv)"),
            "count_curve": ("count_curve", "导出数量曲线", "PNG 图片 (*.png)"),
        }
        key, title, file_filter = mapping[kind]
        source = result.artifacts.get(key)
        if source is None or not source.is_file():
            self._show_error("当前结果没有可导出的该项目。")
            return
        destination, _ = QFileDialog.getSaveFileName(
            self,
            title,
            str(Path.home() / source.name),
            file_filter,
        )
        if not destination:
            return
        try:
            shutil.copy2(source, destination)
        except Exception as error:
            self._show_error(f"导出失败：{error}")
            return
        self.status_label.setText(f"已导出：{destination}")

    def _open_output_dir(self) -> None:
        if self.current_result is None:
            return
        target = (
            self.batch_output_root
            if len(self.results) > 1 and self.batch_output_root is not None
            else self.current_result.output_dir
        )
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _show_error(self, message: str) -> None:
        QMessageBox.warning(self, "无法完成操作", message)

    def closeEvent(self, event) -> None:
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(
                self,
                "处理中",
                "当前任务正在运行，请先点击“取消处理”，等待任务结束并清理后再关闭窗口。",
            )
            event.ignore()
            return
        event.accept()


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    configure_fonts(app)
    window = MainWindow()
    window.show()
    return app.exec()
