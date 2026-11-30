"""HAP → TIFF window (PySide6)."""

from __future__ import annotations

import os
import threading

from PySide6.QtCore import QObject, QSettings, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .exporter import ClipInfo, Progress, export_tiffs, inspect
from .theme import LABEL_STYLES, STATUS, apply_theme


def _size(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def _clock(seconds: float) -> str:
    seconds = int(round(seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class ExportWorker(QObject):
    progress = Signal(object)
    finished = Signal(str, int, bool)
    failed = Signal(str)

    def __init__(self, path, out_dir, subfolder, compression, keep_alpha):
        super().__init__()
        self.args = (path, out_dir)
        self.kwargs = dict(subfolder=subfolder, compression=compression, keep_alpha=keep_alpha)
        self.cancel = threading.Event()

    def run(self):
        try:
            folder, n = export_tiffs(
                *self.args, **self.kwargs, on_progress=self.progress.emit, cancel=self.cancel
            )
            self.finished.emit(folder, n, self.cancel.is_set())
        except OSError as e:
            self.failed.emit(
                f"Couldn't write the TIFFs — {e.strerror or e}. "
                "Check the output folder exists, is writable and has free space."
            )
        except Exception as e:  # noqa: BLE001 — shown to the user in plain words
            self.failed.emit(f"Stopped on a frame that couldn't be decoded: {e}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HAP to TIFF")
        self.setMinimumWidth(620)
        self.setAcceptDrops(True)
        self.settings = QSettings("AV Studio", "HAP Decoder")
        self.info: ClipInfo | None = None
        self.thread: QThread | None = None
        self.worker: ExportWorker | None = None

        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(12)

        title = QLabel("HAP to TIFF")
        title.setObjectName("Heading")
        lay.addWidget(title)
        intro = QLabel(
            "Turns every frame of a HAP, HAP Alpha, HAP Q, HAP Q Alpha, HAP R or HAP HDR "
            "clip into a TIFF at the clip's own resolution. You can also drag a .mov onto this window."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(LABEL_STYLES["intro"])
        lay.addWidget(intro)

        # 1 · File
        lay.addWidget(self._step_label("1 · Clip to decode"))
        row = QHBoxLayout()
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("e.g. D:\\Show\\Media\\intro_loop_hapr.mov")
        self.file_edit.editingFinished.connect(lambda: self.load_clip(self.file_edit.text()))
        browse = QPushButton("Choose clip…")
        browse.clicked.connect(self.pick_file)
        row.addWidget(self.file_edit, 1)
        row.addWidget(browse)
        lay.addLayout(row)

        # 2 · Output
        lay.addWidget(self._step_label("2 · Save TIFFs to"))
        row = QHBoxLayout()
        self.out_edit = QLineEdit(self.settings.value("out_dir", ""))
        self.out_edit.setPlaceholderText("e.g. D:\\Show\\Stills")
        self.out_edit.textChanged.connect(self.update_ready)
        browse_out = QPushButton("Choose folder…")
        browse_out.clicked.connect(self.pick_folder)
        row.addWidget(self.out_edit, 1)
        row.addWidget(browse_out)
        lay.addLayout(row)
        self.subfolder = QCheckBox("Put the frames in a new folder named after the clip")
        self.subfolder.setChecked(self.settings.value("subfolder", True, type=bool))
        lay.addWidget(self.subfolder)

        # Clip details
        box = QGroupBox("Clip details")
        form = QFormLayout(box)
        form.setLabelAlignment(Qt.AlignRight)
        self.fields = {}
        for key, label in (
            ("codec", "Codec"),
            ("resolution", "Resolution"),
            ("fps", "Frame rate"),
            ("length", "Length (h:m:s:frames)"),
            ("frames", "Frames"),
            ("alpha", "Alpha channel"),
            ("output", "TIFF output"),
            ("size", "Clip file size"),
            ("space", "Disk space needed"),
        ):
            value = QLabel("—")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            form.addRow(label, value)
            self.fields[key] = value
        lay.addWidget(box)

        # Advanced
        adv = QGroupBox("Advanced / usually leave alone")
        alay = QFormLayout(adv)
        self.compression = QComboBox()
        self.compression.addItem("None — largest files, opens in everything", "none")
        self.compression.addItem("LZW — smaller, lossless", "lzw")
        self.compression.addItem("Deflate (ZIP) — smallest, lossless, slower", "deflate")
        idx = self.compression.findData(self.settings.value("compression", "none"))
        self.compression.setCurrentIndex(max(idx, 0))
        self.compression.currentIndexChanged.connect(self.refresh_estimate)
        alay.addRow("TIFF compression", self.compression)
        self.keep_alpha = QCheckBox("Keep the alpha channel when the clip has one")
        self.keep_alpha.setChecked(True)
        self.keep_alpha.toggled.connect(self.refresh_estimate)
        alay.addRow("", self.keep_alpha)
        lay.addWidget(adv)

        # Progress
        self.progress = QProgressBar()
        self.progress.setFormat("%v of %m frames")
        self.progress.setValue(0)
        self.progress.setMaximum(1)
        self.progress.setMinimumHeight(28)
        lay.addWidget(self.progress)
        self.status = QLabel("Choose a clip to get started.")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(LABEL_STYLES["status"])
        lay.addWidget(self.status)

        row = QHBoxLayout()
        row.addStretch(1)
        self.open_btn = QPushButton("Open output folder")
        self.open_btn.clicked.connect(self.open_output)
        self.open_btn.setVisible(False)
        self.cancel_btn = QPushButton("Stop")
        self.cancel_btn.setObjectName("Danger")
        self.cancel_btn.clicked.connect(self.stop)
        self.cancel_btn.setVisible(False)
        self.start_btn = QPushButton("Convert to TIFF")
        self.start_btn.setObjectName("Primary")
        self.start_btn.setMinimumHeight(32)
        self.start_btn.clicked.connect(self.start)
        for b in (self.open_btn, self.cancel_btn, self.start_btn):
            row.addWidget(b)
        lay.addLayout(row)

        self.setCentralWidget(root)
        self.last_folder = ""
        self.update_ready()

    # ------------------------------------------------------------- helpers
    def _step_label(self, text):
        lbl = QLabel(text)
        lbl.setStyleSheet("font-weight: 600;")
        return lbl

    def set_status(self, text, state=None):
        dot = f'<span style="color:{STATUS[state]}">●</span> ' if state else ""
        self.status.setText(dot + text)

    def update_ready(self):
        busy = self.thread is not None
        ok = self.info is not None and bool(self.out_edit.text().strip())
        self.start_btn.setEnabled(ok and not busy)

    # ------------------------------------------------------------- inputs
    def pick_file(self):
        start = os.path.dirname(self.file_edit.text()) or self.settings.value("in_dir", "")
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a HAP clip", start, "QuickTime movies (*.mov *.mp4);;All files (*)"
        )
        if path:
            self.load_clip(path)

    def pick_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Save TIFFs to", self.out_edit.text())
        if path:
            self.out_edit.setText(path)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            self.load_clip(urls[0].toLocalFile())

    def load_clip(self, path):
        path = path.strip().strip('"')
        if not path or (self.info and self.info.path == path):
            return
        self.file_edit.setText(path)
        self.info = None
        for v in self.fields.values():
            v.setText("—")
        self.progress.setValue(0)
        self.open_btn.setVisible(False)
        if not os.path.isfile(path):
            self.set_status("That file doesn't exist — check the path or use Choose clip….", "danger")
        else:
            try:
                info = inspect(path)
            except Exception as e:  # noqa: BLE001
                self.set_status(f"Can't read this clip. {e}", "danger")
            else:
                self.info = info
                self.settings.setValue("in_dir", os.path.dirname(path))
                if not self.out_edit.text().strip():
                    self.out_edit.setText(os.path.dirname(path))
                self.show_info()
                self.set_status(f"Ready — {info.frame_count} frames to convert.", "ok")
        self.update_ready()

    def show_info(self):
        i = self.info
        f = self.fields
        f["codec"].setText(f"{i.codec_name}  ({i.fourcc})")
        f["resolution"].setText(f"{i.width} × {i.height}")
        f["fps"].setText(i.frame_rate_text)
        f["length"].setText(i.duration_text)
        f["frames"].setText(f"{i.frame_count:,}")
        f["alpha"].setText("Yes" if i.has_alpha else "No")
        f["size"].setText(_size(i.file_size))
        self.progress.setMaximum(max(i.frame_count, 1))
        self.refresh_estimate()

    def refresh_estimate(self):
        if not self.info:
            return
        i = self.info
        kind = i.output_kind
        text = i.output_text
        if kind == "rgba8" and not self.keep_alpha.isChecked():
            text, per = "8-bit RGB (alpha dropped)", i.width * i.height * 3
        else:
            per = i.bytes_per_frame()
        self.fields["output"].setText(text)
        total = per * i.frame_count
        note = "" if self.compression.currentData() == "none" else " before compression"
        self.fields["space"].setText(f"about {_size(total)}{note}")

    # ------------------------------------------------------------- export
    def start(self):
        out = self.out_edit.text().strip()
        if not self.info or not out:
            return
        if not os.path.isdir(out):
            try:
                os.makedirs(out)
            except OSError:
                self.set_status("Can't create that output folder — choose another one.", "danger")
                return
        self.settings.setValue("out_dir", out)
        self.settings.setValue("subfolder", self.subfolder.isChecked())
        self.settings.setValue("compression", self.compression.currentData())

        self.progress.setValue(0)
        self.progress.setMaximum(self.info.frame_count)
        self.thread = QThread(self)
        self.worker = ExportWorker(
            self.info.path,
            out,
            self.subfolder.isChecked(),
            self.compression.currentData(),
            self.keep_alpha.isChecked(),
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.thread.start()
        self.start_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.cancel_btn.setEnabled(True)
        self.open_btn.setVisible(False)
        self.set_status("Converting…", "live")

    def stop(self):
        if self.worker:
            self.worker.cancel.set()
            self.cancel_btn.setEnabled(False)
            self.set_status("Stopping after the frames already in progress…", "warn")

    def on_progress(self, p: Progress):
        self.progress.setValue(p.done)
        self.set_status(
            f"Converting — frame {p.done:,} of {p.total:,} · {p.fps:.1f} frames/s · "
            f"about {_clock(p.seconds_left)} left",
            "live",
        )

    def _cleanup(self):
        if self.thread:
            self.thread.quit()
            self.thread.wait()
        self.thread = None
        self.worker = None
        self.cancel_btn.setVisible(False)
        self.update_ready()

    def on_finished(self, folder, n, cancelled):
        self._cleanup()
        self.last_folder = folder
        self.open_btn.setVisible(True)
        if cancelled:
            self.set_status(f"Stopped. {n:,} frames were saved to {folder}.", "warn")
        else:
            self.set_status(f"Done — {n:,} TIFFs saved to {folder}.", "ok")

    def on_failed(self, message):
        self._cleanup()
        self.set_status(message, "danger")

    def open_output(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        if self.last_folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.last_folder))

    def closeEvent(self, e):
        if self.worker:
            self.worker.cancel.set()
        if self.thread:
            self.thread.quit()
            self.thread.wait(5000)
        super().closeEvent(e)


def run_gui(initial_file: str | None = None) -> int:
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    win = MainWindow()
    win.show()
    if initial_file:
        win.load_clip(initial_file)
    return app.exec()
