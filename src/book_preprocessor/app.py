from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    try:
        from PySide6.QtCore import QThread, Signal
        from PySide6.QtWidgets import (
            QApplication,
            QComboBox,
            QFileDialog,
            QFormLayout,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QMainWindow,
            QMessageBox,
            QProgressBar,
            QPushButton,
            QVBoxLayout,
            QWidget,
        )
    except ImportError as exc:
        raise SystemExit("请安装 GUI 依赖: pip install -e .[gui]") from exc
    # PyInstaller executes this file as a top-level entry script, where relative
    # imports have no package context. Absolute imports work both for `python -m`
    # and the packaged executable.
    from book_preprocessor.pipeline import Pipeline, RapidOCREngine, RunOptions

    class Worker(QThread):
        progress = Signal(object)
        finished_path = Signal(str)
        failed = Signal(str)

        def __init__(self, pdf, title, security):
            super().__init__()
            self.pdf = pdf
            self.title = title
            self.security = security

        def run(self):
            try:
                path = Pipeline(RapidOCREngine(), self.progress.emit).run(
                    Path(self.pdf),
                    RunOptions(
                        self.title,
                        Path("output"),
                        Path("work"),
                        security_level=self.security,
                        confirmed=True,
                    ),
                )
                self.finished_path.emit(str(path))
            except Exception as exc:
                self.failed.emit(str(exc))

    class Window(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("BookPreprocessor 扫描书籍预处理器")
            self.resize(760, 420)
            self.pdf = ""
            self.worker = None
            root = QWidget()
            layout = QVBoxLayout(root)
            layout.addWidget(
                QLabel("六步流程：选择与预检 → 元数据确认 → OCR参数 → 执行 → 质量检查 → 导出")
            )
            row = QHBoxLayout()
            self.path = QLabel("尚未选择 PDF")
            choose = QPushButton("选择 PDF")
            choose.clicked.connect(self.pick)
            row.addWidget(self.path)
            row.addWidget(choose)
            layout.addLayout(row)
            form = QFormLayout()
            self.title = QLineEdit()
            self.doc = QComboBox()
            self.doc.addItems(
                [
                    "BOOK",
                    "TEXTBOOK",
                    "LEGAL_INTERPRETATION",
                    "LAW",
                    "REGULATION",
                    "REPORT",
                    "ARTICLE",
                ]
            )
            self.auth = QComboBox()
            self.auth.addItems([f"L{i}" for i in range(6)])
            self.auth.setCurrentText("L3")
            self.sec = QComboBox()
            self.sec.addItems(["PUBLIC", "INTERNAL", "RESTRICTED"])
            self.sec.setCurrentText("INTERNAL")
            form.addRow("规范书名（须确认）", self.title)
            form.addRow("文档类型（须确认）", self.doc)
            form.addRow("权威等级（须确认）", self.auth)
            form.addRow("密级（须确认）", self.sec)
            layout.addLayout(form)
            self.stage = QLabel("等待开始")
            self.bar = QProgressBar()
            self.counts = QLabel("")
            layout.addWidget(self.stage)
            layout.addWidget(self.bar)
            layout.addWidget(self.counts)
            self.start = QPushButton("确认元数据并正式处理")
            self.start.clicked.connect(self.run_job)
            layout.addWidget(self.start)
            self.setCentralWidget(root)

        def pick(self):
            p, _ = QFileDialog.getOpenFileName(self, "选择扫描 PDF", "", "PDF (*.pdf)")
            if p:
                self.pdf = p
                self.path.setText(p)
                self.title.setText(Path(p).stem)

        def run_job(self):
            if not self.pdf or not self.title.text().strip():
                QMessageBox.warning(self, "缺少信息", "请选择 PDF 并填写书名")
                return
            self.start.setEnabled(False)
            self.worker = Worker(self.pdf, self.title.text().strip(), self.sec.currentText())
            self.worker.progress.connect(self.update_progress)
            self.worker.finished_path.connect(
                lambda p: (
                    QMessageBox.information(self, "生成成功", p),
                    self.start.setEnabled(True),
                )
            )
            self.worker.failed.connect(
                lambda e: (QMessageBox.critical(self, "尚不可交付", e), self.start.setEnabled(True))
            )
            self.worker.start()

        def update_progress(self, e):
            self.stage.setText(f"当前阶段：{e.stage}")
            if e.percent is None:
                self.bar.setRange(0, 0)
            else:
                self.bar.setRange(0, 1000)
                self.bar.setValue(round(e.percent * 10))
            self.counts.setText(
                f"{e.completed_units} / {e.total_units} 页  成功 {e.succeeded or 0}  失败 {e.failed or 0}  缓存 {e.skipped_or_cached or 0}"
            )

    app = QApplication(sys.argv)
    w = Window()
    w.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":
    main()
