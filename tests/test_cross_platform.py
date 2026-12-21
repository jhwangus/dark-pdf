"""Cross-platform safety tests for Windows, macOS, and Linux portability."""

from __future__ import annotations

import concurrent.futures
import subprocess
import sys
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtGui import QFont
from pytestqt.qtbot import QtBot

from dark_pdf.compressor import CompressionOptions, compress_pdf
from dark_pdf.gui.main_window import MainWindow
from dark_pdf.gui.theme import _CHECK_SVG_PATH, build_app_stylesheet


def test_theme_check_svg_asset_exists_and_uses_posix_path() -> None:
    """QSS checkmark asset exists on disk and uses forward slashes for Qt."""
    svg_path = Path(_CHECK_SVG_PATH)
    assert svg_path.is_file()
    assert "\\" not in _CHECK_SVG_PATH
    qss = build_app_stylesheet()
    assert _CHECK_SVG_PATH in qss


def test_cli_inspect_does_not_import_pyside6(tmp_path: Path) -> None:
    """Headless CLI commands must not import PySide6 (safe on headless Linux)."""
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.insert_text(pymupdf.Point(20, 40), "Headless CLI test", fontsize=12)
    doc.save(pdf_path)
    doc.close()

    code = (
        "import sys; "
        "from dark_pdf.cli import main; "
        f"rc = main(['inspect', {str(pdf_path)!r}, '--json']); "
        "assert rc == 0, f'unexpected rc={rc}'; "
        "assert 'PySide6' not in sys.modules, 'PySide6 was eagerly imported!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_process_pool_uses_spawn_context_in_compressor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``compress_pdf`` explicitly passes the ``spawn`` mp_context for Linux safety."""
    pdf_path = tmp_path / "multi.pdf"
    doc = pymupdf.open()
    for i in range(4):
        p = doc.new_page(width=200, height=200)
        p.insert_text(pymupdf.Point(20, 40), f"Page {i + 1}", fontsize=12)
    doc.save(pdf_path)
    doc.close()

    captured_methods: list[str | None] = []

    class _SpyExecutor(concurrent.futures.ProcessPoolExecutor):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            ctx = kwargs.get("mp_context")
            captured_methods.append(ctx.get_start_method() if ctx is not None else None)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _SpyExecutor)

    out_path = tmp_path / "multi_out.pdf"
    compress_pdf(pdf_path, out_path, CompressionOptions(strategy="mrc"))

    assert captured_methods
    assert all(method == "spawn" for method in captured_methods)


def test_sidebar_adapts_under_wider_platform_font(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    """Sidebar adapts cleanly to wider macOS/Linux font metrics without clipping."""
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    window = MainWindow(settings=settings)
    qtbot.addWidget(window)

    wider_font = QFont(window.font())
    wider_font.setPointSize(max(11, wider_font.pointSize() + 2))
    window.setFont(wider_font)
    window._fit_sidebar_width()
    window.show()

    assert 325 <= window.mode_tabs.width() <= 380
    assert window.mode_tabs.width() >= window.mode_tabs.tabBar().sizeHint().width()
    assert "Open PDF (" in window.open_button.toolTip()
    assert "Export enhanced PDF (" in window.export_button.toolTip()
    assert "Compress PDF (" in window.compress_button.toolTip()
