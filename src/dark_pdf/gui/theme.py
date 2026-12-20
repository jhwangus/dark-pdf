"""Modern Slate & Indigo Qt stylesheet for the Dark PDF desktop window."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QWidget

_CHECK_SVG_PATH = Path(__file__).with_name("check.svg").resolve().as_posix()


def build_app_stylesheet() -> str:
    """Build the complete Qt stylesheet with resolved asset paths.

    Returns:
        Qt Style Sheet (QSS) string implementing the Modern Slate & Indigo theme.
    """
    return f"""
QMainWindow {{
    background-color: #F4F6F9;
    color: #1E293B;
}}

QWidget {{
    color: #1E293B;
}}

QStatusBar {{
    background-color: #E8EDF4;
    color: #475569;
    border-top: 1px solid #DCE2EC;
    font-size: 12px;
}}

/* --- Tabs --- */
QTabWidget::pane {{
    background-color: #F8FAFC;
    border: 1px solid #DCE2EC;
    border-radius: 8px;
    top: -1px;
}}

QTabBar::tab {{
    background-color: #E8EDF4;
    color: #64748B;
    border: 1px solid transparent;
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 6px 12px;
    margin-right: 3px;
    font-weight: 500;
}}

QTabBar::tab:hover:!selected {{
    background-color: #EEF2F7;
    color: #1E293B;
}}

QTabBar::tab:selected {{
    background-color: #FFFFFF;
    color: #2563EB;
    font-weight: 600;
    border: 1px solid #DCE2EC;
    border-top: 2px solid #2563EB;
    border-bottom: 1px solid #FFFFFF;
}}

/* --- Group Boxes (Cards) --- */
QGroupBox {{
    background-color: #FFFFFF;
    border: 1px solid #DCE2EC;
    border-radius: 8px;
    margin-top: 10px;
    padding-top: 8px;
    font-weight: 600;
    color: #334155;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    background-color: #FFFFFF;
    color: #334155;
}}

QGroupBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1.5px solid #94A3B8;
    border-radius: 4px;
    background-color: #FFFFFF;
}}

QGroupBox::indicator:hover {{
    border-color: #2563EB;
    background-color: #EFF6FF;
}}

QGroupBox::indicator:checked {{
    background-color: #2563EB;
    border-color: #2563EB;
    image: url("{_CHECK_SVG_PATH}");
}}

/* --- Buttons --- */
QPushButton {{
    background-color: #FFFFFF;
    color: #1E293B;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 4px 10px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: #F1F5F9;
    border-color: #94A3B8;
}}

QPushButton:pressed {{
    background-color: #E2E8F0;
}}

QPushButton:disabled {{
    background-color: #F1F5F9;
    color: #94A3B8;
    border-color: #E2E8F0;
}}

QPushButton[role="preset"] {{
    padding: 3px 5px;
    color: #334155;
}}

QPushButton[role="preset"]:hover {{
    background-color: #F8FAFC;
    border-color: #93C5FD;
    color: #1D4ED8;
}}

QPushButton[role="preset"]:checked {{
    background-color: #DBEAFE;
    color: #1D4ED8;
    border: 1px solid #3B82F6;
    font-weight: 600;
}}

QPushButton[role="primary"] {{
    background-color: #2563EB;
    color: #FFFFFF;
    border: 1px solid #1D4ED8;
    padding: 6px 12px;
    font-weight: 600;
}}

QPushButton[role="primary"]:hover {{
    background-color: #1D4ED8;
    border-color: #1E40AF;
}}

QPushButton[role="primary"]:pressed {{
    background-color: #1E40AF;
}}

QPushButton[role="primary"]:disabled {{
    background-color: #93C5FD;
    border-color: #93C5FD;
    color: #EFF6FF;
}}

QPushButton[role="secondary"] {{
    background-color: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #93C5FD;
    padding: 6px 12px;
    font-weight: 600;
}}

QPushButton[role="secondary"]:hover {{
    background-color: #DBEAFE;
    border-color: #3B82F6;
}}

QPushButton[role="secondary"]:pressed {{
    background-color: #BFDBFE;
}}

QPushButton[role="secondary"]:disabled {{
    background-color: #F1F5F9;
    color: #94A3B8;
    border-color: #E2E8F0;
}}

QPushButton[role="danger"] {{
    background-color: #FEF2F2;
    color: #DC2626;
    border: 1px solid #FCA5A5;
    padding: 5px 10px;
    font-weight: 500;
}}

QPushButton[role="danger"]:hover {{
    background-color: #FEE2E2;
    border-color: #F87171;
}}

/* --- Checkboxes --- */
QCheckBox {{
    spacing: 6px;
    color: #334155;
}}

QCheckBox:disabled {{
    color: #94A3B8;
}}

QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1.5px solid #94A3B8;
    border-radius: 4px;
    background-color: #FFFFFF;
}}

QCheckBox::indicator:hover {{
    border-color: #2563EB;
    background-color: #EFF6FF;
}}

QCheckBox::indicator:checked {{
    background-color: #2563EB;
    border-color: #2563EB;
    image: url("{_CHECK_SVG_PATH}");
}}

QCheckBox::indicator:disabled {{
    background-color: #F1F5F9;
    border-color: #CBD5E1;
}}

/* --- Sliders --- */
QSlider::groove:horizontal {{
    height: 4px;
    background-color: #CBD5E1;
    border-radius: 2px;
}}

QSlider::sub-page:horizontal {{
    background-color: #2563EB;
    border-radius: 2px;
}}

QSlider::sub-page:horizontal:disabled {{
    background-color: #CBD5E1;
}}

QSlider::handle:horizontal {{
    background-color: #FFFFFF;
    border: 2px solid #2563EB;
    width: 12px;
    height: 12px;
    margin: -6px 0;
    border-radius: 8px;
}}

QSlider::handle:horizontal:hover {{
    background-color: #EFF6FF;
    border-color: #1D4ED8;
}}

QSlider::handle:horizontal:disabled {{
    background-color: #F1F5F9;
    border-color: #94A3B8;
}}

/* --- Inputs & Combos --- */
QLineEdit, QSpinBox, QComboBox {{
    background-color: #FFFFFF;
    color: #1E293B;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 3px 7px;
}}

QLineEdit:focus, QSpinBox:focus, QComboBox:focus {{
    border-color: #2563EB;
}}

QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled {{
    background-color: #F1F5F9;
    color: #94A3B8;
    border-color: #E2E8F0;
}}

QSpinBox::up-button, QSpinBox::down-button {{
    width: 0px;
    border: none;
}}

QComboBox::drop-down {{
    border: none;
    width: 20px;
}}

QComboBox QAbstractItemView {{
    background-color: #FFFFFF;
    color: #1E293B;
    border: 1px solid #CBD5E1;
    selection-background-color: #DBEAFE;
    selection-color: #1D4ED8;
}}

/* --- Progress Bar --- */
QProgressBar {{
    background-color: #E2E8F0;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    min-height: 16px;
    text-align: center;
    font-size: 11px;
    font-weight: 600;
    color: #0F172A;
}}

QProgressBar::chunk {{
    background-color: #93C5FD;
    border-radius: 4px;
}}

/* --- Queue List --- */
QListWidget {{
    background-color: #FFFFFF;
    color: #1E293B;
    border: 1px solid #DCE2EC;
    border-radius: 6px;
    padding: 2px;
    outline: none;
}}

QListWidget::item {{
    padding: 5px 6px;
    border-bottom: 1px solid #EEF2F7;
    border-radius: 4px;
}}

QListWidget::item:hover {{
    background-color: #F8FAFC;
}}

QListWidget::item:selected {{
    background-color: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #93C5FD;
}}

QLabel[role="preview-header"] {{
    background-color: #E8EDF4;
    color: #334155;
    border: 1px solid #DCE2EC;
    border-radius: 6px;
    font-weight: 600;
    padding: 4px 8px;
}}
"""


def apply_modern_theme(widget: QWidget) -> None:
    """Apply the Modern Slate & Indigo stylesheet to ``widget``."""
    widget.setStyleSheet(build_app_stylesheet())
