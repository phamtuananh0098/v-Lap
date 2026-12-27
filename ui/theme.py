"""Dark Pro Studio QSS Theme (DaVinci Resolve / PickLab aesthetic) + Color Profile Badge Palette."""

from __future__ import annotations

from typing import Tuple

from core.models import ProfileFamily


def profile_badge_colors(profile_name: str, family: ProfileFamily) -> Tuple[str, str]:
    """Return (background_hex, text_hex) for a camera color profile pill."""
    low = profile_name.lower()
    if "s-log" in low or "s-cinetone" in low:
        return ("#6D28D9", "#F5F3FF")  # Sony purple
    if "c-log" in low or "canon" in low:
        return ("#C2410C", "#FFF7ED")  # Canon burnt orange
    if "d-log" in low or "d-cine" in low:
        return ("#0F766E", "#F0FDFA")  # DJI teal
    if "v-log" in low or "cinelike" in low:
        return ("#BE185D", "#FDF2F8")  # Panasonic magenta
    if "n-log" in low or "nikon" in low:
        return ("#A16207", "#FEFCE8")  # Nikon gold
    if "f-log" in low or "eterna" in low:
        return ("#15803D", "#F0FDF4")  # Fujifilm emerald
    if "apple log" in low:
        return ("#334155", "#F8FAFC")  # Apple titanium slate
    if "arri" in low or "logc" in low:
        return ("#1D4ED8", "#EFF6FF")  # ARRI blue
    if "red" in low:
        return ("#B91C1C", "#FEF2F2")  # RED crimson
    if "bmd" in low or "blackmagic" in low:
        return ("#4338CA", "#EEF2FF")  # Blackmagic indigo
    if family == ProfileFamily.HLG:
        return ("#B45309", "#FFFBEB")  # HLG amber
    if family == ProfileFamily.PQ_HDR:
        return ("#9A3412", "#FFEDD5")  # HDR10 PQ deep amber
    if family == ProfileFamily.LOG:
        return ("#5B21B6", "#EDE9FE")  # Generic Log violet
    if family == ProfileFamily.RAW:
        return ("#7F1D1D", "#FEE2E2")  # Cinema RAW
    if family == ProfileFamily.FLAT_CINE:
        return ("#0369A1", "#F0F9FF")  # Flat / Cine sky
    return ("#2563EB", "#EFF6FF")      # Rec.709 standard blue


DARK_STUDIO_QSS = """
QMainWindow, QDialog, QWidget {
    background-color: #121418;
    color: #E5E7EB;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QFrame#HeaderBar {
    background-color: #181B22;
    border-bottom: 1px solid #262B36;
}

QFrame#SidebarFrame, QFrame#InspectorFrame {
    background-color: #161920;
    border: 1px solid #242934;
    border-radius: 8px;
}

QFrame#ActionBar {
    background-color: #181B22;
    border-top: 1px solid #262B36;
}

QScrollArea {
    border: none;
    background-color: transparent;
}

QLabel#AppTitle {
    font-size: 17px;
    font-weight: 700;
    color: #F9FAFB;
    letter-spacing: 0.3px;
}

QLabel#HardwareBadge {
    background-color: #1F2937;
    color: #38BDF8;
    border: 1px solid #2D3B4E;
    border-radius: 11px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#SectionTitle {
    color: #9CA3AF;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    padding-top: 6px;
}

QPushButton {
    background-color: #232834;
    color: #E5E7EB;
    border: 1px solid #323949;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #2D3444;
    border-color: #4B5563;
}

QPushButton:pressed {
    background-color: #1B202A;
}

QPushButton:disabled {
    background-color: #1A1D24;
    color: #6B7280;
    border-color: #242830;
}

QPushButton#PrimaryBtn {
    background-color: #2563EB;
    border: 1px solid #3B82F6;
    color: #FFFFFF;
}
QPushButton#PrimaryBtn:hover {
    background-color: #1D4ED8;
}

QPushButton#SuccessBtn {
    background-color: #059669;
    border: 1px solid #10B981;
    color: #FFFFFF;
}
QPushButton#SuccessBtn:hover {
    background-color: #047857;
}

QPushButton#DangerBtn {
    background-color: #B91C1C;
    border: 1px solid #DC2626;
    color: #FFFFFF;
}
QPushButton#DangerBtn:hover {
    background-color: #991B1B;
}

QPushButton#TabBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 6px 14px;
    color: #9CA3AF;
    font-weight: 600;
}
QPushButton#TabBtn:hover {
    background-color: #1F2430;
    color: #F3F4F6;
}
QPushButton#TabBtn[active="true"] {
    background-color: #2563EB;
    color: #FFFFFF;
    border-color: #3B82F6;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #0F1115;
    color: #F3F4F6;
    border: 1px solid #2D3342;
    border-radius: 6px;
    padding: 5px 8px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #3B82F6;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QCheckBox {
    spacing: 7px;
    color: #D1D5DB;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #4B5563;
    background-color: #0F1115;
}
QCheckBox::indicator:checked {
    background-color: #2563EB;
    border-color: #3B82F6;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #2A303D;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #3B82F6;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background: #2563EB;
    border-radius: 2px;
}

QProgressBar {
    background-color: #1E222B;
    border: 1px solid #2E3442;
    border-radius: 6px;
    text-align: center;
    color: #F9FAFB;
    font-weight: 600;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #2563EB;
    border-radius: 5px;
}

QListView#VideoGrid {
    background-color: #0F1115;
    border: 1px solid #242934;
    border-radius: 8px;
    outline: none;
}

QScrollBar:vertical {
    background: #121418;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #323949;
    border-radius: 5px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: #4B5563;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""
