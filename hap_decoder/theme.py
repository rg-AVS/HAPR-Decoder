"""AV Studio house theme for PyQt6/PySide6 — no project dependencies.

Drop this file into any Qt app:

    from theme import apply_theme, status_color, SERIES, TIMELINE

    app = QApplication([])
    apply_theme(app)                                        # dark, house brand
    apply_theme(app, primary="#7D3C98", accent="#F39C12")   # rebranded
    apply_theme(app, theme="light")

Widget variants come from object names, not bespoke stylesheets::

    btn.setObjectName("Primary")     # filled primary button
    btn.setObjectName("Danger")      # filled red button
    lbl.setObjectName("Heading")     # large semibold label
    lbl.setObjectName("Muted")       # secondary text
    lbl.setObjectName("LiveIndicator")
    frame.setObjectName("Sidebar")

Values mirror assets/tokens.json — change both together.
"""

from __future__ import annotations

BRAND_PRIMARY = "#2C3E50"
BRAND_ACCENT = "#3498DB"

DARK = {
    "bg": "#1E1E2E",
    "bg_alt": "#252535",
    "panel": "#2A2A3C",
    "border": "#3A3A4E",
    "text": "#E8E8F0",
    "text_muted": "#9A9AB0",
}

LIGHT = {
    "bg": "#F5F5F7",
    "bg_alt": "#FFFFFF",
    "panel": "#FFFFFF",
    "border": "#D0D0D8",
    "text": "#1A1A2E",
    "text_muted": "#6A6A7A",
}

# Fixed meanings — never re-use decoratively.
STATUS = {
    "ok": "#27AE60",       # healthy / connected / go
    "warn": "#F39C12",     # warning / degraded
    "danger": "#C0392B",   # error / danger / LIVE
    "idle": "#7F8C8D",     # unknown / disabled / N-C
    "live": "#3FB950",     # actively running / playhead
}

# Colour-blind-safe series palette: chart series, connection lines, tags.
SERIES = [
    "#4A90E2", "#E27D60", "#41B883", "#C38D9E", "#E8A87C", "#85DCB0",
    "#B57EDC", "#8E44AD", "#16A085", "#F39C12", "#2980B9", "#D35400",
]

# Timeline / scheduling canvas (only needed by tools that draw one).
TIMELINE = {
    "canvas": "#1A1A22",
    "row_even": "#23232E",
    "row_odd": "#1F1F28",
    "ruler": "#2B2B38",
    "grid": "#33333F",
    "ruler_text": "#888899",
    "end_marker": "#C0392B",
    "playhead": "#3FB950",
    "block_send": "#3A7BC8",
    "block_fade": "#8E44AD",
    "block_variable": "#16808A",
    "block_sequence": "#B8820A",
    "block_unknown": "#555566",
}

# The only sanctioned per-widget stylesheets.
LABEL_STYLES = {
    "intro": "color:#9aa; font-size: 11px;",
    "help": "color:#8a9; font-size: 11px;",
    "field_help": "color:#7a8290; font-size: 10px; padding: 0 0 4px 0;",
    "status": "color:#888; font-size: 11px;",
    "preview": "color:#8ab; font-family: monospace; font-size: 11px;",
    "hint": "color: #666677; font-size: 10px;",
}


def status_color(state: str) -> str:
    """Colour for a health state: ok | warn | danger | idle | live."""
    return STATUS.get(state, STATUS["idle"])


def series_color(key: str | int) -> str:
    """Stable colour for a series/connection id — same colour every run.

    Hash-based so a given id keeps its colour across reloads (no flicker when a
    list is rebuilt). Ints are used directly as an index.
    """
    if isinstance(key, int):
        return SERIES[key % len(SERIES)]
    return SERIES[sum(ord(c) for c in str(key)) % len(SERIES)]


def build_stylesheet(
    primary: str = BRAND_PRIMARY,
    accent: str = BRAND_ACCENT,
    theme: str = "dark",
) -> str:
    """Return the house QSS for the given branding."""
    c = {**(DARK if theme == "dark" else LIGHT), "primary": primary, "accent": accent}
    return f"""
    QMainWindow, QWidget {{
        background-color: {c['bg']};
        color: {c['text']};
        font-size: 13px;
    }}
    QFrame#Sidebar {{
        background-color: {c['bg_alt']};
        border-right: 1px solid {c['border']};
    }}
    QFrame#Sidebar QPushButton {{
        background-color: transparent;
        border: none;
        border-radius: 4px;
        padding: 8px 12px;
        text-align: left;
        font-size: 13px;
    }}
    QFrame#Sidebar QPushButton:hover {{
        background-color: {c['panel']};
        border: none;
    }}
    QFrame#Sidebar QPushButton:checked {{
        background-color: {primary};
        color: white;
        border: none;
        font-weight: 600;
    }}
    QToolBar {{
        background-color: {c['panel']};
        border-bottom: 1px solid {c['border']};
        spacing: 6px;
        padding: 4px;
    }}
    QPushButton {{
        background-color: {c['panel']};
        border: 1px solid {c['border']};
        border-radius: 4px;
        padding: 6px 12px;
    }}
    QPushButton:hover {{ border-color: {accent}; }}
    QPushButton#Primary {{
        background-color: {primary};
        color: white;
        border: none;
    }}
    QPushButton#Danger {{
        background-color: {STATUS['danger']};
        color: white;
        border: none;
    }}
    QPushButton:disabled {{ color: {c['text_muted']}; }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
        background-color: {c['bg']};
        border: 1px solid {c['border']};
        border-radius: 4px;
        padding: 4px;
    }}
    QListWidget, QTableWidget, QTreeWidget {{
        background-color: {c['bg_alt']};
        border: 1px solid {c['border']};
        border-radius: 4px;
    }}
    QTabBar::tab {{
        background: {c['panel']};
        padding: 6px 14px;
        border: 1px solid {c['border']};
        border-bottom: none;
    }}
    QTabBar::tab:selected {{
        background: {accent};
        color: white;
    }}
    QGroupBox {{
        border: 1px solid {c['border']};
        border-radius: 4px;
        margin-top: 8px;
        padding-top: 8px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 8px;
        padding: 0 4px;
        color: {c['text_muted']};
    }}
    QLabel#Heading {{ font-size: 18px; font-weight: 600; }}
    QLabel#Muted {{ color: {c['text_muted']}; }}
    QLabel#LiveIndicator {{
        color: white; background-color: {STATUS['danger']};
        padding: 2px 10px; border-radius: 10px; font-weight: 600;
    }}
    """


def apply_theme(app, primary=BRAND_PRIMARY, accent=BRAND_ACCENT, theme="dark") -> None:
    """Apply the house theme to a QApplication."""
    app.setStyleSheet(build_stylesheet(primary, accent, theme))


def tune_spinbox(spin) -> None:
    """Make a spin box behave — typed digits must register as they are typed.

    keyboardTracking(False) makes a spin box look broken: the value (and any
    live preview) stays stale until Enter or focus-out, so users conclude they
    cannot type into it.
    """
    spin.setKeyboardTracking(True)
    spin.setReadOnly(False)
