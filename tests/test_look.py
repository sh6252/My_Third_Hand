"""The colors of the site must stay readable, as the accessibility statement says."""
import tomllib
from pathlib import Path

from frontend.look import ORANGE, STYLE, TURQUOISE

CONFIG = Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml"


def brightness(color):
    parts = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    red, green, blue = [p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts]
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast(one, other):
    low, high = sorted((brightness(one), brightness(other)))
    return (high + 0.05) / (low + 0.05)


def test_colors_stand_out():
    theme = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["theme"]
    panel = theme["sidebar"]
    assert theme["primaryColor"] == TURQUOISE
    assert contrast(TURQUOISE, "#ffffff") >= 4.5
    assert contrast(ORANGE, "#ffffff") >= 3              # large text and icons only
    assert contrast(theme["textColor"], theme["secondaryBackgroundColor"]) >= 4.5
    assert contrast(theme["linkColor"], theme["backgroundColor"]) >= 4.5
    for name in ("textColor", "linkColor"):
        assert contrast(panel[name], panel["backgroundColor"]) >= 4.5
    assert "TURQUOISE" not in STYLE and "ORANGE" not in STYLE
