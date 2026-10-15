"""Colorblind-safe status palette (Okabe-Ito) shared by every UI.

Red/green is the classic colorblind pitfall, so "awake" is blue (not green) and
alerts are vermillion/amber, which stay distinguishable under deuteranopia and
protanopia. Every status also carries a text label + icon, so meaning never
depends on colour alone.
"""

# status -> background colour (hex)
HEX = {
    "idle":    "#57606a",   # neutral grey
    "no_face": "#8b949e",   # light grey
    "awake":   "#0072b2",   # blue      (Okabe-Ito)
    "fatigue": "#e69f00",   # amber     (Okabe-Ito)
    "drowsy":  "#d55e00",   # vermillion (Okabe-Ito)
}

# readable text colour for each background
TEXT_HEX = {
    "idle": "#ffffff", "no_face": "#111111", "awake": "#ffffff",
    "fatigue": "#111111", "drowsy": "#ffffff",
}

# text + icon label (icon differentiates statuses without relying on colour)
LABEL = {
    "idle": "⏸ IDLE", "no_face": "👤 NO FACE", "awake": "✅ AWAKE",
    "fatigue": "😴 FATIGUE", "drowsy": "⚠️ DROWSY",
}


def _hex_to_bgr(h):
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))  # OpenCV uses BGR


# status -> (B, G, R) tuple for drawing on OpenCV frames
BGR = {k: _hex_to_bgr(v) for k, v in HEX.items()}
