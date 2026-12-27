"""Generate crisp modern studio icon assets (assets/vlap_icon.png and assets/vlap_icon.ico) for v-Lap V1.1."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def generate_icons() -> None:
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark studio tile background with subtle gradient
    margin = 24
    radius = 96
    for y in range(margin, size - margin):
        t = (y - margin) / max(1, (size - 2 * margin))
        r = int(16 + t * 18)
        g = int(24 + t * 26)
        b = int(46 + t * 48)
        draw.line([(margin, y), (size - margin, y)], fill=(r, g, b, 255))

    # Apply rounded mask
    mask = Image.new("L", (size, size), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle([margin, margin, size - margin, size - margin], radius=radius, fill=255)
    bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    bg.paste(img, (0, 0), mask)
    draw = ImageDraw.Draw(bg)

    # Neon Cyan-Purple Studio Rim
    draw.rounded_rectangle(
        [margin + 4, margin + 4, size - margin - 4, size - margin - 4],
        radius=radius - 4,
        outline=(56, 189, 248, 220),
        width=10,
    )

    # Stylized Cinema "V" Play Prism Emblem
    # Left stroke (vibrant cyan)
    draw.polygon([(128, 128), (192, 128), (264, 344), (212, 376)], fill=(56, 189, 248, 255))
    # Right stroke (Sony/Resolve violet-purple)
    draw.polygon([(384, 128), (320, 128), (236, 360), (274, 384)], fill=(139, 92, 246, 255))
    # Accent emerald play-cut notch
    draw.polygon([(234, 188), (318, 236), (234, 284)], fill=(16, 185, 129, 245))

    # Bottom crisp badge strip "v-Lap 1.1"
    draw.rounded_rectangle([126, 396, 386, 456], radius=24, fill=(15, 23, 42, 235), outline=(99, 102, 241, 220), width=4)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 34)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), "v-Lap 1.1", font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((size - tw) / 2, 424 - th / 2 - 4), "v-Lap 1.1", fill=(248, 250, 252, 255), font=font)

    png_path = ASSETS / "vlap_icon.png"
    ico_path = ASSETS / "vlap_icon.ico"
    bg.save(png_path, format="PNG")
    bg.save(ico_path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    print(f"Generated {png_path} and {ico_path}")


if __name__ == "__main__":
    generate_icons()
