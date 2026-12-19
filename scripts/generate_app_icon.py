from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "ui" / "desktop" / "assets"
PNG_PATH = OUTPUT_DIR / "earloop-app-icon.png"
ICO_PATH = OUTPUT_DIR / "earloop-app-icon.ico"
CANVAS_SIZE = 1024


def _cubic(
    start: tuple[float, float],
    control_1: tuple[float, float],
    control_2: tuple[float, float],
    end: tuple[float, float],
) -> list[tuple[float, float]]:
    points = [start]
    for step in range(1, 33):
        t = step / 32
        inverse = 1 - t
        points.append((
            inverse**3 * start[0] + 3 * inverse**2 * t * control_1[0] + 3 * inverse * t**2 * control_2[0] + t**3 * end[0],
            inverse**3 * start[1] + 3 * inverse**2 * t * control_1[1] + 3 * inverse * t**2 * control_2[1] + t**3 * end[1],
        ))
    return points


def _wave_paths() -> list[list[tuple[float, float]]]:
    lower = _cubic((4, 13), (6.4, 7.5), (8.8, 7.5), (11.2, 13))
    lower += _cubic((11.2, 13), (13.6, 18.5), (16, 18.5), (20, 13))[1:]
    upper = _cubic((4, 8), (6, 4.7), (8, 4.7), (10, 8))
    upper += _cubic((10, 8), (12, 11.3), (14, 11.3), (16, 8))[1:]
    scale = 32
    offset = 128
    return [[(offset + x * scale, offset + y * scale) for x, y in path] for path in (lower, upper)]


def generate() -> None:
    image = Image.new("RGBA", (CANVAS_SIZE, CANVAS_SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((64, 64, 960, 960), fill=(5, 7, 12, 255), outline=(255, 255, 255, 34), width=8)

    glow = Image.new("RGBA", image.size, (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)
    glow_draw.ellipse((260, 300, 780, 820), fill=(40, 116, 168, 76))
    glow = glow.filter(ImageFilter.GaussianBlur(150))
    circle_mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(circle_mask).ellipse((64, 64, 960, 960), fill=255)
    glow.putalpha(Image.composite(glow.getchannel("A"), Image.new("L", image.size, 0), circle_mask))
    image = Image.alpha_composite(image, glow)

    paths = _wave_paths()
    shadow = Image.new("RGBA", image.size, (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    for path in paths:
        shadow_draw.line(path, fill=(88, 194, 255, 140), width=58, joint="curve")
    image = Image.alpha_composite(image, shadow.filter(ImageFilter.GaussianBlur(24)))

    wave_draw = ImageDraw.Draw(image)
    for path in paths:
        wave_draw.line(path, fill=(238, 242, 247, 245), width=48, joint="curve")
        radius = 24
        for point in (path[0], path[-1]):
            wave_draw.ellipse((point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius), fill=(238, 242, 247, 245))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    image.save(PNG_PATH, optimize=True)
    image.save(
        ICO_PATH,
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )


if __name__ == "__main__":
    generate()
