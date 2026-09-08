"""
Dataset Overview - Grid of typical images from each category
"""

import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Image categories
categories = [
    ("decision_anomaly/loading_shift_anomaly", "Loading Shift Anomaly"),
    ("decision_anomaly/mark_damage_anomaly", "Mark Damage Anomaly"),
    ("decision_anomaly/rotation_anomaly", "Rotation Anomaly"),
    ("robustness/blur", "Blur Robustness"),
    ("robustness/clean", "Clean Baseline"),
    ("robustness/illumination", "Illumination Variation"),
    ("robustness/noise", "Noise Robustness"),
    ("robustness/occlusion", "Occlusion Robustness"),
    ("robustness/perspective", "Perspective Variation"),
    ("synthetic", "Synthetic Data"),
    ("template/apriltag_calibration_board.png", "AprilTag Calibration"),
    ("template/carrier_template.png", "Carrier Template"),
]

def load_image(path):
    """Load and resize image to consistent size"""
    try:
        img = Image.open(path).convert('RGB')
        img = img.resize((320, 240))
        return np.array(img)
    except Exception as e:
        print(f"Failed to load {path}: {e}")
        return None

def create_grid(images, titles, rows, cols):
    """Create a grid of images with titles"""
    cell_w, cell_h = 320, 240
    title_h = 40
    gap = 10

    grid_w = cols * cell_w + (cols + 1) * gap
    grid_h = rows * (cell_h + title_h) + (rows + 1) * gap

    grid = Image.new('RGB', (grid_w, grid_h), (230, 230, 230))
    draw = ImageDraw.Draw(grid)

    for idx, (img, title) in enumerate(zip(images, titles)):
        row = idx // cols
        col = idx % cols

        x = gap + col * (cell_w + gap)
        y = gap + row * (cell_h + title_h + gap)

        if img is not None:
            grid.paste(Image.fromarray(img), (x, y))
        else:
            draw.rectangle([x, y, x+cell_w, y+cell_h], fill=(180, 180, 180))

        # Title background
        draw.rectangle([x, y+cell_h, x+cell_w, y+cell_h+title_h], fill=(40, 40, 40))

        # Title text (centered)
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), title, font=font)
        text_w = bbox[2] - bbox[0]
        text_x = x + (cell_w - text_w) // 2
        draw.text((text_x, y + cell_h + 8), title, fill=(255, 255, 255), font=font)

    return grid

def main():
    base = Path("f:/固高杯飞拍与视觉定位算法/TS-FlyAlign/data")

    images = []
    titles = []

    for cat_path, cat_name in categories:
        img_path = base / cat_path
        if img_path.is_dir():
            imgs = sorted((img_path / "images").glob("*.png")) or \
                   sorted((img_path / "images").glob("*.jpg")) or \
                   sorted(img_path.glob("*.png")) or \
                   sorted(img_path.glob("*.jpg"))
            if imgs:
                img = load_image(str(imgs[0]))
                images.append(img)
                titles.append(cat_name)
                print(f"Loaded: {cat_name} -> {imgs[0]}")
                continue
        elif img_path.exists():
            img = load_image(str(img_path))
            if img is not None:
                images.append(img)
                titles.append(cat_name)
                print(f"Loaded: {cat_name} -> {img_path}")
                continue
        images.append(None)
        titles.append(cat_name + " (empty)")
        print(f"Skipped: {cat_name}")

    # Create 4x3 grid
    grid = create_grid(images, titles, rows=4, cols=3)

    # Add header
    header_h = 50
    header = Image.new('RGB', (grid.width, header_h), (30, 30, 30))
    hdraw = ImageDraw.Draw(header)
    try:
        hfont = ImageFont.truetype("arial.ttf", 24)
    except:
        hfont = ImageFont.load_default()
    hdraw.text((20, 12), "TS-FlyAlign Dataset Overview", fill=(255, 255, 255), font=hfont)

    final = Image.new('RGB', (grid.width, header_h + grid.height), (30, 30, 30))
    final.paste(header, (0, 0))
    final.paste(grid, (0, header_h))

    output_path = base.parent / "outputs" / "dataset_overview.png"
    output_path.parent.mkdir(exist_ok=True)
    final.save(str(output_path))
    print(f"\nSaved: {output_path}")

if __name__ == "__main__":
    main()