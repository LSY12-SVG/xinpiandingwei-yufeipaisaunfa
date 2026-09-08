"""
Build embedded data-URI assets for standalone twin_3d_viewer file preview.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GLB_DIR = PROJECT_ROOT / "data" / "assets" / "twin_models" / "glb"
OUTPUT_JS = PROJECT_ROOT / "src" / "twin_3d_embedded_assets.js"


def data_uri(path: Path) -> str:
    return "data:model/gltf-binary;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    assets = {
        "gantry_xy": data_uri(GLB_DIR / "gantry_xy.glb"),
        "top_camera": data_uri(GLB_DIR / "top_camera.glb"),
    }
    lines = [
        "export const embeddedTwinAssets = " + json.dumps(assets, ensure_ascii=False, indent=2) + ";",
        "",
    ]
    OUTPUT_JS.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {OUTPUT_JS}")


if __name__ == "__main__":
    main()
