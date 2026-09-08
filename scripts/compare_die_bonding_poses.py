from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path


def read_glb(path: Path) -> dict:
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise ValueError(f"Invalid GLB: {path}")
    offset = 12
    while offset < len(data):
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk = data[offset : offset + chunk_length]
        offset += chunk_length
        if chunk_type == 0x4E4F534A:
            return json.loads(chunk.decode("utf-8"))
    raise ValueError(f"No JSON chunk in GLB: {path}")


def identity():
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def matmul(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)] for r in range(4)]


def trs_matrix(node: dict):
    if "matrix" in node:
        m = node["matrix"]
        return [[float(m[c * 4 + r]) for c in range(4)] for r in range(4)]

    tx, ty, tz = [float(v) for v in node.get("translation", [0, 0, 0])]
    sx, sy, sz = [float(v) for v in node.get("scale", [1, 1, 1])]
    x, y, z, w = [float(v) for v in node.get("rotation", [0, 0, 0, 1])]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r = [
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy), tx],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx), ty],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy), tz],
        [0, 0, 0, 1],
    ]
    scale = [[sx, 0, 0, 0], [0, sy, 0, 0], [0, 0, sz, 0], [0, 0, 0, 1]]
    return matmul(r, scale)


def transform_point(m, p):
    x, y, z = p
    return (
        m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3],
        m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3],
        m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3],
    )


def distance(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def rotation_delta_deg(a, b):
    # Compare rotation basis columns. Good enough for ranking changed nodes.
    dot = 0.0
    for r in range(3):
        for c in range(3):
            dot += a[r][c] * b[r][c]
    cos_angle = max(-1.0, min(1.0, (dot - 1.0) / 2.0))
    return math.degrees(math.acos(cos_angle))


def mesh_center(gltf: dict, mesh_index: int, world):
    mins = []
    maxs = []
    for primitive in gltf.get("meshes", [])[mesh_index].get("primitives", []):
        position_accessor = primitive.get("attributes", {}).get("POSITION")
        if position_accessor is None:
            continue
        accessor = gltf.get("accessors", [])[position_accessor]
        if "min" in accessor and "max" in accessor:
            mins.append(accessor["min"])
            maxs.append(accessor["max"])
    if not mins:
        return None
    low = [min(v[i] for v in mins) for i in range(3)]
    high = [max(v[i] for v in maxs) for i in range(3)]
    corners = [
        (x, y, z)
        for x in (low[0], high[0])
        for y in (low[1], high[1])
        for z in (low[2], high[2])
    ]
    transformed = [transform_point(world, corner) for corner in corners]
    min_world = [min(p[i] for p in transformed) for i in range(3)]
    max_world = [max(p[i] for p in transformed) for i in range(3)]
    return tuple((min_world[i] + max_world[i]) / 2 for i in range(3))


def collect_nodes(gltf: dict):
    nodes = gltf.get("nodes", [])
    child_set = {child for node in nodes for child in node.get("children", [])}
    roots = [idx for idx in range(len(nodes)) if idx not in child_set]
    records = {}

    def walk(index: int, parent_world, index_path: str, name_path: str):
        node = nodes[index]
        name = node.get("name") or f"node_{index}"
        next_index_path = f"{index_path}/{index}" if index_path else str(index)
        next_name_path = f"{name_path}/{index}:{name}" if name_path else f"{index}:{name}"
        world = matmul(parent_world, trs_matrix(node))
        position = (world[0][3], world[1][3], world[2][3])
        center = None
        if "mesh" in node:
            center = mesh_center(gltf, node["mesh"], world)
        records[next_index_path] = {
            "index": index,
            "name": name,
            "path": next_name_path,
            "index_path": next_index_path,
            "world": world,
            "position": position,
            "center": center or position,
            "mesh": node.get("mesh"),
        }
        for child in node.get("children", []):
            walk(child, world, next_index_path, next_name_path)

    for root in roots:
        walk(root, identity(), "", "")
    return records


def compare(a_path: Path, b_path: Path, limit: int):
    a_nodes = collect_nodes(read_glb(a_path))
    b_nodes = collect_nodes(read_glb(b_path))
    rows = []
    for path, a in a_nodes.items():
        b = b_nodes.get(path)
        if not b:
            continue
        pos_delta = distance(a["position"], b["position"])
        center_delta = distance(a["center"], b["center"])
        rot_delta = rotation_delta_deg(a["world"], b["world"])
        score = max(pos_delta, center_delta) + rot_delta * 0.01
        if score <= 1e-7:
            continue
        rows.append({
            "name": a["name"],
            "path": path,
            "pos_delta": pos_delta,
            "center_delta": center_delta,
            "rot_delta": rot_delta,
            "from": a["center"],
            "to": b["center"],
            "vector": tuple(b["center"][i] - a["center"][i] for i in range(3)),
            "mesh": a["mesh"],
        })
    rows.sort(key=lambda row: max(row["pos_delta"], row["center_delta"]) + row["rot_delta"] * 0.01, reverse=True)
    print(f"Compare: {a_path.name} -> {b_path.name}")
    print(f"Matched nodes: {len(set(a_nodes) & set(b_nodes))}, changed: {len(rows)}")
    print()
    for row in rows[:limit]:
        vx, vy, vz = row["vector"]
        print(
            f"{row['name']} | move={row['center_delta']:.6g} "
            f"vector=({vx:.6g}, {vy:.6g}, {vz:.6g}) rot={row['rot_delta']:.3f}deg"
        )
        print(f"  path={row['path']}")


def main():
    parser = argparse.ArgumentParser(description="Compare two die bonding GLB assembly poses.")
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    compare(args.a, args.b, args.limit)


if __name__ == "__main__":
    main()
