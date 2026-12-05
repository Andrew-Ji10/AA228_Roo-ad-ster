"""Build the low-poly car mesh used in the GIFs from an STL model.

Usage:
    python examples/build_car_mesh.py path/to/Filled.STL [--cells 40] [--out assets/roadster_mesh.npz]

Reads a binary STL (x = length, y = up, z = width; nose at +x, as in the GrabCAD
2028 Tesla Roadster surface model), simplifies it by vertex clustering on a
grid (``--cells`` cells along the car's length), and saves it in body
coordinates (x forward, y left, z up, length 1) with a color class per face:
body, glass (upper cabin) or dark (tires / lower trim).

The output goes in assets/, which is git-ignored: third-party models usually
come with license terms that restrict redistributing derived meshes. If the
file is missing, the visualization falls back to its built-in procedural car.
"""

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BODY, GLASS, DARK = 0, 1, 2


def read_binary_stl(path: Path) -> np.ndarray:
    with open(path, "rb") as fh:
        fh.read(80)
        n = int(np.frombuffer(fh.read(4), "<u4")[0])
        record = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        data = np.frombuffer(fh.read(n * record.itemsize), record, count=n)
    return data["v"].astype(np.float64)  # (n, 3, 3)


def to_body_frame(triangles: np.ndarray) -> np.ndarray:
    """STL (x length, y up, z width) -> body (x forward, y left, z up), length 1, wheels on z = 0."""
    v = triangles.reshape(-1, 3)
    lo, hi = v.min(0), v.max(0)
    length = hi[0] - lo[0]
    body = np.stack([
        (v[:, 0] - (lo[0] + hi[0]) / 2) / length,
        (v[:, 2] - (lo[2] + hi[2]) / 2) / length,
        (v[:, 1] - lo[1]) / length,
    ], axis=1)
    return body.reshape(-1, 3, 3)


def cluster_simplify(triangles: np.ndarray, cells: int) -> np.ndarray:
    """Vertex-clustering decimation: snap vertices to a grid, merge, drop degenerate faces."""
    v = triangles.reshape(-1, 3)
    keys = np.floor(v * cells).astype(np.int64)
    _, cluster, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    cluster = cluster.ravel()
    centers = np.zeros((counts.size, 3))
    np.add.at(centers, cluster, v)
    centers /= counts[:, None]
    faces = cluster.reshape(-1, 3)
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[keep]
    _, unique_rows = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    return centers[faces[np.sort(unique_rows)]]


def classify(triangles: np.ndarray) -> np.ndarray:
    centroid = triangles.mean(axis=1)
    height = triangles[..., 2].max()
    kinds = np.full(len(triangles), BODY, dtype=np.int8)
    kinds[centroid[:, 2] < 0.22 * height] = DARK  # tires and lower trim
    cabin = (centroid[:, 2] > 0.72 * height) & (np.abs(centroid[:, 0]) < 0.30)
    kinds[cabin] = GLASS  # dark glass canopy
    return kinds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stl", type=Path)
    parser.add_argument("--cells", type=int, default=40, help="grid cells along the car length")
    parser.add_argument("--out", type=Path, default=ROOT / "assets" / "roadster_mesh.npz")
    args = parser.parse_args()

    triangles = to_body_frame(read_binary_stl(args.stl))
    simplified = cluster_simplify(triangles, args.cells)
    kinds = classify(simplified)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, triangles=simplified.astype(np.float32), kinds=kinds)
    half_width = simplified[..., 1].max()
    print(f"{len(triangles)} -> {len(simplified)} triangles "
          f"(glass {np.sum(kinds == GLASS)}, dark {np.sum(kinds == DARK)}); "
          f"half width {half_width:.3f}, height {simplified[..., 2].max():.3f} (length 1); saved {args.out}")


if __name__ == "__main__":
    main()
