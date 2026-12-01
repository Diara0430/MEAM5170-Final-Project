"""Convert downloaded Google Scanned Objects collision parts into compact convex-hull meshes.

Source: https://github.com/kevinzakka/mujoco_scanned_objects (MJCF conversion of Google Scanned
Objects, Downs et al., ICRA 2022, arXiv:2204.11918). Meshes CC-BY 4.0, XML MIT. Only the
``model_collision_*.obj`` convex parts were downloaded (into ``runs/scanned_raw/<name>/``). Only
``v x y z`` lines are parsed. For each object the union of the parts is reduced to its convex hull,
scaled so its longest bounding-box side is ``--size`` (70 mm by default, like the existing 64-84 mm
objects) and recentred on the solid hull's centroid, then written as a vertex-only OBJ in
``scene_setup/scanned_objects/``. MuJoCo collides with the convex hull of a mesh anyway, so concave
features (gaps between limbs) are not represented.

  python -m scene_setup.import_scanned --raw runs/scanned_raw
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

OUT = Path(__file__).resolve().parent / "scanned_objects"

# short name -> folder name in the source repository
OBJECTS = {
    "dog": "Dog", "elephant": "Elephant", "squirrel": "Squirrel", "lion": "Schleich_Lion_Action_Figure",
    "rhino": "Schleich_African_Black_Rhino", "triceratops": "Great_Dinos_Triceratops_Toy", "dino": "Dino_3",
    "android": "Android_Figure_Orange", "yoshi": "Nintendo_Yoshi_Action_Figure", "shark": "Shark",
    "dipper": "Cole_Hardware_Mini_Honey_Dipper", "hammer_ball": "HAMMER_BALL",
    "kong": "Kong_Puppy_Teething_Rubber_Small_Pink", "rattle": "BIRD_RATTLE", "ladybug": "LADYBUG_BEAD",
    "snail": "SNAIL_MEASURING_TAPE",
}


def read_vertices(path):
    points = []
    for line in path.read_text(encoding="ascii", errors="strict").splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0] == "v":
            points.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(points)


def centred(points):
    """Shift so the solid convex hull's centroid is the origin (as ``scene.rock_vertices``)."""
    hull = ConvexHull(points)
    inside = points[hull.vertices].mean(axis=0)
    tetra = points[hull.simplices] - inside
    volume = np.abs(np.einsum("ij,ij->i", tetra[:, 0], np.cross(tetra[:, 1], tetra[:, 2])))
    centroid = inside + (volume[:, None] * tetra.sum(axis=1) / 4).sum(axis=0) / volume.sum()
    return points - centroid


def convert(folder, size):
    parts = sorted(folder.glob("model_collision_*.obj"))
    if not parts:
        raise FileNotFoundError(folder)
    points = np.vstack([read_vertices(p) for p in parts])
    if not np.isfinite(points).all():
        raise ValueError(f"{folder.name}: non-finite vertex")
    hull = points[ConvexHull(points).vertices]
    hull = hull * (size / np.ptp(hull, axis=0).max())
    return centred(hull)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--size", type=float, default=.070)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for short, folder in OBJECTS.items():
        vertices = convert(args.raw / folder, args.size)
        extent = 1000 * np.ptp(vertices, axis=0)
        lines = [f"# {folder} (Google Scanned Objects, CC-BY 4.0): convex hull, longest side {1000*args.size:.0f} mm",
                 *(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices)]
        (OUT / f"{short}.obj").write_text("\n".join(lines) + "\n", encoding="ascii")
        print(f"{short:12s} {len(vertices):4d} hull vertices  extent mm {extent.round(1)}")


if __name__ == "__main__":
    main()
