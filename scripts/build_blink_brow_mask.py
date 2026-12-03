"""Rebuild the signed native blending mask for rigid eyebrow motion during a blink."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, load_npz
from scipy.sparse.csgraph import dijkstra

from audit_face_details_v18 import RasterBackend, crop, eye_visibility

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / ".work/refine-v2/subdivision"
# Center of the visible neutral eyebrow pigment in the calibrated 512px front view.
BROWS = [
    [(184, 209), (194, 205.5), (204, 204), (213, 204.5), (224, 206.5),
     (235, 208.5), (246, 211), (258, 214.5)],
    [(291, 215), (302, 212), (313, 208), (325, 204.5), (337, 201.5),
     (346, 200.5), (355, 201.5), (366, 205)],
]


def build():
    assets = ROOT / "dist/assets"
    fit = json.loads((assets / "fitted.json").read_bytes())
    native = np.fromfile(assets / fit["verticesFile"], "<f4").reshape(-1, 3).astype(float)
    symmetry = json.loads((assets / fit["faceSymmetryFile"]).read_bytes())
    box = [178, 184, 370, 376]
    size = 768
    camera = crop(fit["cameras"][0], box, size)
    y, x = (np.indices((size, size)) + .5) / 4 - .5
    x += box[0]
    y += box[1]
    band = np.zeros((size, size), bool)
    for line in BROWS:
        xs, ys = np.array(line).T
        band |= (x >= xs[0]) & (x <= xs[-1]) & (abs(y - np.interp(x, xs, ys)) <= 6)
    controls = []
    rasterizer = RasterBackend()
    for level in range(3):
        top = dict(np.load(SUB / f"topology_l{level}.npz"))
        stencil = load_npz(SUB / f"stencil_l{level}.npz")
        material, faces, _ = eye_visibility(stencil @ native, top, camera, rasterizer, size)
        triangles = top["render_to_vertex"][top["render_triangles"]]
        vertices = np.unique(triangles[np.unique(faces[band & (material == 0)])])
        controls.extend(np.unique(stencil[vertices].indices))

    # All control points of a visible brow triangle must move together, including
    # its subdivision neighbors. Outside that core the motion decays along skin.
    donor = np.arange(len(native))
    donor[symmetry["recipients"]] = symmetry["donors"]
    core = np.flatnonzero(np.isin(donor, donor[np.unique(controls)]))
    tri = np.load(SUB / "topology_l0.npz")["triangles"]
    edges = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    i, j = edges.T
    lengths = np.linalg.norm(native[i] - native[j], axis=1)
    graph = csr_matrix((np.tile(lengths, 2), (np.r_[i, j], np.r_[j, i])), shape=(len(native), len(native)))
    distance = dijkstra(graph, indices=core, min_only=True)[donor]
    # Retain the calibrated moving lash margin below the brow on both sides.
    bindings = (ROOT / "dist/vendor/EyelashBindings.js").read_text(encoding="utf8")
    data = next(line for line in bindings.splitlines() if line.startswith("export const EYELASH_BINDINGS = "))
    arcs = json.loads(data.split(" = ", 1)[1].rstrip(";"))
    roots = np.unique([i for arc in arcs for row in arc["samples"] for i in row["root"]["indices"]])
    protect = np.flatnonzero(np.isin(donor, donor[roots]))
    if np.intersect1d(core, protect).size:
        raise ValueError("The eyebrow and lash supports overlap.")
    guard = dijkstra(graph, indices=protect, min_only=True)[donor]
    u = np.clip(1 - distance / .006, 0, 1)
    local = u > 0
    u[local] = np.minimum(u[local], guard[local] / (distance[local] + guard[local]))
    side = np.sign(native[:, 0] - symmetry["planeXMetres"])
    return np.rint(127 * side * u**2 * (3 - 2*u)).astype("i1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / ".work/brow-motion/reference-brow-mask.bin")
    path = parser.parse_args().out
    path.parent.mkdir(parents=True, exist_ok=True)
    build().tofile(path)
