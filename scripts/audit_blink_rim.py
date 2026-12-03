"""Measure the same lower-lid surface sections throughout a reference blink."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from audit_face_details_v18 import RasterBackend, crop, eye_visibility, project

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / ".work/refine-v2/subdivision"


def read_native(path):
    return np.fromfile(path, "<f4").reshape(-1, 3).astype(float)


def sections(rest, top, stencil, camera):
    # Sample at half-pixel spacing in the original 512px front view. Cast rays
    # once in neutral, then follow those exact triangles and barycentric points.
    box = [185, 207, 365, 387]
    size = 900
    scale = size / (box[2] - box[0])
    mat, face_id, bary = eye_visibility(stencil @ rest, top, crop(camera, box, size), RasterBackend(), size)
    faces = top["render_to_vertex"][top["render_triangles"]]
    for x in np.r_[np.arange(205, 246, .5), np.arange(306, 346, .5)]:
        col = round((x + .5 - box[0]) * scale - .5)
        aperture = np.flatnonzero(np.isin(mat[:, col], [4, 5, 6]))
        if not len(aperture):
            continue
        rows = aperture[-1] + np.rint(np.arange(2, 16, .5) * scale).astype(int)
        if np.any(mat[rows, col] != 0):
            continue
        yield faces[face_id[rows, col]], bary[rows, col]


def relief(points, front):
    chord = points[-1] - points[0]
    normal = front - chord * (chord @ front) / (chord @ chord)
    return (points - points[0]) @ (normal / np.linalg.norm(normal))


def measure(rest, poses, camera):
    top = dict(np.load(SUB / "topology_l2.npz"))
    stencil = load_npz(SUB / "stencil_l2.npz")
    surfaces = {label: stencil @ data for label, data in poses.items()}
    neutral = stencil @ rest
    samples = list(sections(rest, top, stencil, camera))
    front = np.asarray(camera["R"])[2]
    result = {}
    for label, surface in surfaces.items():
        heights, down, rise = [], [], []
        for faces, weights in samples:
            before = np.einsum("ijk,ij->ik", neutral[faces], weights)
            after = np.einsum("ijk,ij->ik", surface[faces], weights)
            crest = np.argmax(relief(before, front))
            down.append((project(after, camera) - project(before, camera))[crest, 1])
            rise.append(1000 * (after - before)[crest, 1])
            heights.append(1000 * np.max(relief(after, front)))
        result[label] = {
            "sectionCount": len(samples),
            "medianReliefMm": float(np.median(heights)),
            "medianScreenDownPx": float(np.median(down)),
            "maximumScreenDownPx": float(np.max(down)),
            "minimumAnatomicalRiseMm": float(np.min(rise)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path,
                        help="Directory produced by export_face_detail_runtime_v18.mjs.")
    parser.add_argument("--browser", type=Path,
                        help="Optional browser native captures named blink0.bin, blink50.bin and blink100.bin.")
    args = parser.parse_args()
    assets = ROOT / "dist/assets"
    camera = json.loads((assets / "fitted.json").read_bytes())["cameras"][0]
    rest = read_native(args.runtime / "neutral-native-ungazed.bin")
    old = read_native(args.runtime / "blinkFull-native-ungazed.bin")
    full = old + read_native(assets / "reference-blink-rim.bin")
    brow_mask = np.fromfile(assets / "reference-brow-mask.bin", "i1").astype(float)
    rigid_brow = rest.copy()
    rigid_brow[:, 0] += np.sign(brow_mask) * .00011
    rigid_brow[:, 1] -= .000065
    full += np.abs(brow_mask[:, None]) / 127 * (rigid_brow - full)
    # The current production blink holds the nasal bridge at the neutral shape
    # after the rigid brow correction and before independent manual edits.
    fit = json.loads((assets / "fitted.json").read_bytes())
    plane = json.loads((assets / fit["faceSymmetryFile"]).read_bytes())["planeXMetres"]
    skin = np.load(ROOT / ".work/refine-v2/subdivision/topology_l0.npz")["component_id"] == 0
    def smooth(value, low, high):
        t = np.clip((value-low)/(high-low), 0, 1)
        return t*t*(3-2*t)
    bridge = skin*(1-smooth(abs(rest[:, 0]-plane), .012, .018))*smooth(rest[:, 2], .077, .096)
    bridge *= smooth(rest[:, 1], .245, .262)*(1-smooth(rest[:, 1], .323, .340))
    full += bridge[:, None]*(rest-full)
    poses = {"neutral": rest, "previousFull": old}
    for pct in [0, 50, 100]:
        predicted = rest + pct / 100 * (full - rest)
        actual = read_native(args.browser / f"blink{pct}.bin") if args.browser else predicted
        if not np.allclose(actual, predicted, rtol=0, atol=1e-7):
            raise ValueError(f"Browser and native reconstruction differ at {pct}%.")
        poses[f"current{pct}"] = actual
    result = measure(rest, poses, camera)
    for pct in [0, 50, 100]:
        row = result[f"current{pct}"]
        if row["maximumScreenDownPx"] > .05 or row["minimumAnatomicalRiseMm"] < -.03:
            raise ValueError(f"Under-eye ridge moved down at {pct}%: {row}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
