"""Repair the baked nostril rim on the v19 S2 surface. Outputs a candidate and its exact pixel mask."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix, load_npz
from scipy.sparse.csgraph import dijkstra

from raster_backend import RasterBackend

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'dist/assets'
SUB = ROOT / '.work/refine-v2/subdivision'
SOURCE = ASSETS / 'skin-reference-v18.png'
OUTPUT = 'skin-nostril-rim-v19.png'
LABELS = ROOT / 'scripts/data/v10/nose/final/nose-support.npz'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rim_distance_mm(positions, faces, inside):
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                                              faces[:, [2, 0]]]), axis=1), axis=0)
    a, b = edges.T
    length = np.linalg.norm(positions[a] - positions[b], axis=1) * 1000
    graph = coo_matrix((np.r_[length, length], (np.r_[a, b], np.r_[b, a])),
                       shape=(len(positions), len(positions))).tocsr()
    rim = np.unique(edges[inside[a] != inside[b]])
    distance = dijkstra(graph, directed=False, indices=rim, min_only=True, limit=10)
    return np.minimum(distance, 11) * np.where(inside, -1, 1)


def smoothstep(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def anchor_color(pixels, samples):
    weights = gaussian_filter(samples.astype(float), 17)
    rgb = gaussian_filter(pixels * samples[:, :, None], (17, 17, 0))
    return rgb / np.maximum(weights[:, :, None], 1e-9)


def build(out):
    source_hashes = json.loads((ROOT / 'scripts/data/v19/release-v19.json').read_text())['sha256']
    native_file = ASSETS / 'fitted-vertices.bin'
    for path in (SOURCE, native_file, ASSETS / 'gnm_head_uvs.bin', ASSETS / 'gnm_head_web.bin.gz'):
        if digest(path) != source_hashes[path.relative_to(ROOT).as_posix()]:
            raise ValueError(f'Unexpected v19 source: {path}')

    before = np.asarray(Image.open(SOURCE).convert('RGB'))
    native = np.fromfile(native_file, '<f4').reshape(-1, 3)
    stencil = load_npz(SUB / 'stencil_l2.npz')
    positions = stencil @ native
    labels = np.load(LABELS)
    native_inside = np.zeros(len(native))
    native_inside[labels['inside_native']] = 1
    top = np.load(SUB / 'topology_l2.npz')
    skin_uv_faces = top['render_triangles'][top['render_triangle_material'] == 0]
    to_welded = top['render_to_vertex']
    skin_faces = to_welded[skin_uv_faces]
    distance = rim_distance_mm(positions, skin_faces, stencil @ native_inside >= .5)
    near = (np.abs(distance[skin_faces]) < 8).any(axis=1)

    # Translate the original UVs into a small raster with the same texel scale.
    # Geometry and skin-material ownership define support at every texel.
    uv = top['render_uv']
    xy = uv * (len(before) - 1)
    xy[:, 1] = (1 - uv[:, 1]) * (len(before) - 1)
    local_xy = xy[skin_uv_faces[near]].reshape(-1, 2)
    origin = np.floor(local_xy.min(axis=0)).astype(int) - 70
    size = int(np.ceil(local_xy.max(axis=0) - origin).max()) + 71
    x, y = origin
    crop = np.s_[y:y+size, x:x+size]
    pixels = before[crop].astype(float)
    window_uv = (xy - origin) / (size - 1)
    window_uv[:, 1] = 1 - window_uv[:, 1]
    backend = RasterBackend()
    _, fields, owned = backend.uv_surface(
        positions, np.repeat(distance[:, None], 3, axis=1),
        skin_faces[near], window_uv, skin_uv_faces[near], size)
    d = fields[:, :, 0]
    # The two anchors come from the nearby exposed skin and the actual recessed cup.
    exposed = anchor_color(pixels, owned & (d >= 4) & (d <= 6.5))
    recessed = anchor_color(pixels, owned & (d <= -1.6))
    smoothed_distance = gaussian_filter(np.where(owned, d, 11), 3)
    transition = smoothstep((smoothed_distance + 2) / 5)
    target = recessed + (exposed - recessed) * transition[:, :, None]
    target = .70 * target + .30 * gaussian_filter(pixels, (9, 9, 0))
    blend = owned * smoothstep(d + 2.3) * smoothstep(4.8 - d)
    after = before.copy()
    after[crop] = np.rint(pixels + (target - pixels) * blend[:, :, None]).clip(0, 255)
    changed = np.any(after != before, axis=2)
    forbidden = backend.uv_mask(window_uv, skin_uv_faces[~near], size)
    assert changed.any() and not (changed[crop] & ((blend == 0) | forbidden)).any()
    assert changed.sum() == changed[crop].sum()

    # Compare the actual texture correction through corresponding welded points.
    render_ids = np.unique(skin_uv_faces[near])
    delta = after[crop].astype(float) - pixels
    sample_xy = (xy[render_ids] - origin).T[::-1]
    samples = np.column_stack([map_coordinates(c, sample_xy, order=1) for c in delta.transpose(2, 0, 1)])
    welded = to_welded[render_ids]
    totals = np.zeros_like(positions, dtype=float)
    np.add.at(totals, welded, samples)
    totals /= np.bincount(welded, minlength=len(positions)).clip(min=1)[:, None]
    ids = np.unique(welded[(distance[welded] > -2.3) & (distance[welded] < 4.8)])
    mirror_error = np.max(np.abs(totals[ids] - totals[labels['l2_pair'][ids]]), axis=1)

    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(after).save(out / OUTPUT)
    mask_path = out / 'changed-texels.png'
    Image.fromarray(changed).save(mask_path)
    report = {
        'method': 'Interpolate local skin and recess samples across the signed geodesic rim band in skin-material S2 UVs.',
        'geometrySha256': digest(native_file), 'baselineAtlasSha256': digest(SOURCE),
        'atlasSha256': digest(out / OUTPUT), 'changedTexels': int(changed.sum()),
        'signedRimDistanceMm': [-2.3, 4.8], 'changedOutsideBand': 0,
        'changedOnUnrelatedSkinFaces': 0, 'changedMaskSha256': digest(mask_path),
        'nostrilLabelsSha256': digest(LABELS),
        'mirrorCorrectionMaxChannelErrorP95': float(np.percentile(mirror_error, 95)),
        'mirrorCorrectionMaxChannelErrorMax': float(mirror_error.max()),
    }
    (out / 'nostril-rim-appearance.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / '.work/nostril-rim-reproduction')
    build(parser.parse_args().out)
