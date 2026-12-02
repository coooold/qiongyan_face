"""Rebuild the bilateral side-view nostril correction from the frozen v20 head."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.sparse import eye, load_npz
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from bake_reference_texture import vertex_normals
from raster_backend import RasterBackend
from refine_nostril_ghost_v11 import hemispheric_visibility, laplacian
from repair_nostril_rim_texture import ASSETS, LABELS, ROOT, SUB, anchor_color, digest, rim_distance_mm, smoothstep

BASE = ROOT / 'scripts/data/v21/baseline-v20'
APERTURE = ROOT / 'scripts/data/v18/nose/final/aperture-support-v18.npz'
SKIN = 'skin-profile-nostril-v21.png'


def lower_posterior_rim(base, aperture):
    mm = base.astype(float) * 1000
    lateral = abs(mm[:, 0] - 1000 * aperture['plane_x_m'])
    y, z = mm[:, 1:].T
    support = aperture['mask'] ** .8 * smoothstep((lateral - 3.2) / 3.2)
    rear = np.exp(-.5 * (((z - 127.4) / 3.5)**2 + ((y - 257.25) / 2.3)**2))
    front = np.exp(-.5 * (((z - 134.5) / 2.4)**2 + ((y - 257.5) / 2)**2))
    pair = aperture['native_pair']
    target = support * (.42 * front - 1.45 * rear)
    target = (target + target[pair]) / 2

    # Across a folded rim, geodesic neighbours alone miss the opposing wall.
    # Bound local motion against the physical spacing, also at fixed controls.
    limited = target.copy()
    tree = cKDTree(mm)
    for i in np.flatnonzero(target):
        nearby = tree.query_ball_point(mm[i], 4)
        separation = np.linalg.norm(mm[nearby] - mm[i], axis=1)
        limit = np.min(abs(target[nearby]) + .48 * separation)
        limited[i] = np.sign(target[i]) * min(abs(target[i]), limit)
    result = base.copy()
    # An inward roll accompanies the downward turn. This was selected against
    # the frontal visible cup area as well as the calibrated side view.
    dy = .82 * (limited + limited[pair]) / 2
    result[:, 1] = (mm[:, 1] + dy) * .001
    result[:, 0] = (mm[:, 0] - 1.25 * abs(dy) * np.sign(mm[:, 0] - 1000 * aperture['plane_x_m'])) * .001
    assert np.array_equal(result[aperture['protected_native']], base[aperture['protected_native']])
    return result


def bake(native, before, aperture, out):
    labels = np.load(LABELS)
    top = np.load(SUB / 'topology_l2.npz')
    stencil = load_npz(SUB / 'stencil_l2.npz')
    v = stencil @ native
    normals = vertex_normals(v, top['triangles'])
    render_faces = top['render_triangles']
    faces = top['render_to_vertex'][render_faces]
    skin = top['render_triangle_material'] == 0
    mark = np.zeros(len(native))
    mark[labels['inside_native']] = 1
    distance = rim_distance_mm(v, faces[skin], stencil @ mark >= .5)
    pair = labels['l2_pair']
    ids = np.flatnonzero(abs(distance) < 6.8)
    raster = RasterBackend()
    visibility = hemispheric_visibility(v, faces, normals, ids, raster, 128)
    skin_faces = faces[skin]
    edges = np.unique(np.sort(np.concatenate([skin_faces[:, [0, 1]], skin_faces[:, [1, 2]],
                                              skin_faces[:, [2, 0]]]), axis=1), axis=0)
    L, boundary = laplacian(edges, v, ids, .85)
    for i, _, weight in boundary:
        np.add.at(visibility, i, weight)
    exposure = np.ones(len(v))
    exposure[ids] = spsolve(eye(len(ids)) + L, visibility)

    # Use the aperture's actual plane on each side to distinguish the shallow
    # wall from the deepest cup. Both terms are independent of viewing angle.
    plane = aperture['plane_x_m']
    folded = v.copy()
    folded[:, 0] = abs(v[:, 0] - plane) + plane
    depth = (folded - aperture['aperture_center_m']) @ aperture['aperture_axes'][2] * 1000
    facing = normals[:, 0] * np.sign(v[:, 0] - plane)
    shallow = .52 * smoothstep((3.5-depth)/3.8) * smoothstep((facing+.1)/.85)
    shallow *= smoothstep((3.1-distance)/2.1) * smoothstep((distance+4.5)/1.8)
    cavity = .86 * smoothstep((distance+4.5)/1.8) * smoothstep((3.8-distance)/2.2)
    reflectance = .33 + .67*exposure + .07*smoothstep((2-depth)/3)*smoothstep(facing)
    # Combine the two corrections on the welded mesh before rasterizing.
    fields = np.column_stack((.55*shallow, .45*cavity, .45*cavity*reflectance))
    fields[ids] = (fields[ids] + fields[pair[ids]]) / 2

    near = skin & np.any(abs(distance[faces]) < 7, axis=1)
    uv = top['render_uv']
    xy = uv * (len(before)-1)
    xy[:, 1] = (1-uv[:, 1]) * (len(before)-1)
    local = xy[render_faces[near]].reshape(-1, 2)
    origin = np.floor(local.min(0)).astype(int) - 70
    size = int(np.ceil(local.max(0)-origin).max()) + 71
    pixel_uv = (xy-origin)/(size-1)
    pixel_uv[:, 1] = 1-pixel_uv[:, 1]
    band, weights, owned = raster.uv_surface(
        np.repeat(distance[:, None], 3, axis=1), fields, faces[near], pixel_uv, render_faces[near], size)
    x, y = origin
    crop = np.s_[y:y+size, x:x+size]
    pixels = before[crop].astype(float)
    color = anchor_color(pixels, owned & (band[:, :, 0] > 3.5) & (band[:, :, 0] < 6))
    bounce, amount, lit = np.moveaxis(weights, -1, 0)[:, :, :, None]
    after = before.copy()
    after[crop] = np.rint(pixels + bounce*np.maximum(0, color-pixels) + lit*color - amount*pixels).clip(0, 255)
    changed = np.any(after != before, axis=2)
    unrelated = raster.uv_mask(pixel_uv, render_faces[skin & ~near], size)
    assert changed.sum() == changed[crop].sum() and not (changed[crop] & (~owned | unrelated)).any()
    Image.fromarray(after).save(out / SKIN)
    Image.fromarray(changed).save(out / 'changed-texels.png')

    # Verify the actual quantized atlas at paired surface points, including UV copies.
    rid = np.unique(render_faces[near])
    wid = top['render_to_vertex'][rid]
    delta = (after[crop] - pixels).transpose(2, 0, 1)
    samples = np.column_stack([map_coordinates(channel, (xy[rid]-origin).T[::-1], order=1) for channel in delta])
    surface = np.zeros_like(v, dtype=float)
    np.add.at(surface, wid, samples)
    surface /= np.bincount(wid, minlength=len(v)).clip(min=1)[:, None]
    error = np.abs(surface[ids] - surface[pair[ids]]).max(axis=1)
    return {'changedTexels': int(changed.sum()), 'changedOutsideNasalSkinUV': 0,
            'maxPairedSurfaceCorrectionErrorRGB': float(error.max()),
            'p95PairedSurfaceCorrectionErrorRGB': float(np.percentile(error, 95)),
            'maskSha256': digest(out/'changed-texels.png')}


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    fit = json.loads((BASE/'fitted.json').read_bytes())
    release = json.loads((ROOT/'scripts/data/v20/release-v20.json').read_bytes())['sha256']
    inputs = [BASE/fit['verticesFile'], BASE/fit['displacementFile'], ASSETS/fit['textureFile'],
              ASSETS/'gnm_head_uvs.bin', ASSETS/'gnm_head_web.bin.gz']
    assert all(digest(p) == release['dist/assets/'+p.name] for p in inputs)
    aperture = np.load(APERTURE)
    base, bind = [np.fromfile(p, '<f4').reshape(-1, 3) for p in inputs[:2]]
    result = lower_posterior_rim(base, aperture)
    delta = result.astype(float) - base
    result.tofile(out/'fitted-vertices.bin')
    (bind.astype(float)+delta).astype('<f4').tofile(out/'fitted-displacement.bin')
    texture = bake(result, np.asarray(Image.open(inputs[2]).convert('RGB')), aperture, out)
    report = {'baselineRevision': fit['modelRevision'], 'changedControls': int(np.any(delta, axis=1).sum()),
              'maxNativeDisplacementMm': float(np.linalg.norm(delta, axis=1).max()*1000),
              'baselineSha256': {p.name: digest(p) for p in inputs},
              'candidateSha256': {k: digest(out/k) for k in ['fitted-vertices.bin','fitted-displacement.bin', SKIN]},
              'apertureSupportSha256': digest(APERTURE), 'texture': texture}
    (out/'profile-nostril-v21.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'.work/profile-nostril-v21')
    build(parser.parse_args().out)
