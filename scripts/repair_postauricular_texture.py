"""Repair baked skin colour behind both pinnae on the current S2 surface."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse import load_npz

from audit_texture_repairs_v16 import polygon_mask
from raster_backend import RasterBackend
from repair_nostril_rim_texture import ASSETS, ROOT, SUB, digest, smoothstep


def build(out, source):
    out.mkdir(parents=True, exist_ok=True)
    before = np.asarray(Image.open(source).convert('RGB'))
    size = len(before)
    top = np.load(SUB / 'topology_l2.npz')
    tris = top['render_triangles']
    skin = top['render_triangle_material'] == 0
    uv = top['render_uv']
    faces = top['render_to_vertex'][tris]
    native_file = ASSETS / 'fitted-vertices.bin'
    vertices = load_npz(SUB / 'stencil_l2.npz') @ np.fromfile(native_file, '<f4').reshape(-1, 3)
    # Use the accepted root loop on the two lateral charts. Include all faces
    # touching the loop plus a conservatively dilated contact collar below.
    root = json.loads((ASSETS / 'scalp-appearance-v16.json').read_text())['pinna_root_uv']
    canonical = uv.copy()
    canonical[:, 0] = np.maximum(uv[:, 0], 1 - uv[:, 0])
    pinna = polygon_mask(canonical, np.array(root))
    rb = RasterBackend()
    near = skin & (np.abs(vertices[faces, 0]).min(axis=1) > .045)
    protected = rb.uv_mask(uv, tris[near & pinna[tris].any(axis=1)], size)
    allowed = rb.uv_mask(uv, tris[near], size) & ~rb.uv_mask(uv, tris[skin & ~near], size)
    after = before.copy()
    for side in [0, 1]:
        # A posteriorly offset oval follows the ear chart into the adjacent
        # scalp. Per-texel ownership and the anatomical collar clip this window.
        x0, x1 = (0, int(.35*size)) if side == 0 else (size-int(.35*size), size)
        y0, y1 = int(.19*size), int(.60*size)
        crop = np.s_[y0:y1, x0:x1]
        y, x = np.mgrid[y0:y1, x0:x1]
        u = np.minimum(x, size-1-x)/(size-1)
        row = y/(size-1)
        radius = np.hypot((u-.165)/.135, (row-.410)/.172)
        clearance = distance_transform_edt(~protected[crop])
        alpha = (smoothstep((1-radius)/.34) * smoothstep((clearance-10)/24)
                 * smoothstep(distance_transform_edt(allowed[crop])/160))
        # Sample the textured scalp above the ear. Keep broad colour variation
        # and fine grain while suppressing the donor's directional highlight.
        donor_y = (.194 + (row-.41)*.37)*(size-1)
        donor_x = (.23 + (u-.165)*.80)*(size-1)
        if side:
            donor_x = size-1-donor_x
        target = np.stack([map_coordinates(ch, [donor_y, donor_x], order=1)
                           for ch in before.transpose(2, 0, 1)], axis=2).astype('f4')
        low = gaussian_filter(target, (20, 20, 0))
        # Interpolate the base tone from an annulus of surrounding skin.
        # A coarse normalized convolution excludes both the old baked shadow
        # and the preserved dark pinna from the colour samples.
        stride = 8
        samples = ((radius > .72) & (clearance > 55) & allowed[crop])[::stride, ::stride]
        weights = gaussian_filter(samples.astype(float), 24)
        grid = np.mgrid[:y.shape[0], :y.shape[1]] / stride
        tone = []
        for ch in before[crop].transpose(2, 0, 1):
            values = gaussian_filter(ch[::stride, ::stride].astype(float)*samples, 24)
            tone.append(map_coordinates(values/weights.clip(1e-12), grid, order=1, mode='nearest'))
        target = np.stack(tone, axis=2) + .75*(target-low)
        after[crop] = np.rint(before[crop] + alpha[:,:,None]*(target-before[crop])).clip(0,255)
    changed = np.any(after != before, axis=2)
    assert changed.any() and not np.any(changed & (~allowed | protected))
    texture = out/'skin-postauricular.png'
    mask = out/'changed-texels.png'
    Image.fromarray(after).save(texture)
    Image.fromarray(changed).save(mask)
    report = dict(asset=texture.name, assetSha256=digest(texture), baselineTextureAsset=source.name,
                  baselineTextureSha256=digest(source), mappingGeometrySha256=digest(native_file),
                  changedTexels=int(changed.sum()), changedOnProtectedEarOrOutsideSkin=0,
                  changedMaskSha256=digest(mask), scope='Bilateral postauricular scalp colour and grain')
    (out/'postauricular-appearance.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT/'.work/postauricular')
    args = parser.parse_args()
    build(args.out, args.source)

