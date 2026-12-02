#!/usr/bin/env python3
"""Continuous reference-derived appearance on the true native nasal interior.

The final anatomical cavity is not observed by the six source photographs.
Projecting bright outer-nose pixels onto its deep walls creates false evidence.
This pass replaces that noisy confidence switch with a smooth surface-distance
field. The real rim and every noninterior texel keep the preceding atlas.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.sparse import coo_matrix, load_npz
from scipy.sparse.csgraph import dijkstra

from raster_backend import RasterBackend
from reproject_local_appearance_v8 import native_array, smooth5, source_cavity_tone


ROOT = Path(__file__).resolve().parents[1]


def source_rim_tone(reference):
    windows = [(0, (252, 288, 303, 306)), (1, (151, 290, 201, 309)),
               (2, (69, 284, 115, 308)), (4, (371, 273, 421, 298)),
               (5, (304, 279, 356, 305))]
    samples = []
    for j, (x0, y0, x1, y1) in windows:
        im = reference[j//3*512+y0:j//3*512+y1, j%3*512+x0:j%3*512+x1]
        dark = np.zeros(im.shape[:2], bool)
        dark.ravel()[np.argsort(im.mean(2), axis=None)[:10]] = True
        edge = binary_dilation(dark, iterations=1) & ~dark
        samples.append(im[edge])
    return np.median(np.concatenate(samples), axis=0).astype(np.float32)


def interior_distance(vertices, faces, inside):
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    boundary = np.unique(edges[inside[edges[:, 0]] != inside[edges[:, 1]]])
    boundary = boundary[inside[boundary]]
    e = edges[np.all(inside[edges], axis=1)]
    lengths = np.linalg.norm(vertices[e[:, 0]]-vertices[e[:, 1]], axis=1)
    G = coo_matrix((np.r_[lengths, lengths], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(vertices), len(vertices))).tocsr()
    distance = dijkstra(G, indices=boundary, min_only=True, directed=False, limit=.04)
    distance[~inside | ~np.isfinite(distance)] = 0
    return distance.astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', required=True)
    p.add_argument('--nose-support', required=True)
    p.add_argument('--input-atlas', required=True)
    p.add_argument('--subdivision', default=str(ROOT/'.work/refine-v2/subdivision'))
    p.add_argument('--model', default='/workspace/scratch/db364e367d4a/research/gnm_web_arrays.npz')
    p.add_argument('--out', required=True)
    p.add_argument('--rim-preserve-mm', type=float, default=1.)
    p.add_argument('--depth-start-mm', type=float, default=.75)
    p.add_argument('--depth-transition-mm', type=float, default=4.5)
    a = p.parse_args(); start = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fit = np.load(a.fit); native = fit['vertices'].astype(np.float32)
    support = np.load(a.nose_support)
    inside = native_array(support, 'inside_native', len(native)) > .5
    model = np.load(a.model)
    if np.any(inside & (model['component_id'] != 0)):
        raise ValueError('True nasal interior must remain material0 skin component')
    distance = interior_distance(native, model['triangles'], inside)
    S = load_npz(Path(a.subdivision)/'stencil_l2.npz')
    top = np.load(Path(a.subdivision)/'topology_l2.npz')
    v = np.asarray(S@native, np.float32)
    fraction = np.asarray(S@inside.astype(float)).ravel()
    dist = np.asarray(S@distance).ravel()
    uv, tri = top['render_uv'], top['render_triangles']
    faces, mat = top['render_to_vertex'][tri], top['render_triangle_material']
    select = (mat == 0) & (fraction[faces].max(1) > 1e-8)
    before = np.asarray(Image.open(a.input_atlas).convert('RGB'))
    size = before.shape[0]
    rb = RasterBackend()
    pm, attrs, valid = rb.uv_surface(v, np.column_stack([fraction, dist, dist]), faces[select], uv, tri[select], size)
    yy, xx = np.nonzero(valid)
    inside_fraction = np.clip(attrs[yy, xx, 0], 0, 1)
    dist_m = np.maximum(attrs[yy, xx, 1], 0)
    del pm, attrs
    reference = np.asarray(Image.open(ROOT/'dist/assets/reference.png').convert('RGB'))
    deep = source_cavity_tone(reference)
    rim = source_rim_tone(reference)
    depth_mix = smooth5((dist_m*1000-a.depth_start_mm)/a.depth_transition_mm)
    tone = rim[None]*(1-depth_mix[:, None])+deep[None]*depth_mix[:, None]
    # Topological inside and a physical rim transition are smooth. Crucially,
    # neither is gated by per-texel source visibility or RGB classification.
    alpha = smooth5(inside_fraction)*smooth5(dist_m*1000/a.rim_preserve_mm)
    old = before[yy, xx].astype(np.float32)
    after = np.rint(np.clip(old*(1-alpha[:, None])+tone*alpha[:, None], 0, 255)).astype(np.uint8)
    result = before.copy(); result[yy, xx] = after
    changed = np.any(result != before, axis=2)
    if np.any(changed & ~valid):
        raise AssertionError('Noninterior pixels changed')
    png = out/'skin-reference-v8.png'
    Image.fromarray(result).save(png, optimize=True)
    amap = np.zeros(valid.shape, np.float32); amap[yy, xx] = alpha
    Image.fromarray(np.rint(amap*255).astype(np.uint8)).save(out/'nostril-continuous-alpha.png')
    np.savez_compressed(out/'nostril-continuous-field.npz', rows=yy, cols=xx, inside_fraction=inside_fraction,
                        distance_m=dist_m, alpha=alpha, depth_mix=depth_mix, continuous_tone=tone)
    meta_path = Path(a.input_atlas).with_suffix('.json')
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    correction = {
        'method': __doc__, 'input_atlas': a.input_atlas,
        'input_atlas_sha256': hashlib.sha256(Path(a.input_atlas).read_bytes()).hexdigest(),
        'native_inside_count': int(inside.sum()), 'native_inside_ids': np.flatnonzero(inside).tolist(),
        'material': 0, 'source_region_id': 255,
        'selected_l2_faces': int(select.sum()), 'interior_uv_texels': int(valid.sum()),
        'changed_interior_texels': int(changed.sum()), 'changed_outside_interior': int((changed & ~valid).sum()),
        'rim_preserve_mm': a.rim_preserve_mm, 'depth_start_mm': a.depth_start_mm,
        'depth_transition_mm': a.depth_transition_mm, 'source_rim_rgb': rim.tolist(), 'source_deep_rgb': deep.tolist(),
        'source_tone_estimation': 'Deep tone:35th percentile of50 actual dark-arc pixels from five source views. Rim tone:median RGB in their one-pixel surrounding rings.',
        'not_used': ['per-texel best_observation gating', 'bright outer-nose pixels as deep interior evidence', 'image-space paint/discs', 'geometry changes'],
        'scope': 'Only exact147-control native nasal-interior support, evaluated on actual S2. The1mm rim transition retains the original neighboring color. Ears, outer nasal skin, lips, eyes, jaw and underside use the input atlas unchanged.',
        'limitation': 'The supplied images do not observe the deep inferior nasal walls. This is a continuous reference-derived color completion, not recovered interior photographic detail.',
        'duration_seconds': round(time.time()-start, 3),
    }
    metadata['pre_nostril_texture_sha256'] = metadata.get('texture_sha256')
    metadata['texture_sha256'] = hashlib.sha256(png.read_bytes()).hexdigest()
    metadata['pre_nostril_changed_texels'] = metadata.get('changed_texels')
    base_path = Path(metadata.get('base_texture', a.input_atlas))
    base = np.asarray(Image.open(base_path).convert('RGB'))
    metadata['changed_texels'] = int(np.any(result != base, axis=2).sum())
    metadata['cavity_gradient'] = 'Superseded by the continuous_nostril_completion field below. Source-visibility confidence no longer switches deep-interior colors.'
    metadata['continuous_nostril_completion'] = correction
    metadata['final_selection'] = 'Base local ear/nose projection plus continuous true-interior completion; experimental coherent-ear variant excluded.'
    (out/'skin-reference-v8.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'out': str(out), 'texture_sha256': metadata['texture_sha256'], **correction}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
