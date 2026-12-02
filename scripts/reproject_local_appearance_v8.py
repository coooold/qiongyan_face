#!/usr/bin/env python3
"""Local ear/nose appearance on the final merged L2 surface.

Uses original reference pixels, strict supersampled depth visibility, and local
native color support interpolated through Catmull-Clark stencils. The old whole-face
semantic warp is deliberately not used in these small folds. Unknown ear skin
is filled continuously within the local UV support; deep, unobserved nostril
walls use a separately documented reference-derived cavity tone. Every texel
outside the documented color support is copied byte-for-byte from the v6 atlas.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.sparse import coo_matrix, load_npz
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import cg

from bake_reference_texture import foreground, vertex_normals, oral_uv_island
from raster_backend import RasterBackend


ROOT = Path(__file__).resolve().parents[1]


def smooth5(x):
    t = np.clip(x, 0, 1)
    return t*t*t*(10-15*t+6*t*t)


def native_array(data, key, count, indices=False):
    a = np.asarray(data[key])
    if indices or (a.ndim == 1 and len(a) not in (count, 12466)):
        result = np.zeros(count, np.float32)
        result[a.astype(int)] = 1
        return result
    result = np.zeros(count, np.float32)
    result[:len(a)] = a
    return result


def interior_depth_weight(vertices, faces, inside):
    """Smooth measured-surface distance from the rim, not a painted image disc."""
    inside = inside > .5
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges = np.unique(edges, axis=0)
    crossing = inside[edges[:, 0]] != inside[edges[:, 1]]
    boundary = np.unique(edges[crossing])
    boundary = boundary[inside[boundary]]
    if not len(boundary):
        return np.zeros(len(vertices), np.float32)
    e = edges[np.all(inside[edges], axis=1)]
    lengths = np.linalg.norm(vertices[e[:, 0]]-vertices[e[:, 1]], axis=1)
    graph = coo_matrix((np.r_[lengths, lengths], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(vertices), len(vertices))).tocsr()
    distance = dijkstra(graph, indices=boundary, directed=False, min_only=True, limit=.025)
    # A long transition avoids turning the visible vestibule into a flat brown
    # polygon. Its reliable source colors are protected separately below.
    weight = smooth5((distance-.00075)/.0045)
    weight[~inside | ~np.isfinite(distance)] = 0
    return weight.astype(np.float32)


def expand_ear_color_support(vertices, faces, weight, regions):
    """Erase old displaced rim/helix footprints within a narrow color collar.

    Geometry support was intentionally tapered inside the old texture footprint.
    That support is unsuitable as a color hard boundary: it leaves ghost rims.
    This expansion has its own fixed physical distance and face protection.
    """
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    lengths = np.linalg.norm(vertices[edges[:, 0]]-vertices[edges[:, 1]], axis=1)
    graph = coo_matrix((np.r_[lengths, lengths], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(len(vertices), len(vertices))).tocsr()
    seeds = np.flatnonzero(weight > .02)
    distance = dijkstra(graph, directed=False, indices=seeds, min_only=True, limit=.008)
    extended = 1-smooth5((distance-.0015)/.004)
    extended[~np.isfinite(distance)] = 0
    extended = np.maximum(weight, extended)
    # Actual lips, eyelids, eyes/oral objects, and the accepted central chin and
    # front neck are protected. Ear lobule is not confused with the old broad
    # spatial jaw ROI that mistakenly included part of the ear.
    protected = np.isin(regions, [6, 7, 17, 18])
    protected |= (np.abs(vertices[:, 0]) < .058) & (vertices[:, 1] < .245) & (vertices[:, 2] > .040)
    protected[12466:] = True
    extended[protected] = 0
    return extended.astype(np.float32), {
        'original_nonzero_controls': int((weight>1e-6).sum()),
        'extended_nonzero_controls': int((extended>1e-6).sum()),
        'full_color_collar_mm': 1.5, 'additional_C2_fade_mm': 4.,
        'new_native_controls': np.flatnonzero((extended>1e-6) & (weight<=1e-6)).tolist(),
        'reason': 'Remove old/new helix footprint ghosts and adjacent small head-skin artifacts; geometry support is not a color edit boundary.',
    }


def complete_local(field, known, domain):
    """Dirichlet harmonic fill only where no source sample observes the surface."""
    unknown = domain & ~known
    if not unknown.any():
        return field, {'unknown_texels': 0, 'cg_status': [0, 0, 0]}
    yy, xx = np.nonzero(unknown)
    index = np.full(unknown.shape, -1, np.int32)
    index[yy, xx] = np.arange(len(yy))
    rows = [np.arange(len(yy))]
    cols = [np.arange(len(yy))]
    vals = [np.full(len(yy), 4., np.float64)]
    rhs = np.zeros((len(yy), 3), np.float64)
    h, w = unknown.shape
    for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        ny, nx = np.clip(yy+dy, 0, h-1), np.clip(xx+dx, 0, w-1)
        ni = index[ny, nx]
        free = ni >= 0
        rows.append(np.flatnonzero(free)); cols.append(ni[free]); vals.append(np.full(free.sum(), -1.))
        rhs[~free] += field[ny[~free], nx[~free]]
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(yy), len(yy))).tocsr()
    statuses = []
    for c in range(3):
        solved, status = cg(A, rhs[:, c], x0=field[yy, xx, c], rtol=2e-5, atol=0, maxiter=800)
        field[yy, xx, c] = solved
        statuses.append(int(status))
    return field, {'unknown_texels': int(unknown.sum()), 'cg_status': statuses}


def source_cavity_tone(ref):
    windows = [(0, (252, 288, 303, 306)), (1, (151, 290, 201, 309)),
               (2, (69, 284, 115, 308)), (4, (371, 273, 421, 298)),
               (5, (304, 279, 356, 305))]
    samples = []
    for j, (x0, y0, x1, y1) in windows:
        tile = ref[j//3*512:(j//3+1)*512, j%3*512:(j%3+1)*512]
        p = tile[y0:y1, x0:x1].reshape(-1, 3).astype(float)
        samples.append(p[np.argsort(p.mean(1))[:10]])
    # Darkest measured arc pixels; no external imagery or synthetic fine detail.
    return np.percentile(np.concatenate(samples), 35, axis=0).astype(np.float32)


def continuous_visible_depth(backend, projected, faces, sample_xy, own_depth, active, size):
    """Evaluate covering triangles at the true continuous source coordinate.

    Bilinear interpolation of a z-buffer across a helix/nostril depth jump
    invents a nearer surface. It rejected front-facing samples and produced
    dashed color traces. Supersampling finds candidate triangles; exact
    barycentric containment/depth rejects a neighbor that does not cover the
    sample. The known UV point is itself a surface, hence own_depth is the
    valid lower bound when a very small triangle misses raster centers.
    """
    pp = projected.copy()
    pp[:, :2] += .5  # hits centers -> integer-index supersampled camera.
    depth, face_map, bary = backend.hits(pp, faces, size)
    del depth, bary, pp
    result = own_depth.copy()
    which = np.flatnonzero(active)
    if not len(which):
        return result
    xy = sample_xy[which]
    lx, ly = np.floor(xy[:, 0]).astype(int), np.floor(xy[:, 1]).astype(int)
    best = own_depth[which].copy()
    for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        ix, iy = np.clip(lx+dx, 0, size-1), np.clip(ly+dy, 0, size-1)
        fi = face_map[iy, ix]
        valid = fi >= 0
        if not valid.any():
            continue
        use = np.flatnonzero(valid)
        f = projected[faces[fi[use]]].astype(np.float64)
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        x, y = xy[use, 0], xy[use, 1]
        den = (b[:, 1]-c[:, 1])*(a[:, 0]-c[:, 0])+(c[:, 0]-b[:, 0])*(a[:, 1]-c[:, 1])
        safe = np.abs(den) > 1e-12
        den = np.where(safe, den, 1.)
        u = ((b[:, 1]-c[:, 1])*(x-c[:, 0])+(c[:, 0]-b[:, 0])*(y-c[:, 1]))/den
        v = ((c[:, 1]-a[:, 1])*(x-c[:, 0])+(a[:, 0]-c[:, 0])*(y-c[:, 1]))/den
        w = 1-u-v
        covered = safe & (u >= -1e-4) & (v >= -1e-4) & (w >= -1e-4)
        z = u*a[:, 2]+v*b[:, 2]+w*c[:, 2]
        best[use[covered]] = np.maximum(best[use[covered]], z[covered])
    result[which] = best
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', required=True, help='Final merged ear+nose native texture_inputs.npz')
    p.add_argument('--ear-support', required=True)
    p.add_argument('--nose-support', required=True)
    p.add_argument('--base-texture', default=str(ROOT/'dist/assets/skin-reference-v6.png'))
    p.add_argument('--subdivision', default=str(ROOT/'.work/refine-v2/subdivision'))
    p.add_argument('--model', default='/workspace/scratch/db364e367d4a/research/gnm_web_arrays.npz')
    p.add_argument('--out', required=True)
    p.add_argument('--depth-scale', type=int, default=4)
    p.add_argument('--depth-tolerance', type=float, default=.3, help='Source pixel units; baseline legacy bake used3px.')
    p.add_argument('--ear-profile-weight', type=float, default=4.)
    p.add_argument('--nostril-prior-strength', type=float, default=1.)
    p.add_argument('--coherent-ear-lighting', action='store_true', help='Use coherent profile color on visible rolled helix, with a separate measured three-quarter attachment-color transition.')
    a = p.parse_args()
    start = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fit = np.load(a.fit); native = fit['vertices'].astype(np.float32)
    S = load_npz(Path(a.subdivision)/'stencil_l2.npz')
    top = np.load(Path(a.subdivision)/'topology_l2.npz')
    vertices = np.asarray(S@native, np.float32)
    uv, tri = top['render_uv'], top['render_triangles']
    faces = top['render_to_vertex'][tri]
    mats = top['render_triangle_material']
    es, ns = np.load(a.ear_support), np.load(a.nose_support)
    ear_native = native_array(es, 'appearance_weight', len(native))
    nose_native = native_array(ns, 'appearance_weight', len(native))
    inside_native = native_array(ns, 'inside_native', len(native))
    model = np.load(a.model)
    ear_native, collar_info = expand_ear_color_support(native, model['triangles'], ear_native, model['region_id'])
    cavity_native = interior_depth_weight(native, model['triangles'], inside_native)
    ea = np.clip(np.asarray(S@ear_native).ravel(), 0, 1)
    na = np.clip(np.asarray(S@nose_native).ravel(), 0, 1)
    ca = np.clip(np.asarray(S@cavity_native).ravel(), 0, 1)
    if np.any((ear_native[12466:] > 0) | (nose_native[12466:] > 0)):
        raise ValueError('Appearance support may not include eye or oral components.')
    alpha_vertices = np.maximum(ea, na)
    skin = mats == 0
    oral = np.zeros(len(faces), bool)
    oral[skin] = oral_uv_island(uv, tri[skin])
    selected = skin & ~oral & (alpha_vertices[faces].max(1) > 1e-6)
    base = np.asarray(Image.open(a.base_texture).convert('RGB'))
    size = base.shape[0]
    if base.shape != (size, size, 3):
        raise ValueError('Expected square RGB skin atlas')
    rb = RasterBackend()
    vn = vertex_normals(vertices, faces)
    pm, nm, valid = rb.uv_surface(vertices, vn, faces[selected], uv, tri[selected], size)
    yy, xx = np.nonzero(valid)
    points, normals = pm[yy, xx].copy(), nm[yy, xx].copy()
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
    del pm, nm
    pm, am, _ = rb.uv_surface(vertices, np.column_stack([ea, na, ca]), faces[selected], uv, tri[selected], size)
    ew, nw, cw = am[yy, xx].T.copy()
    alpha = np.clip(np.maximum(ew, nw), 0, 1)
    del pm, am
    ear_attachment = np.zeros(len(points), np.float32)
    if a.coherent_ear_lighting:
        # This is the official template's upper pinna attachment, not a patch
        # chosen from current image brightness. The protruding rolled helix is
        # farther lateral and is intentionally excluded from this transition.
        template = model['template']
        guide_native = smooth5((.083-np.abs(template[:, 0]))/.008)*smooth5((template[:, 1]-.294)/.007)
        guide = np.asarray(S@guide_native).ravel()
        pm, gm, _ = rb.uv_surface(vertices, np.column_stack([guide, guide, guide]), faces[selected], uv, tri[selected], size)
        ear_attachment = np.clip(gm[yy, xx, 0], 0, 1)
        del pm, gm
    print('Local UV texels', len(points), 'selected L2 faces', int(selected.sum()), flush=True)
    ref = np.asarray(Image.open(ROOT/'dist/assets/reference.png').convert('RGB'))
    colors = np.zeros((len(points), 3), np.float64)
    weights = np.zeros(len(points), np.float64)
    counts = np.zeros(len(points), np.uint8)
    best_observation = np.zeros(len(points), np.float32)
    view_stats = []
    anchor = None
    for j in range(6):
        image = ref[j//3*512:(j//3+1)*512, j%3*512:(j%3+1)*512].astype(np.float32)
        mask = foreground(image)
        r, s, t = fit['cameras'][j], float(fit['scales'][j]), fit['translations'][j]
        qv = vertices @ r.T
        projected = np.column_stack([(qv[:, 0]*s+t[0])*a.depth_scale, (-qv[:, 1]*s+t[1])*a.depth_scale, qv[:, 2]])
        q = points @ r.T
        xy = np.column_stack([q[:, 0]*s+t[0], -q[:, 1]*s+t[1]])
        coords = [xy[:, 1], xy[:, 0]]
        cosine = normals @ r[2]
        # Deep inner wall is a two-sided cavity surface, separately classified
        # by actual native topology. Outer nose/ear retains oriented visibility.
        facing = np.where(cw > .05, np.abs(cosine), cosine)
        good = (facing > .08) & (xy[:, 0] >= 1) & (xy[:, 0] < 511) & (xy[:, 1] >= 1) & (xy[:, 1] < 440)
        visible = continuous_visible_depth(rb, projected, faces, xy*a.depth_scale, q[:, 2], good, 512*a.depth_scale)
        good &= q[:, 2] >= visible-a.depth_tolerance/s
        good &= map_coordinates(mask.astype(float), coords, order=1, mode='constant', cval=0) > .995
        edge = map_coordinates(distance_transform_edt(mask), coords, order=1, mode='constant', cval=0)
        edge_weight = smooth5((edge-.5)/1.75)
        sampled = np.column_stack([map_coordinates(image[:, :, k], coords, order=1, mode='constant', cval=255) for k in range(3)])
        good &= (sampled.mean(1) < 225) | ((sampled[:, 0]-sampled[:, 2]) > 20)
        skinmedian = np.median(image[mask & (image.mean(2)>110) & (np.arange(512)[:, None]<430)], axis=0)
        if anchor is None:
            anchor = skinmedian
        sampled += .4*(anchor-skinmedian)
        ear_scale = a.ear_profile_weight if j in (2, 4) else 1.
        mix_scale = 1+(ear_scale-1)*ew
        if j == 0:
            mix_scale *= 1+.5*nw
        w = np.maximum(facing, 0)**5 * edge_weight * good * mix_scale
        if a.coherent_ear_lighting:
            angle = np.maximum(facing, 0)
            if j in (2, 4):
                # Even a grazing but truly visible helix sample retains the
                # same primary photograph. A cos^5 winner switch made dots.
                eweight = np.sqrt(angle)*a.ear_profile_weight*((1-ear_attachment)**3+.02*ear_attachment)
            else:
                correct_three_quarter = ((points[:, 0]>0) & (j==1)) | ((points[:, 0]<0) & (j==5))
                boost = 1+5*ear_attachment*correct_three_quarter
                eweight = .6*angle**1.5*boost
            ear_contribution = eweight*edge_weight*good
            w = w*(1-ew)+ear_contribution*ew
        colors += sampled*w[:, None]
        weights += w
        counts += w > 1e-6
        best_observation = np.maximum(best_observation, np.maximum(facing, 0)*edge_weight*good)
        view_stats.append({'view': j, 'supported_local_texels': int((w>1e-6).sum()),
                           'ear_profile_multiplier': float(ear_scale), 'skin_median_rgb': skinmedian.tolist()})
        print('View', j, 'support', view_stats[-1]['supported_local_texels'], flush=True)
    observed = weights > 1e-5
    colors[observed] /= weights[observed, None]
    field = base.astype(np.float32)
    field[yy[observed], xx[observed]] = colors[observed]
    known = np.zeros(valid.shape, bool); known[yy[observed], xx[observed]] = True
    domain = np.zeros(valid.shape, bool); domain[yy, xx] = alpha > 1e-5
    field, fill_info = complete_local(field, known, domain)
    cavity_rgb = source_cavity_tone(ref)
    # Keep measured inner-wall/vestibule colors whenever a usable view exists.
    # Only weakly observed or unseen deeper walls receive the cavity prior;
    # confidence also fades continuously rather than cutting at a face label.
    observation_confidence = smooth5((best_observation-.08)/.32)
    cv = np.clip(cw*a.nostril_prior_strength*(1-observation_confidence), 0, 1)
    field[yy, xx] = field[yy, xx]*(1-cv[:, None])+cavity_rgb*cv[:, None]
    old = base[yy, xx].astype(float)
    after = np.rint(np.clip(old*(1-alpha[:, None])+field[yy, xx]*alpha[:, None], 0, 255)).astype(np.uint8)
    result = base.copy(); result[yy, xx] = after
    changed = np.any(result != base, axis=2)
    if np.any(changed & ~domain):
        raise AssertionError('A texel outside the exact local support changed')
    path = out/'skin-reference-v8.png'
    Image.fromarray(result).save(path, optimize=True)
    alpha_map = np.zeros(valid.shape, np.float32); alpha_map[yy, xx] = alpha
    Image.fromarray(np.rint(alpha_map*255).astype(np.uint8)).save(out/'local-support-alpha.png')
    observed_map = np.zeros(valid.shape, np.uint8); observed_map[yy[observed], xx[observed]] = 255
    Image.fromarray(observed_map).save(out/'observed-local-support.png')
    np.savez_compressed(out/'local-reprojection.npz', rows=yy, cols=xx, positions=points, normals=normals,
        alpha=alpha, ear_weight=ew, nose_weight=nw, cavity_weight=cw, observed=observed, source_count=counts,
        source_weight=weights.astype(np.float32), best_observation=best_observation,
        cavity_prior_effective=cv, ear_attachment=ear_attachment)
    metadata = {
        'method': __doc__, 'fit': a.fit, 'fit_sha256': hashlib.sha256(Path(a.fit).read_bytes()).hexdigest(),
        'native_vertices_sha256': hashlib.sha256(native.astype('<f4').tobytes()).hexdigest(),
        'base_texture': a.base_texture, 'base_texture_sha256': hashlib.sha256(Path(a.base_texture).read_bytes()).hexdigest(),
        'texture_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'texture_size': [size, size],
        'ear_support': a.ear_support, 'nose_support': a.nose_support,
        'independent_ear_color_collar': collar_info,
        'local_uv_texels': int(domain.sum()), 'changed_texels': int(changed.sum()),
        'changed_outside_support': int((changed & ~domain).sum()), 'observed_local_texels': int((observed & (alpha>1e-5)).sum()),
        'deep_cavity_fill_rgb': cavity_rgb.tolist(), 'cavity_tone_method': '35th percentile of the10 darkest measured nasal-arc pixels from each of five source views. This approximates unobserved deep interior appearance; it is not a new observation.',
        'cavity_gradient': 'Native inside-only geodesic distance, C2 transition starting0.75mm after rim over4.5mm; interpolated on S2. Reliable observed colors are protected by continuous view-confidence attenuation.',
        'sampling': 'No global semantic landmark warp. Bilinear original512px source sampling, same atlas in every camera.',
        'depth_supersampling': a.depth_scale, 'visibility_tolerance_source_px': a.depth_tolerance,
        'visibility_method': 'Supersampled candidate triangle IDs, then exact barycentric containment and depth at each continuous projected UV point. No bilinear mixing across z-buffer discontinuities.',
        'ear_profile_weight': a.ear_profile_weight, 'views': view_stats, 'unobserved_completion': fill_info,
        'coherent_ear_lighting': bool(a.coherent_ear_lighting),
        'coherent_ear_method': ('Visible rolled helix favors one profile photograph with a square-root angle confidence, avoiding rapid cos^5 view changes. The official-template upper attachment (smooth X/Y criteria) instead favors the corresponding measured three-quarter skin color to avoid displaced helix-highlight islands. All transitions are C2 in surface coordinates.' if a.coherent_ear_lighting else None),
        'preservation': 'Every pixel outside the documented local color support remains byte-identical. Ear support includes a narrow physical collar beyond geometry edits. Separate eye atlas and eyelash assets untouched. Lip/underchin render checks are reported separately.',
        'limitations': ['The six source images contain baked highlights/shadows. This is source-preserved color, not a measured physical albedo.',
                       'No inferior nose photograph is available. Deep-cavity tone is a documented completion.',
                       'A4096px atlas adds no source detail beyond512px reference views.'],
        'duration_seconds': round(time.time()-start, 3),
    }
    (out/'skin-reference-v8.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
