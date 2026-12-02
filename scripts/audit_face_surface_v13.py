#!/usr/bin/env python3
"""Independent fixed-domain symmetry, normal variation and topology audit for v13.

The broad facial domain is frozen from the published v12 surface, including
eyelids, vermilion and anatomical creases. Smoothness statistics are descriptive:
normal variation on an anatomical crease is not automatically a defect. The
separate forehead/cheek/jaw regions make local smoothing tradeoffs visible.
"""
from pathlib import Path
import argparse
import hashlib
import json
import struct
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix, diags, load_npz
from scipy.spatial import cKDTree

from correct_oral_clearance import oral_faces
from fit_profile_lips import project
from mirror_jaw_surface_v7 import mirror_map
from raster_backend import RasterBackend
from refine_chin_sections_v6 import native_exterior_uv

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT/'.work/refine-v2/subdivision'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def mesh(path):
    # One read avoids hashing a later version if an exploratory candidate is
    # replaced by its owner while this audit is running.
    return np.frombuffer(Path(path).read_bytes(), '<f4').reshape(-1, 3).copy()


def mesh_sha(vertices):
    return hashlib.sha256(np.asarray(vertices, '<f4').tobytes()).hexdigest()


def unit(a):
    return a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-20)


def contact_overlap_depth(ta, tb):
    """Measure signed surface-order exchange on the shared projected footprint.

    Unlike all-vertex plane distances, this does not count distant vertices of
    a long oral triangle that lie outside the actual overlap.
    """
    na, nb = [unit(np.cross(t[1]-t[0], t[2]-t[0])) for t in [ta, tb]]
    n = unit(na+(1 if np.dot(na, nb) >= 0 else -1)*nb)
    u = np.cross(n, [0, 1, 0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(n, [1, 0, 0])
    u = unit(u); w = np.cross(n, u); origin = .5*(ta.mean(0)+tb.mean(0))
    basis = np.array([u, w]).T; a = (ta-origin)@basis; b = (tb-origin)@basis
    def cross2(a, b):
        return a[0]*b[1]-a[1]*b[0]
    orientation = 1 if cross2(b[1]-b[0], b[2]-b[0]) >= 0 else -1
    polygon = list(a)
    for i in range(3):
        if not polygon:
            break
        start, end = b[i], b[(i+1)%3]; edge = end-start; clipped = []
        previous = polygon[-1]; previous_distance = orientation*cross2(edge, previous-start)
        for point in polygon:
            distance = orientation*cross2(edge, point-start)
            if (distance >= 0) != (previous_distance >= 0):
                clipped.append(previous+(point-previous)*previous_distance/(previous_distance-distance))
            if distance >= 0:
                clipped.append(point)
            previous, previous_distance = point, distance
        polygon = clipped
    if len(polygon) < 3:
        return {'crossing_depth_mm': 0., 'overlap_projected_area_mm2': 0., 'signed_height_range_mm': [0., 0.]}
    p = np.asarray(polygon)
    heights = [(np.dot(normal, triangle[0]-origin)-p@np.array([np.dot(normal, u), np.dot(normal, w)]))/np.dot(normal, n)
               for triangle, normal in [(ta, na), (tb, nb)]]
    delta = heights[0]-heights[1]
    depth = min(max(float(delta.max()), 0.), max(float(-delta.min()), 0.))*1000
    area = abs(sum(cross2(p[i], p[(i+1)%len(p)]) for i in range(len(p))))*.5*1e6
    return {'crossing_depth_mm': depth, 'overlap_projected_area_mm2': area,
            'signed_height_range_mm': (np.array([delta.min(), delta.max()])*1000).tolist()}


def stats(values, weights=None):
    v = np.asarray(values).reshape(-1)
    if not len(v):
        return {'count': 0}
    return {'count': int(len(v)), 'mean': float(np.average(v, weights=weights)),
            'rms': float(np.sqrt(np.average(v*v, weights=weights))),
            'median': float(np.median(v)), 'p95': float(np.percentile(v, 95)),
            'p99': float(np.percentile(v, 99)), 'max': float(v.max())}


def normals(vertices, triangles):
    face = np.cross(vertices[triangles[:, 1]]-vertices[triangles[:, 0]],
                    vertices[triangles[:, 2]]-vertices[triangles[:, 0]])
    n = np.zeros_like(vertices, dtype=float)
    area = np.zeros(len(vertices))
    for k in range(3):
        np.add.at(n, triangles[:, k], face)
        np.add.at(area, triangles[:, k], np.linalg.norm(face, axis=1)/6)
    return unit(n), area, face


def continuous_triangle_area(before, after, triangles):
    """Exact minimum area during one straight segment of a vertex path.

    The cross product is quadratic in path time and its squared magnitude is a
    quartic.  Endpoints plus every real stationary root in [0, 1] therefore give
    its true minimum, unlike a handful of sampled frames.  This describes the
    supplied path, not every possible nonlinear unfolding of an old bad fold.
    """
    first = np.asarray(before, float)[triangles]
    last = np.asarray(after, float)[triangles]
    edge_a = first[:, 1]-first[:, 0]
    edge_b = first[:, 2]-first[:, 0]
    delta_a = (last[:, 1]-last[:, 0])-edge_a
    delta_b = (last[:, 2]-last[:, 0])-edge_b
    c0 = np.cross(edge_a, edge_b)
    c1 = np.cross(delta_a, edge_b)+np.cross(edge_a, delta_b)
    c2 = np.cross(delta_a, delta_b)
    dot = lambda a, b: np.sum(a*b, axis=1)
    derivative = np.c_[2*dot(c0, c1),
                       2*(dot(c1, c1)+2*dot(c0, c2)),
                       6*dot(c1, c2), 4*dot(c2, c2)]
    minimum = np.empty(len(triangles)); times = np.empty(len(triangles))
    for i, coefficients in enumerate(derivative):
        scale = np.max(np.abs(coefficients))
        roots = (np.polynomial.polynomial.polyroots(coefficients/scale)
                 if scale > 0 else np.empty(0))
        real = roots[np.abs(roots.imag) < 1e-8].real
        sample = np.r_[0., 1., real[(real >= 0) & (real <= 1)]]
        magnitude = np.linalg.norm(c0[i]+sample[:, None]*c1[i]+sample[:, None]**2*c2[i], axis=1)
        winner = int(np.argmin(magnitude))
        minimum[i] = magnitude[winner]*.5
        times[i] = sample[winner]
    initial = np.linalg.norm(c0, axis=1)*.5
    final = np.linalg.norm(c0+c1+c2, axis=1)*.5
    return {'minimum_area_m2': minimum, 'minimum_time': times,
            'initial_area_m2': initial, 'final_area_m2': final,
            'minimum_area_ratio': minimum/np.maximum(initial, 1e-30)}


def load_mouth_reference(directory, baseline_hash):
    """Load an explicit, hash-bound independently reviewed unfolding reference."""
    review = read(directory/'rebuild-review-v13.json')
    source = mesh(directory/'source-native.bin')
    rebuilt = mesh(directory/'rebuilt-native.bin')
    scope_file = directory/'fixed-mouth-topology-v13.npz'
    scope = dict(np.load(scope_file))
    checks = {
        'independent_closed_lip_review_accepted': review.get('status') == 'accepted',
        'baseline_hash_matches': review.get('baseline_native_sha256') == baseline_hash,
        'source_hash_matches': review.get('source_native_sha256') == mesh_sha(source),
        'rebuilt_hash_matches': review.get('rebuilt_native_sha256') == mesh_sha(rebuilt),
        'fixed_scope_hash_matches': review.get('fixed_scope_sha256') == sha(scope_file)}
    grid = scope['ring_grid']; top = np.load(SUB/'topology_l0.npz')
    official = {tuple(sorted(map(int, q))) for q in top['quads']}
    checks['complete_eleven_by_fifty_eight_grid'] = grid.shape == (11, 58)
    checks['all_grid_cells_are_original_quads'] = all(
        tuple(sorted(map(int, [grid[r, c], grid[r, (c+1)%58],
                               grid[r+1, (c+1)%58], grid[r+1, c]]))) in official
        for r in range(10) for c in range(58))
    fixed = np.unique(grid[:6])
    changed = np.flatnonzero(np.any(source != rebuilt, axis=1))
    checks['reference_changes_within_fixed_six_ring_formula_scope'] = len(np.setdiff1d(changed, fixed)) == 0
    checks['deep_rows_six_to_ten_unchanged'] = np.array_equal(source[grid[6:]], rebuilt[grid[6:]])
    checks['oral_scope_is_complete_inner_nine_rows'] = np.array_equal(
        np.sort(scope['original_complete_oral_native']), np.sort(grid[2:].ravel()))
    return {'source': source, 'rebuilt': rebuilt, 'scope': scope, 'native_domain': fixed,
            'checks': checks, 'review': review,
            'manifest_sha256': sha(directory/'rebuild-review-v13.json')}


def reviewed_mouth_turns(after, stencil, top, skin_tri, unexplained, reference, directory, level):
    """Explain legitimate inner-page rotations without hiding raw normal turns.

    A fixed anatomical tube scope alone never suffices.  The exact approved
    inner controls must be retained, both explicit linear paths must keep a
    nonzero area, the final normals must agree with the unfolded reference, and
    separate global crossing and closed-lip exposure gates still apply.
    """
    source = np.asarray(stencil@reference['source'], float)
    rebuilt = np.asarray(stencil@reference['rebuilt'], float)
    candidate = np.asarray(stencil@after, float)
    support = np.asarray(stencil[:, reference['native_domain']].sum(1)).ravel() > 0
    fixed_faces = np.any(support[skin_tri], axis=1)
    indices = np.flatnonzero(fixed_faces); triangles = skin_tri[indices]
    first = continuous_triangle_area(source, rebuilt, triangles)
    last = continuous_triangle_area(rebuilt, candidate, triangles)
    fr = np.cross(rebuilt[triangles[:, 1]]-rebuilt[triangles[:, 0]],
                  rebuilt[triangles[:, 2]]-rebuilt[triangles[:, 0]])
    fv = np.cross(candidate[triangles[:, 1]]-candidate[triangles[:, 0]],
                  candidate[triangles[:, 2]]-candidate[triangles[:, 0]])
    dot = np.sum(fr*fv, axis=1)/np.maximum(np.linalg.norm(fr, axis=1)*np.linalg.norm(fv, axis=1), 1e-30)
    oral = reference['scope']['original_complete_oral_native']
    native_error = float(np.max(np.abs(after[oral].astype(float)-reference['rebuilt'][oral])))
    checks = {
        'reviewed_reference_provenance_valid': all(reference['checks'].values()),
        'exact_reviewed_inner_nine_rows_retained': native_error == 0,
        'source_to_unfolded_path_no_degenerate': bool(np.all(first['minimum_area_m2'] >= 5e-13)),
        'unfolded_to_candidate_path_no_degenerate': bool(np.all(last['minimum_area_m2'] >= 5e-13))}
    local_allowed = (dot > 0) & (first['minimum_area_m2'] >= 5e-13) & (last['minimum_area_m2'] >= 5e-13)
    explained = np.zeros(len(skin_tri), bool)
    if all(checks.values()):
        explained[indices] = unexplained[indices] & local_allowed
    directory.mkdir(parents=True, exist_ok=True)
    all_skin_ids = np.flatnonzero(np.all(top['component_id'][top['triangles']] == 0, axis=1))
    np.savez_compressed(directory/f'inner-page-path-l{level}.npz',
        triangle_ids=all_skin_ids[indices], explained_triangle_ids=all_skin_ids[explained],
        source_path_minimum_area_m2=first['minimum_area_m2'], source_path_minimum_time=first['minimum_time'],
        candidate_path_minimum_area_m2=last['minimum_area_m2'], candidate_path_minimum_time=last['minimum_time'],
        candidate_to_reference_normal_dot=dot)
    return explained, {'fixed_scope_influence_triangles': int(len(indices)), 'checks': checks,
        'inner_native_reference_max_error_m': native_error,
        'normal_turn_explained_by_reviewed_inner_page_unfolding': int(explained.sum()),
        'unexplained_turns_outside_fixed_mouth_scope': int((unexplained & ~fixed_faces).sum()),
        'source_path_minimum_area_m2': float(first['minimum_area_m2'].min()),
        'source_path_minimum_area_ratio': float(first['minimum_area_ratio'].min()),
        'candidate_path_minimum_area_m2': float(last['minimum_area_m2'].min()),
        'candidate_path_minimum_area_ratio': float(last['minimum_area_ratio'].min()),
        'maximum_candidate_reference_normal_angle_degrees': float(np.degrees(np.arccos(np.clip(dot, -1, 1))).max()),
        'limits': 'Exact quartic extrema prove nondegenerate triangle area along the two supplied linear vertex paths. This is not a collision-free deformation proof: the starting inner sheets were already intersecting. Final global contact and closed-lip exposure checks remain mandatory.'}


def donor_reference_native(before, plane):
    """Independent positive-X anatomical reference for authorized mirroring."""
    pair = mirror_map(len(before))
    reference = before.copy()
    recipient = np.arange(6128, 12256)
    reference[recipient] = before[pair[recipient]]
    reference[recipient, 0] = 2*plane-reference[recipient, 0]
    reference[12256:12466, 0] = plane
    return reference


def eye_surface_audit(before, after, mapping, plane, stencil, top):
    """Independently lift the native globe bijection through real stencils."""
    donor_native = np.asarray(mapping['donors'], int)
    recipient_native = np.asarray(mapping['recipients'], int)
    native_pair = np.arange(len(before)); native_pair[donor_native] = recipient_native
    native_pair[recipient_native] = donor_native
    donor = np.flatnonzero(top['component_id'] == 1)
    recipient = np.flatnonzero(top['component_id'] == 2)

    def key(i, mirror=False):
        lo, hi = stencil.indptr[i:i+2]; ids = stencil.indices[lo:hi]
        if mirror:
            ids = native_pair[ids]
        order = np.argsort(ids)
        return (tuple(map(int, ids[order])), tuple(np.round(stencil.data[lo:hi][order], 14)))

    lookup = {key(int(i)): int(i) for i in donor}
    matched = np.array([lookup.get(key(int(i), True), -1) for i in recipient])
    bijective = (len(lookup) == len(donor) == len(recipient) and
                 np.all(matched >= 0) and len(np.unique(matched)) == len(donor))
    result = {'donor_vertices': int(len(donor)), 'recipient_vertices': int(len(recipient)),
              'stencil_bijection': bool(bijective),
              'method': 'Match actual Catmull-Clark sparse stencil rows after applying the supplied native component-1/2 involution; weights rounded to 14 decimals only for row lookup. Geometry uses original unrounded stencils and float32 production vertices.'}
    if not bijective:
        return result
    pair = np.arange(len(top['component_id'])); pair[recipient] = matched; pair[matched] = recipient
    b = np.asarray(stencil@before, np.float32); v = np.asarray(stencil@after, np.float32)
    reflected = v[matched].astype(float).copy(); reflected[:, 0] = 2*plane-reflected[:, 0]
    result['mirror_error_mm'] = stats(np.linalg.norm(v[recipient]-reflected, axis=1)*1000)
    result['donor_displacement_mm'] = stats(np.linalg.norm(v[donor]-b[donor], axis=1)*1000)
    result['recipient_displacement_mm'] = stats(np.linalg.norm(v[recipient]-b[recipient], axis=1)*1000)
    tri = top['triangles']; eye_tri = tri[np.all(np.isin(top['component_id'][tri], [1, 2]), axis=1)]
    nb, _, fb = normals(b, eye_tri); nv, _, fv = normals(v, eye_tri)
    ab = np.linalg.norm(fb, axis=1); av = np.linalg.norm(fv, axis=1)
    result['degenerate_before'] = int((ab < 1e-12).sum()); result['degenerate_after'] = int((av < 1e-12).sum())
    dot = np.sum(fb*fv, axis=1)/np.maximum(ab*av, 1e-30)
    result['normal_turn_over_90_degrees'] = int((dot <= 0).sum())
    result['minimum_area_ratio'] = float((av/np.maximum(ab, 1e-30)).min())
    refnormal = nv[matched]*[-1, 1, 1]
    result['mirrored_vertex_normal_angle_degrees'] = stats(np.degrees(np.arccos(np.clip(np.sum(nv[recipient]*refnormal, axis=1), -1, 1))))

    def canonical(q):
        return min(tuple(map(int, np.roll(q, k))) for k in range(4))

    quads = top['quads']; source_q = np.flatnonzero(np.all(top['component_id'][quads] == 1, axis=1))
    target_q = np.flatnonzero(np.all(top['component_id'][quads] == 2, axis=1))
    lookup = {canonical(quads[i]): int(i) for i in target_q}
    qpair = np.array([lookup.get(canonical(pair[quads[i]][::-1]), -1) for i in source_q])
    qvalid = len(source_q) == len(target_q) and np.all(qpair >= 0) and len(np.unique(qpair)) == len(target_q)
    result['quad_count_each_eye'] = int(len(source_q)); result['oriented_quad_bijection'] = bool(qvalid)
    native_material = np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz')['material_id']
    result['native_material_pair_match'] = bool(np.all(native_material[donor_native] == native_material[recipient_native]))
    if qvalid:
        source_material = top['triangle_material'].reshape(-1, 2)[source_q]
        target_material = top['triangle_material'].reshape(-1, 2)[qpair]
        result['legacy_first_triangle_material_mismatch_quads'] = int((source_material[:, 0] != target_material[:, 0]).sum())
        result['legacy_triangle_material_distribution_mismatch_quads'] = int(np.any(np.sort(source_material, axis=1) != np.sort(target_material, axis=1), axis=1).sum())
        result['material_partition_note'] = 'Native paired vertices have matched material IDs. The original official left/right triangulation diagonals can differ; child triangle material partitions inherit those diagonals and are separately counted. Candidate positions do not alter this fixed topology/material partition. Geometry symmetry is not a claim of per-triangle material symmetry.'
    return result


def classify_intersections(before, after, raw, directory):
    """Retain raw new pairs; separately identify existing donor contacts.

    An affected-side-only baseline misses the unchanged donor contacts. Enumerate
    the whole baseline, then compare exact official triangle mirrors. Quad-level
    matches are reported separately because native diagonal conventions differ.
    No spatial tolerance or anatomical ROI silently drops unexplained contacts.
    """
    directory.mkdir(parents=True, exist_ok=True)
    result = {}
    exe = ROOT/'.work/refine-v8/triangle-intersections-v8'
    for level in [0, 1, 2]:
        top = dict(np.load(SUB/f'topology_l{level}.npz'))
        s = load_npz(SUB/f'stencil_l{level}.npz')
        b = np.asarray(s@before, '<f8'); v = np.asarray(s@after, '<f8')
        tri = top['triangles']; quads = top['quads']
        ids = np.flatnonzero(np.all(top['component_id'][tri] == 0, axis=1))
        rows = np.empty(len(ids), dtype=[('indices', '<u4', (3,)), ('id', '<u4'), ('affected', 'u1')])
        rows['indices'] = tri[ids]; rows['id'] = ids; rows['affected'] = 1
        binary = directory/f'l{level}-baseline-all-input.bin'
        with binary.open('wb') as f:
            f.write(struct.pack('<II', len(b), len(ids))); f.write(b.tobytes()); f.write(rows.tobytes())
        output = directory/f'l{level}-baseline-all-intersections.json'
        subprocess.run([str(exe), str(binary), str(output)], check=True, capture_output=True)
        binary.unlink()
        all_old = {tuple(row[:2]) for row in read(output)['intersections']}
        pair = mirror_map(len(b)) if level == 0 else np.load(ROOT/f'.work/refine-v7/appearance/symmetry/subdivision-mirror-l{level}.npz')['vertex_pair']
        lookup = {tuple(sorted(map(int, t))): i for i, t in enumerate(tri)}
        triangle_pair = np.array([lookup.get(tuple(sorted(map(int, pair[t]))), -1) if np.all(pair[t] >= 0) else -1 for t in tri])
        lookup = {tuple(sorted(map(int, q))): i for i, q in enumerate(quads)}
        quad_pair = np.array([lookup.get(tuple(sorted(map(int, pair[q]))), -1) if np.all(pair[q] >= 0) else -1 for q in quads])
        assert np.array_equal(np.sort(tri[::2], axis=1), np.sort(quads[:, [0, 1, 2]], axis=1))
        assert np.array_equal(np.sort(tri[1::2], axis=1), np.sort(quads[:, [0, 2, 3]], axis=1))
        old_quads = {tuple(sorted([a//2, b//2])) for a, b in all_old}
        exact, quad, unexplained = [], [], []
        for a, b, kind in raw['levels'][str(level)]['new_pairs']:
            record = {'triangles': [a, b], 'kind': kind,
                      'center_mm': (v[tri[[a, b]]].mean((0, 1))*1000).tolist()}
            if tuple(sorted([triangle_pair[a], triangle_pair[b]])) in all_old:
                record['donor_triangles'] = sorted([int(triangle_pair[a]), int(triangle_pair[b])]); exact.append(record)
            elif tuple(sorted([quad_pair[a//2], quad_pair[b//2]])) in old_quads:
                record['donor_quads'] = sorted([int(quad_pair[a//2]), int(quad_pair[b//2])]); quad.append(record)
            else:
                record['native_controls'] = np.unique(s[tri[[a, b]].ravel()].indices).tolist(); unexplained.append(record)
        result[str(level)] = {'full_baseline_contacts': len(all_old),
            'raw_new_contacts': len(raw['levels'][str(level)]['new_pairs']),
            'inherited_exact_mirror_count': len(exact), 'inherited_quad_mirror_count': len(quad),
            'unexplained_new_count': len(unexplained),
            'inherited_exact_mirror': exact, 'inherited_quad_mirror': quad, 'unexplained_new': unexplained}
    (directory/'mirror-contact-classification-v13.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def contact_visibility(native, classifications, fit):
    """Exact orthographic rays at new-contact segments, including oral UV islands.

    This is a neutral-view visibility classification, not deletion or relabeling
    of new intersections as inherited ones. All original pairs remain reported.
    """
    views = [dict(c) for c in fit['cameras']]+diagnostic_cameras(fit)[-2:]
    records = {}
    native_regions = np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz')['region_id']

    def segment_hit(a, b, t):
        direction = b-a; e1 = t[1]-t[0]; e2 = t[2]-t[0]
        h = np.cross(direction, e2); det = np.dot(e1, h)
        if abs(det) <= 1e-12*np.linalg.norm(direction)*np.linalg.norm(e1)*np.linalg.norm(e2):
            return None
        s = a-t[0]; u = np.dot(s, h)/det; k = np.cross(s, e1)
        v = np.dot(direction, k)/det; distance = np.dot(e2, k)/det
        if min(u, v, distance) >= -1e-8 and u+v <= 1+1e-8 and distance <= 1+1e-8:
            return a+distance*direction
        return None

    for level in [0, 1, 2]:
        new = classifications[str(level)]['unexplained_new']
        if not new:
            records[str(level)] = {'new_pairs': 0, 'bounded_invisible_lip_or_oral_contacts': 0,
                                   'nonpenetrating_point_or_edge_contacts': 0, 'ray_exposed_positive_depth_contacts': 0,
                                   'requires_review': 0, 'pairs': []}
            continue
        top = dict(np.load(SUB/f'topology_l{level}.npz'))
        stencil = load_npz(SUB/f'stencil_l{level}.npz')
        vertices = np.asarray(stencil@native, float)
        tri = top['triangles']; triangles = vertices[tri]
        render_oral = oral_faces(top['render_uv'], top['render_triangles'], top['render_triangle_material'])
        def triangle_keys(t):
            t = np.sort(t, axis=1).astype(np.uint64); n = np.uint64(len(vertices))
            return t[:, 0]+n*t[:, 1]+n*n*t[:, 2]
        oral_keys = triangle_keys(top['render_to_vertex'][top['render_triangles'][render_oral]])
        oral = np.isin(triangle_keys(tri), oral_keys)
        oral_vertices = np.zeros(len(vertices), bool); oral_vertices[tri[oral]] = True
        entries = []
        for item in new:
            a, b = item['triangles']; ta, tb = triangles[a], triangles[b]
            points = []
            for source, target in [(ta, tb), (tb, ta)]:
                for i in range(3):
                    point = segment_hit(source[i], source[(i+1)%3], target)
                    if point is not None and all(np.linalg.norm(point-p) > 1e-10 for p in points):
                        points.append(point)
            entry = {'triangles': [a, b], 'oral_uv_island': [bool(oral[a]), bool(oral[b])],
                     'intersection_kind': int(item.get('kind', 1)),
                     'material_ids': [int(top['triangle_material'][a]), int(top['triangle_material'][b])]}
            labels = []; uv_centers = []; region_masses = []; oral_boundary_counts = []
            quad_uv = top['face_uvs'].reshape(-1, 4, 2)
            for face in [a, b]:
                rows = stencil[tri[face]]
                mass = np.bincount(native_regions[rows.indices], weights=rows.data, minlength=256)/3.
                corners = [0, 1, 2] if face % 2 == 0 else [2, 3, 0]
                uv = quad_uv[face//2, corners].mean(0)
                lip_uv = .425 <= uv[0] <= .575 and .449 <= uv[1] <= .505
                boundary_count = int(oral_vertices[tri[face]].sum())
                label = ('oral_lining' if oral[face] else
                         'lip_oral_boundary' if lip_uv and boundary_count >= 2 else
                         'vermilion_or_inner_lip' if lip_uv and mass[17]+mass[18] >= .5 else 'other_skin')
                labels.append(label); uv_centers.append(uv.tolist())
                oral_boundary_counts.append(boundary_count)
                region_masses.append({str(i): float(mass[i]) for i in np.flatnonzero(mass > 1e-8)})
            entry.update({'face_anatomy': labels, 'uv_centroids': uv_centers, 'native_region_mass': region_masses,
                          'oral_boundary_vertices_per_face': oral_boundary_counts})
            if not points:
                entry.update({'classification': 'requires-review-no-segment-reconstruction', 'samples': []}); entries.append(entry); continue
            points = np.array(points); distances = np.linalg.norm(points[:, None]-points[None, :], axis=2)
            i, j = np.unravel_index(distances.argmax(), distances.shape)
            samples = np.linspace(points[i], points[j], 5)
            normals_ab = [unit(np.cross(t[1]-t[0], t[2]-t[0])) for t in [ta, tb]]
            plane_bounds = [np.abs((ta-tb[0])@normals_ab[1]).max(), np.abs((tb-ta[0])@normals_ab[0]).max()]
            entry.update({'contact_segment_length_mm': float(distances[i, j]*1000),
                          'max_vertex_to_other_face_plane_distance_mm': float(max(plane_bounds)*1000),
                          'contact_endpoints_mm': (points[[i, j]]*1000).tolist(),
                          'samples': samples.tolist(), 'view_occlusion_gap_mm': {}})
            entry['overlap_geometry'] = contact_overlap_depth(ta, tb)
            entries.append(entry)
        for camera in views:
            rotation = np.asarray(camera['R']); projected = vertices@rotation.T
            t = projected[tri]; center = t[:, :, :2].mean(1)
            radius = np.linalg.norm(t[:, :, :2]-center[:, None, :], axis=2).max()
            tree = cKDTree(center)
            for entry in entries:
                gaps = []
                for sample in entry['samples']:
                    point = np.asarray(sample)@rotation.T
                    ids = np.asarray(tree.query_ball_point(point[:2], radius+1e-10), int)
                    q = t[ids]; e = q[:, 1, :2]-q[:, 0, :2]; f = q[:, 2, :2]-q[:, 0, :2]; d = point[:2]-q[:, 0, :2]
                    det = e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]; good = np.abs(det) > 1e-20
                    u = np.zeros(len(ids)); w = np.zeros(len(ids))
                    u[good] = (d[good, 0]*f[good, 1]-d[good, 1]*f[good, 0])/det[good]
                    w[good] = (e[good, 0]*d[good, 1]-e[good, 1]*d[good, 0])/det[good]
                    good &= (u >= -1e-8) & (w >= -1e-8) & (u+w <= 1+1e-8)
                    depth = (1-u-w)*q[:, 0, 2]+u*q[:, 1, 2]+w*q[:, 2, 2]
                    gaps.append(float((depth[good].max()-point[2])*1000) if good.any() else 0.)
                if gaps:
                    entry['view_occlusion_gap_mm'][camera['name']] = min(gaps)
        for entry in entries:
            entry.pop('samples', None)
            if not entry.get('view_occlusion_gap_mm'):
                continue
            gap = min(entry['view_occlusion_gap_mm'].values())
            entry['minimum_occlusion_gap_mm'] = gap
            internal = (all(x in ['oral_lining', 'lip_oral_boundary', 'vermilion_or_inner_lip'] for x in entry['face_anatomy']) and gap > .020 and
                        entry['contact_segment_length_mm'] <= 1.0 and
                        entry['overlap_geometry']['crossing_depth_mm'] <= .5)
            geometry = entry['overlap_geometry']
            coplanar_area_overlap = (max(abs(x) for x in geometry['signed_height_range_mm']) <= 1e-6 and
                                     geometry['overlap_projected_area_mm2'] > 1e-8)
            nonpenetrating = (entry['intersection_kind'] == 1 and geometry['crossing_depth_mm'] <= 1e-6 and not coplanar_area_overlap)
            entry['classification'] = ('nonpenetrating-point-or-edge-contact' if nonpenetrating else
                                       'bounded-invisible-lip-or-oral-contact' if internal else
                                       'requires-review-exposed-or-not-lip-or-not-small')
        records[str(level)] = {'new_pairs': len(entries),
            'bounded_invisible_lip_or_oral_contacts': sum(e.get('classification') == 'bounded-invisible-lip-or-oral-contact' for e in entries),
            'nonpenetrating_point_or_edge_contacts': sum(e.get('classification') == 'nonpenetrating-point-or-edge-contact' for e in entries),
            'ray_exposed_positive_depth_contacts': sum(e.get('minimum_occlusion_gap_mm', 0) <= .020 and e.get('overlap_geometry', {}).get('crossing_depth_mm', np.inf) > 1e-6 for e in entries),
            'requires_review': sum(e.get('classification') not in ['bounded-invisible-lip-or-oral-contact', 'nonpenetrating-point-or-edge-contact'] for e in entries),
            'pairs': entries}
    return {'method': 'Reconstruct exact triangle intersection endpoints and sample each segment at five points. Ray-test the complete neutral mesh at those exact coordinates using all six calibrated views plus low-front/low-left; no pixel-center approximation. Preserve original oral UV-island flags. Also identify the original fixed vermilion UV band (u .425..575, v .449..505), with either >=50% actual stencil mass in native upper/lower lip regions 17/18 or a welded edge (two vertices) shared with the original oral lining. Inner rolled vermilion and the lip/oral boundary can share the exterior UV island. No moved spatial ROI is used.',
            'acceptance': 'Retain and distinguish legal point/edge touch from penetration: noncoplanar kind-1 contact with numerical-zero order-exchange depth <=1e-6 mm is a nonpenetrating touch, not a crossing; positive-area coplanar overlap is never hidden by this rule. Other bounded neutral lip/lining contacts require verified lip/oral anatomy on both faces, occlusion >0.020 mm in all eight tested views, segment length <=1.0 mm and actual normal order-exchange depth <=0.5 mm. New counts and original UV flags remain. Every exposed positive-depth crossing still requires repair regardless of its small size.',
            'limits': 'Neutral fixed views only; not a proof for every orbit, animation, or soft-tissue contact physics. Full-triangle plane distances remain reported as upper bounds, but distant oral-triangle vertices outside the overlap are not misrepresented as penetration depth. Expression and oral exposure are additionally reviewed in the live application.',
            'levels': records}


def fixed_domains(base, top, pair, plane, hard_ear_ids=None):
    """Inclusive, paired v12 surface masks; these never adapt to a candidate."""
    _, exterior, oral = native_exterior_uv(top, len(base))
    valid = pair >= 0
    partner = np.maximum(pair, 0)
    reflection = base[partner].astype(float).copy()
    reflection[:, 0] = 2*plane-reflection[:, 0]
    xyz = .5*(base+reflection)*1000
    x = np.abs(xyz[:, 0]-plane*1000); y = xyz[:, 1]; z = xyz[:, 2]
    skin = top['component_id'] == 0
    exterior[np.asarray(oral, int)] = False
    ear_data = np.load(ROOT/'scripts/data/v11/ears/final/ear-support-v11.npz')
    ears = np.zeros(len(base), bool); ears[ear_data['full_mirrored_l2']] = True
    anatomical_ears = np.zeros(len(base), bool); anatomical_ears[ear_data['full_anatomical_l2']] = True
    anatomical_ears |= anatomical_ears[partner] & valid
    reviewed_ears = anatomical_ears.copy()
    if hard_ear_ids is not None:
        reviewed_ears[:] = False; reviewed_ears[hard_ear_ids] = True
        reviewed_ears |= reviewed_ears[partner] & valid
    face = skin & exterior & valid & (y >= 185) & (y <= 375) & (z >= 30) & (x <= 94) & ~ears
    face |= face[partner] & valid
    # Keep the original deliberately wide face/submental envelope intact. The
    # additional core/transition split is fixed on v12 and explicitly reports
    # the anterior neck in that envelope rather than quietly trimming it away.
    core = face & (y >= 190) & (y+z >= 270)
    domains = {'complete_facial_surface': face,
               'facial_core': core,
               'submental_neck_transition': face & ~core,
               'ear_face_transition': ears & ~reviewed_ears & skin & valid,
               'forehead': face & (y >= 319) & (y <= 374) & (x <= 63) & (z >= 65),
               'temples': face & (y >= 285) & (y <= 339) & (x >= 48) & (z >= 35),
               'cheeks': face & (y >= 243) & (y <= 283) & (x >= 27) & (z >= 52),
               'lower_cheeks_jaw': face & (y >= 212) & (y <= 250) & (x >= 25) & (z >= 43),
               'chin': face & (y >= 185) & (y <= 224) & (x <= 31) & (z >= 65)}
    fixed = np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    for name in ['lip_surface_l2', 'eyelid_surface_l2']:
        mask = np.zeros(len(base), bool); mask[fixed[name]] = True
        domains[name] = mask & valid
    for name, mask in domains.items():
        domains[name] = mask | (mask[partner] & valid)
    return domains


def symmetry(vertices, normal, area, ids, pair, plane):
    ids = np.asarray(ids); ids = ids[(pair[ids] >= 0) & (ids <= pair[ids])]
    other = pair[ids]
    ref = vertices[other].astype(float).copy(); ref[:, 0] = 2*plane-ref[:, 0]
    error = np.linalg.norm(vertices[ids]-ref, axis=1)*1000
    n = normal[other].copy(); n[:, 0] *= -1
    angle = np.degrees(np.arccos(np.clip(np.sum(n*normal[ids], axis=1), -1, 1)))
    weights = area[ids]+area[other]*(other != ids)
    return {'geometry_mm': stats(error, weights), 'normal_angle_degrees': stats(angle, weights),
            'unique_surface_vertices': int(len(np.unique(np.r_[ids, other]))),
            'fixed_area_cm2': float(weights.sum()*1e4)}


def graph(top, base):
    q = top['quads']; q = q[np.all(top['component_id'][q] == 0, axis=1)]
    edges = np.unique(np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]],
                                             q[:, [2, 3]], q[:, [3, 0]]]), axis=1), axis=0)
    length = np.linalg.norm(base[edges[:, 1]]-base[edges[:, 0]], axis=1)
    weights = 1/np.maximum(length, .00005)
    adj = coo_matrix((np.r_[weights, weights],
                      (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                     shape=(len(base), len(base))).tocsr()
    avg = diags(1/np.maximum(np.asarray(adj.sum(1)).ravel(), 1e-20))@adj
    return edges, length, avg


def smoothness(vertices, n, area, edges, base_length, avg, domains):
    # A fixed quad graph avoids the chosen triangulation diagonal and keeps
    # all sampling/weights identical across baseline and candidate.
    low = n.copy()
    for _ in range(16):
        low = unit(.5*low+.5*(avg@low))
    residual = np.degrees(np.arccos(np.clip(np.sum(n*low, axis=1), -1, 1)))
    edge_turn = np.degrees(np.arccos(np.clip(np.sum(n[edges[:, 0]]*n[edges[:, 1]], axis=1), -1, 1)))
    rate = edge_turn/np.maximum(base_length*1000, .05)
    records = {}
    for name, mask in domains.items():
        ids = np.flatnonzero(mask); use = mask[edges[:, 0]] & mask[edges[:, 1]]
        records[name] = {'normal_highpass_degrees': stats(residual[ids], area[ids]),
                         'edge_normal_turn_degrees_per_mm': stats(rate[use]),
                         'highpass_over_5_degrees': int((residual[ids] > 5).sum()),
                         'highpass_over_10_degrees': int((residual[ids] > 10).sum())}
    return records, residual


def diagnostic_cameras(fit):
    cameras = []
    for index in [0, 1, 2, 5]:
        c = dict(fit['cameras'][index]); c['source_view'] = index
        cameras.append(c)
    target = np.array([-.0003176, .270, .090])
    for name, direction in [('low_front', [0, -.36, .933]), ('low_left', [.60, -.32, .73])]:
        z = unit(np.asarray(direction, float)); x = unit(np.cross([0, 1, 0], z)); y = np.cross(z, x)
        rotation = np.array([x, y, z]); center = rotation@target; scale = 2200.
        cameras.append({'name': name, 'R': rotation.tolist(), 'scale': scale,
                        'tx': float(256-scale*center[0]), 'ty': float(256+scale*center[1])})
    return cameras


def render(vertices, highpass, top, cameras, directory, modes=None):
    directory.mkdir(parents=True, exist_ok=True)
    triangles = top['triangles']; backend = RasterBackend(); images = {}
    modes = modes or ['balanced', 'raking_left', 'raking_right', 'normal_highpass']
    # Statistics concern skin, while the evidence render includes eye and oral
    # components. Give those components their actual normals too.
    n = normals(vertices, triangles)[0]
    key = unit(np.array([-.64, .28, .715])); opposite = key*np.array([-1, 1, 1])
    for c in cameras:
        projected = project(vertices, c); projected[:, :2] += .5
        _, face, bary = backend.hits(projected, triangles)
        valid = face >= 0; ids = triangles[face[valid]]
        normal = unit(np.sum(n[ids]*bary[valid, :, None], axis=1)@np.asarray(c['R']).T)
        normal[normal[:, 2] < 0] *= -1
        for mode in modes:
            pixels = np.full((512, 512, 3), 244, np.uint8)
            if mode == 'normal_highpass':
                h = np.sum(highpass[ids]*bary[valid], axis=1)
                a = np.clip(h/8., 0, 1)
                rgb = np.c_[65+190*a, 135-100*a, 210-180*a]
                rgb[top['component_id'][ids[:, 0]] != 0] = [130, 130, 130]
            else:
                if mode == 'balanced':
                    intensity = .28+.36*np.maximum(normal@key, 0)+.36*np.maximum(normal@opposite, 0)
                else:
                    light = key if mode == 'raking_left' else opposite
                    intensity = .24+.76*np.maximum(normal@light, 0)
                rgb = np.array([214., 216., 219.])*intensity[:, None]
            pixels[valid] = np.clip(rgb, 0, 255).astype(np.uint8)
            image = Image.fromarray(pixels); image.save(directory/(c['name']+'-'+mode+'.png'))
            images[c['name'], mode] = image
    return images


def mouth_cameras(fit):
    cameras = diagnostic_cameras(fit)
    cameras = [c for c in cameras if c['name'] in
               ['front', 'left_three_quarter', 'low_front', 'low_left']]
    target = np.array([fit['referencePolicy']['symmetryPlaneXMetres'], .234, .125])
    for camera in cameras:
        center = np.asarray(camera['R'])@target
        camera['scale'] = 6700.
        camera['tx'] = float(256-6700*center[0])
        camera['ty'] = float(256+6700*center[1])
    return cameras


def oral_component_exposure(vertices, top, cameras):
    """Record actual nearest-hit teeth/tongue pixels in fixed neutral views."""
    backend = RasterBackend(); triangles = top['triangles']
    component = top['component_id'][triangles[:, 0]]
    result = {}
    for camera in cameras:
        projected = project(vertices, camera); projected[:, :2] += .5
        _, face, _ = backend.hits(projected, triangles)
        valid = face >= 0
        visible = np.full(face.shape, -1, int); visible[valid] = component[face[valid]]
        counts = {str(c): int((visible == c).sum()) for c in [3, 4, 5]}
        oral = np.isin(visible, [3, 4, 5]); yy, xx = np.nonzero(oral)
        result[camera['name']] = {'oral_component_pixels': int(oral.sum()),
            'per_component_pixels': counts,
            'bbox_xy_pixels': [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())] if len(xx) else None,
            'pixel_area_mm2': float(1e6/(camera['scale']**2))}
    return result


def render_mouth_evidence(before, after, top, fit, directory, source_hashes):
    """Fixed close views of actual L2 geometry, including all oral components."""
    cameras = mouth_cameras(fit)
    directory.mkdir(parents=True, exist_ok=True)
    record = {'source_native_sha256': source_hashes,
              'geometry': 'Actual level-2 surface and unchanged all-component triangle topology. Fixed same-camera same-light white material; no texture or normal map.',
              'cameras': cameras,
              'oral_exposure': {'before': oral_component_exposure(before, top, cameras),
                                'candidate': oral_component_exposure(after, top, cameras)},
              'exposure_limit': 'Raster coverage is a neutral-view diagnostic, not a continuous all-angle proof. Newly exposed oral components must be visually reviewed; a zero-intersection result alone does not preserve closed lips.'}
    (directory/'mouth-evidence-v13.json').write_text(json.dumps(record, indent=2)+'\n')
    modes = ['balanced', 'raking_left']
    old = render(before, np.zeros(len(before)), top, cameras, directory/'before', modes)
    new = render(after, np.zeros(len(after)), top, cameras, directory/'after', modes)
    for mode in modes:
        sheet = Image.new('RGB', (512*len(cameras), 1080), '#eeeeee')
        draw = ImageDraw.Draw(sheet)
        for row, (label, images) in enumerate([('before', old), ('candidate', new)]):
            digest = source_hashes[label][:12]
            for col, camera in enumerate(cameras):
                draw.text((col*512+8, row*540+8), label+' '+digest+' | '+camera['name'], fill='#222222')
                sheet.paste(images[camera['name'], mode], (col*512, row*540+28))
        sheet.save(directory/('mouth-'+mode+'-comparison-v13.jpg'), quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--intersections', action='store_true')
    parser.add_argument('--no-render', action='store_true')
    parser.add_argument('--ear-scope', type=Path, help='Visually reviewed, v12-fixed true pinna scope; legacy ear sets remain fully reported.')
    parser.add_argument('--mouth-reference', type=Path, help='Explicit independently reviewed closed-lip unfolding reference, with fixed topology and hash-bound inputs.')
    a = parser.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    before = mesh(a.baseline/'fitted-vertices.bin'); after = mesh(a.candidate/'fitted-vertices.bin')
    assert before.shape == after.shape and np.isfinite(before).all() and np.isfinite(after).all()
    fit = read(a.baseline/'fitted.json'); plane = fit['referencePolicy']['symmetryPlaneXMetres']
    donor_reference = donor_reference_native(before, plane)
    eye_file = a.candidate/'eye-mirror-pairs-v13.npz'
    eye_mapping = dict(np.load(eye_file)) if eye_file.exists() else None
    ear_scope = dict(np.load(a.ear_scope)) if a.ear_scope else None
    mouth_reference = load_mouth_reference(a.mouth_reference, mesh_sha(before)) if a.mouth_reference else None
    reviewed_ear_ids = ear_scope['l2'] if ear_scope is not None else None
    candidate_fit = read(a.candidate/'fitted.json') if (a.candidate/'fitted.json').exists() else fit
    report = {'version': 13, 'baseline_native_sha256': mesh_sha(before),
              'candidate_native_sha256': mesh_sha(after),
              'audit_script_sha256': sha(__file__), 'geometry_guards': {}, 'checks': {}, 'errors': [],
              'optional_candidate_inputs_present': {'fitted_json': (a.candidate/'fitted.json').exists(),
                                                    'fitted_displacement': (a.candidate/'fitted-displacement.bin').exists(),
                                                    'eye_mirror_pairs': eye_mapping is not None},
              'method': __doc__, 'fixed_domain_definition': 'Paired union of v12 exterior skin; symmetric paired coordinates Y185..375mm, Z>=30mm, abs(X-plane)<=94mm. Full established mirrored ear/root set and oral lining excluded. Eyelids and vermilion remain included. Original complete_facial_surface envelope is unchanged and includes some anterior neck. Additional facial_core requires Y>=190mm and Y+Z>=270mm; remaining envelope is explicitly reported as submental_neck_transition. The newly authorized ear-face join is separately audited as the original full_mirrored set minus the supplied visually reviewed pinna scope (paired legacy full_anatomical set if none supplied); it is never silently removed from reporting. All masks are based only on v12.',
              'normal_metric_definition': 'Area-weighted welded normals. Highpass is angle to 16 fixed quad-graph half-steps of neighbor averaging; graph inverse-edge weights frozen on v12. Region counts/weights are fixed. Descriptive anatomy-sensitive normal variation, not an independent aesthetic score.',
              'normal_orientation_guard': 'All triangle normal turns relative to v12 are retained. A turn over 90 degrees is not alone a geometric inversion during authorized positive-X donor mirroring. In the fixed face box Y190..375mm, Z>=30mm, abs(X-plane)<=94mm, such a turn is additionally compared to an independent mirrored-v12 donor surface; it remains unexplained if over 90 degrees to both references. Outside that face box only v12 is accepted. Nonadjacent intersections are tested separately when requested.',
              'normal_pipeline': {'welded_before_uv_scatter': True, 'normal_map_in_clay': False,
                                  'runtime_recomputes_after_deformation': True, 'uv_seam_normals_shared': True,
                                  'software_pixel_normal_renormalized': True,
                                  'files': {p: sha(ROOT/p) for p in ['dist/vendor/SubdivisionSurface.js', 'dist/vendor/SoftwareRenderer.js', 'dist/app.js']}}}
    if eye_mapping is not None:
        report['eye_mapping_sha256'] = sha(eye_file); report['eye_surface_audit'] = {}
        report['checks']['eye_mapping_plane_agrees'] = abs(float(eye_mapping['plane_x_m'])-plane) < 1e-12
    if ear_scope is not None:
        report['reviewed_ear_scope'] = {'source': str(a.ear_scope), 'sha256': sha(a.ear_scope),
            'review': 'Three fixed v12 front/side/back colored views independently inspected: helix, antihelix, concha, tragus, lobule and the narrow root remain protected. The orange release is adjacent face/scalp; legacy broad UV-derived ear labels remain displacement reports.'}
    if mouth_reference is not None:
        report['reviewed_mouth_reference'] = {
            'directory': str(a.mouth_reference), 'manifest_sha256': mouth_reference['manifest_sha256'],
            'review': mouth_reference['review'], 'checks': mouth_reference['checks'], 'levels': {}}
        report['checks']['reviewed_mouth_reference_provenance_valid'] = all(mouth_reference['checks'].values())
        report['checks']['reviewed_mouth_final_global_contact_check_requested'] = bool(a.intersections)
        report['normal_orientation_guard'] += (' A supplied reviewed inner-mouth unfolding is an additional explicit reference. Its fixed original eleven-ring topology, source/rebuilt hashes, unchanged deep rows, exact final inner controls, and exact continuous triangle-area extrema are verified. Raw v12 turns and the donor-only unexplained count remain reported. The final independent global-contact and closed-lip exposure gates also apply.')
    for level in [0, 1, 2]:
        stencil = load_npz(SUB/f'stencil_l{level}.npz'); top = dict(np.load(SUB/f'topology_l{level}.npz'))
        if eye_mapping is not None:
            eye_report = eye_surface_audit(before, after, eye_mapping, plane, stencil, top)
            report['eye_surface_audit'][str(level)] = eye_report
            report['checks'][f'l{level}_eye_correspondence_and_geometry'] = bool(
                eye_report['stencil_bijection'] and eye_report.get('oriented_quad_bijection', False) and
                eye_report.get('native_material_pair_match', False) and
                eye_report.get('mirror_error_mm', {}).get('max', np.inf) < .0001 and
                eye_report.get('donor_displacement_mm', {}).get('max', np.inf) == 0 and
                eye_report.get('degenerate_after', 1) <= eye_report.get('degenerate_before', 0))
        b = np.asarray(stencil@before, np.float32); v = np.asarray(stencil@after, np.float32)
        tri = top['triangles']; skin_tri = tri[np.all(top['component_id'][tri] == 0, axis=1)]
        nb, area, fb = normals(b, skin_tri); nv, _, fv = normals(v, skin_tri)
        ab = np.linalg.norm(fb, axis=1); av = np.linalg.norm(fv, axis=1)
        moved = np.any(b != v, axis=1); affected = np.any(moved[skin_tri], axis=1)
        dot = np.sum(fb*fv, axis=1)/np.maximum(ab*av, 1e-30)
        reference = np.asarray(stencil@donor_reference, np.float32)
        fr = normals(reference, skin_tri)[2]; ar = np.linalg.norm(fr, axis=1)
        donor_dot = np.sum(fr*fv, axis=1)/np.maximum(ar*av, 1e-30)
        fixed_face = ((b[:, 1] >= .190) & (b[:, 1] <= .375) & (b[:, 2] >= .030) &
                      (np.abs(b[:, 0]-plane) <= .094))
        donor_allowed = np.all(fixed_face[skin_tri], axis=1)
        unexplained_turn = (dot <= 0) & ((donor_dot <= 0) | ~donor_allowed)
        donor_explained = int(((dot <= 0) & ~unexplained_turn).sum())
        donor_only_unexplained = int(unexplained_turn.sum())
        mouth_explained = np.zeros(len(skin_tri), bool)
        if mouth_reference is not None:
            mouth_explained, mouth_audit = reviewed_mouth_turns(after, stencil, top, skin_tri,
                unexplained_turn, mouth_reference, a.out/'inner-mouth-path', level)
            unexplained_turn = unexplained_turn & ~mouth_explained
            report['reviewed_mouth_reference']['levels'][str(level)] = mouth_audit
            report['checks'][f'l{level}_reviewed_mouth_reference_and_paths_valid'] = all(mouth_audit['checks'].values())
        guard = {'skin_triangles': len(skin_tri), 'affected_triangles': int(affected.sum()),
                 'degenerate_before': int((ab < 1e-12).sum()), 'degenerate_after': int((av < 1e-12).sum()),
                 'normal_turn_over_90_degrees': int((dot <= 0).sum()),
                 'normal_turn_explained_by_authorized_donor': donor_explained,
                 'normal_turn_unexplained_by_v12_or_mirrored_donor': donor_only_unexplained,
                 'normal_turn_explained_by_reviewed_inner_page_unfolding': int(mouth_explained.sum()),
                 'unexplained_normal_turn_over_90_degrees': int(unexplained_turn.sum()),
                 'minimum_area_ratio': float((av/np.maximum(ab, 1e-30)).min()),
                 'maximum_area_ratio': float((av/np.maximum(ab, 1e-30)).max()),
                 'affected_max_normal_turn_degrees': float(np.degrees(np.arccos(np.clip(dot[affected], -1, 1))).max()) if affected.any() else 0.}
        report['geometry_guards'][str(level)] = guard
        report['checks'][f'l{level}_no_new_degenerate_or_unexplained_normal_turn'] = guard['degenerate_after'] <= guard['degenerate_before'] and guard['unexplained_normal_turn_over_90_degrees'] == 0
        if level != 2:
            continue
        pair = np.load(ROOT/'.work/refine-v7/appearance/symmetry/subdivision-mirror-l2.npz')['vertex_pair']
        domains = fixed_domains(b, top, pair, plane, reviewed_ear_ids)
        report['symmetry'] = {name: {'before': symmetry(b, nb, area, np.flatnonzero(mask), pair, plane),
                                     'after': symmetry(v, nv, area, np.flatnonzero(mask), pair, plane)} for name, mask in domains.items()}
        edges, length, avg = graph(top, b)
        old_metrics, old_residual = smoothness(b, nb, area, edges, length, avg, domains)
        new_metrics, new_residual = smoothness(v, nv, area, edges, length, avg, domains)
        report['smoothness'] = {name: {'before': old_metrics[name], 'after': new_metrics[name]} for name in domains}
        fixed = np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
        protected = {k: fixed[k] for k in ['lip_surface_l2', 'oral_surface_l2', 'eyelid_surface_l2', 'non_skin_surface_l2']}
        protected['eye_components_l2'] = np.flatnonzero(np.isin(top['component_id'], [1, 2]))
        protected['oral_components_l2'] = np.flatnonzero(np.isin(top['component_id'], [3, 4, 5]))
        ear_data = np.load(ROOT/'scripts/data/v11/ears/final/ear-support-v11.npz')
        protected['full_mirrored_ear_l2'] = ear_data['full_mirrored_l2']
        anatomical_ids = ear_data['full_anatomical_l2']
        protected['full_anatomical_ear_l2'] = np.unique(np.r_[anatomical_ids, pair[anatomical_ids]])
        hard_ids = protected['full_anatomical_ear_l2'] if reviewed_ear_ids is None else np.unique(np.r_[reviewed_ear_ids, pair[reviewed_ear_ids]])
        protected['reviewed_pinna_l2'] = hard_ids
        report['protected_surfaces'] = {k: stats(np.linalg.norm(v[ids].astype(float)-b[ids], axis=1)*1000) for k, ids in protected.items()}
        report['reviewed_pinna_symmetry'] = {'before': symmetry(b, nb, area, hard_ids, pair, plane),
                                           'after': symmetry(v, nv, area, hard_ids, pair, plane)}
        report['checks']['oral_component_geometry_unchanged'] = report['protected_surfaces']['oral_components_l2']['max'] == 0
        report['checks']['reviewed_complete_pinna_geometry_unchanged'] = report['protected_surfaces']['reviewed_pinna_l2']['max'] == 0
        report['preservation_policy'] = 'Visually reviewed complete pinna plus narrow root and components 3/4/5 (oral) are hard protected. The user goal authorizes smoothing the adjacent ear-face join. Both former full_mirrored and full_anatomical broad UV-derived domains are retained verbatim as displacement reports; the released transition is separately audited. Without a reviewed scope input, the paired legacy full_anatomical set is the conservative default. Eyelid/lip transition edits and registration of eye components 1/2 are authorized for symmetry and reported separately; expression, lash and globe fit are checked by the integrating agent.'
        report['ear_protection_scope'] = {'original_full_mirrored_count': int(len(protected['full_mirrored_ear_l2'])),
            'stored_full_anatomical_count': int(len(anatomical_ids)), 'paired_full_anatomical_count': int(len(protected['full_anatomical_ear_l2'])),
            'reviewed_pinna_count': int(len(hard_ids)),
            'anatomical_outside_old_mirrored_count': int(len(np.setdiff1d(protected['full_anatomical_ear_l2'], protected['full_mirrored_ear_l2']))),
            'separate_transition_count': int(domains['ear_face_transition'].sum())}
        close_cameras = mouth_cameras(fit)
        report['neutral_oral_exposure'] = {
            'method': 'Actual nearest-hit component-3/4/5 coverage in four fixed close views of the level-2 surface. White material and all components included. Counts are diagnostic pixel coverage, not an all-angle collision proof.',
            'cameras': close_cameras,
            'before': oral_component_exposure(b, top, close_cameras),
            'after': oral_component_exposure(v, top, close_cameras)}
        report['checks']['neutral_closed_lips_no_new_exposed_oral_components'] = all(
            report['neutral_oral_exposure']['after'][c['name']]['oral_component_pixels'] <=
            report['neutral_oral_exposure']['before'][c['name']]['oral_component_pixels']
            for c in close_cameras)
        ear_controls = np.unique(stencil[hard_ids].indices)
        if ear_scope is not None:
            report['checks']['reviewed_ear_scope_complete_stencil'] = len(np.setdiff1d(ear_controls, ear_scope['native'])) == 0
        np.savez_compressed(a.out/'fixed-ear-protection-v13.npz', reviewed_pinna_l2=hard_ids, native_controls=ear_controls,
                            legacy_anatomical_l2=protected['full_anatomical_ear_l2'], legacy_complete_l2=protected['full_mirrored_ear_l2'],
                            baseline_native_sha256=report['baseline_native_sha256'])
        np.savez_compressed(a.out/'fixed-facial-domains-v13.npz', **{k: np.flatnonzero(v) for k, v in domains.items()},
                            baseline_native_sha256=report['baseline_native_sha256'], symmetry_plane_x_m=plane)
        if not a.no_render:
            cameras = diagnostic_cameras(fit); (a.out/'review-cameras-v13.json').write_text(json.dumps(cameras, indent=2)+'\n')
            first = render(b, old_residual, top, cameras, a.out/'before')
            last = render(v, new_residual, top, cameras, a.out/'after')
            for mode in ['balanced', 'raking_left', 'raking_right', 'normal_highpass']:
                sheet = Image.new('RGB', (512*len(cameras), 1080), '#eeeeee'); draw = ImageDraw.Draw(sheet)
                for row, (label, images) in enumerate([('v12', first), ('candidate', last)]):
                    for col, camera in enumerate(cameras):
                        draw.text((col*512+8, row*540+8), label+' | '+camera['name']+' | '+mode, fill='#222222')
                        sheet.paste(images[camera['name'], mode], (col*512, row*540+28))
                sheet.save(a.out/('face-'+mode+'-comparison-v13.jpg'), quality=92)
            render_mouth_evidence(b, v, top, fit, a.out/'mouth',
                                 {'before': report['baseline_native_sha256'],
                                  'candidate': report['candidate_native_sha256']})
    if (a.candidate/'fitted.json').exists():
        report['checks']['cameras_identity_expression_unchanged'] = all(candidate_fit[k] == fit[k] for k in ['identity', 'expression', 'cameras', 'referencePolicy'])
    if (a.candidate/'fitted-displacement.bin').exists():
        bind0 = mesh(a.baseline/'fitted-displacement.bin'); bind1 = mesh(a.candidate/'fitted-displacement.bin')
        report['native_bind_delta_max_error_m'] = float(np.abs((after.astype(float)-before)-(bind1.astype(float)-bind0)).max())
        report['checks']['native_bind_delta_agree'] = report['native_bind_delta_max_error_m'] < 1e-7
    if a.intersections:
        inputs = a.out/'intersections/inputs'; inputs.mkdir(parents=True, exist_ok=True)
        before.tofile(inputs/'baseline-native.bin'); after.tofile(inputs/'candidate-native.bin')
        run = subprocess.run([sys.executable, str(ROOT/'scripts/audit_anatomy_intersections_v8.py'),
                        '--baseline', str(inputs/'baseline-native.bin'), '--candidate', str(inputs/'candidate-native.bin'),
                        '--out', str(a.out/'intersections')], check=False)
        intersection_report = a.out/'intersections/local-intersection-audit-v8.json'
        report['intersections'] = read(intersection_report) if intersection_report.exists() else {'status': 'audit-failed', 'returncode': run.returncode}
        report['raw_zero_new_intersections'] = run.returncode == 0 and report['intersections']['status'] == 'pass'
        if 'levels' in report['intersections']:
            report['mirror_contact_classification'] = classify_intersections(before, after, report['intersections'], a.out/'intersections/mirror-classification')
            report['mirror_contact_limits'] = 'An inherited contact is an existing baseline triangle or quad interaction at the officially mirrored location. This classification does not declare the underlying anatomy intersection-free or measure penetration depth; raw counts and exact/quad classes remain in the report. Unexplained new pairs are never removed by a spatial or anatomical tolerance.'
            report['strict_zero_new_unexplained_intersections'] = all(v['unexplained_new_count'] == 0 for v in report['mirror_contact_classification'].values())
            report['new_contact_visibility'] = contact_visibility(after, report['mirror_contact_classification'], fit)
            (a.out/'intersections/new-contact-visibility-v13.json').write_text(json.dumps(report['new_contact_visibility'], indent=2)+'\n')
            report['checks']['no_new_exposed_or_unbounded_nonadjacent_contacts_l0_l1_l2'] = all(v['requires_review'] == 0 for v in report['new_contact_visibility']['levels'].values())
        else:
            report['checks']['no_new_exposed_or_unbounded_nonadjacent_contacts_l0_l1_l2'] = False
    report['errors'] = [k for k, value in report['checks'].items() if not value]
    report['status'] = 'pass' if not report['errors'] else 'rejected'
    report['scope'] = 'Numerical geometry checks only; full-face symmetry residual and anatomical high-frequency normals are retained rather than hidden by a smaller acceptance ROI. Actual browser visual acceptance and expression tests remain separate.'
    (a.out/'face-surface-audit-v13.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'status': report['status'], 'checks': report['checks'], 'errors': report['errors'],
                      'full_face_symmetry': report['symmetry']['complete_facial_surface'],
                      'regional_highpass_rms': {k: {phase: v[phase]['normal_highpass_degrees']['rms'] for phase in ['before', 'after']} for k, v in report['smoothness'].items()}}, indent=2))
    raise SystemExit(0 if report['status'] == 'pass' else 1)


if __name__ == '__main__':
    main()
