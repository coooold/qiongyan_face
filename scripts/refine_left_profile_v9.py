#!/usr/bin/env python3
"""Fit the photographed left chin profile with shared symmetric increments.

The fixed v8 surface is transported by a coarse cubic longitudinal field, with
quintic compact joins. Paired native controls receive identical Y/Z increments
and zero X increment. The actual subdivided lips, mouth lining, and complete
v8 ear/nose deformation support are frozen through all their native stencils.
No camera, GNM coefficient, texture, or topology is optimized by this script.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix, load_npz
from scipy.sparse.csgraph import dijkstra

from correct_oral_clearance import oral_faces
from fit_profile_lips import profile_observations, preservation_observations, project, closest_polyline
from mirror_jaw_surface_v7 import mirror_map, check_topology, c2
from raster_backend import RasterBackend
from refine_chin_sections_v6 import native_exterior_uv


LOWER = ['labiomental_chin', 'submental', 'throat_neck']


def stats(values):
    values = np.asarray(values, float)
    return {'count': int(values.size), 'rmse': float(np.sqrt(np.mean(values**2))) if values.size else 0.,
            'p95': float(np.percentile(values, 95)) if values.size else 0.,
            'max': float(values.max()) if values.size else 0.}


def profile_score(records, view):
    selected = [r for r in records if r['view'] == view and r['segment'] in LOWER]
    return float(np.sqrt(sum(r['count'] * r['ordered_rmse_px']**2 for r in selected) /
                         sum(r['count'] for r in selected)))


def source_distance_metrics(samples, polylines):
    """Frozen source points to actual rendered contour, no arc reparameterization."""
    result = {}
    for view in samples['views']:
        vi = view['view']
        groups, squared = {}, []
        for group in view['groups']:
            if group['name'] not in LOWER:
                continue
            points = np.asarray(group['points'], float)
            nearest, _ = closest_polyline(points, polylines[vi])
            distance = np.linalg.norm(nearest - points, axis=1)
            groups[group['name']] = {'rmse_px': float(np.sqrt(np.mean(distance**2))),
                                      'max_px': float(distance.max()), 'distances_px': distance.tolist()}
            squared.extend((distance**2).tolist())
        result[str(vi)] = {'lower_rmse_px': float(np.sqrt(np.mean(squared))), 'groups': groups}
    return result


def source_acceptance(measured, baseline, group_allowance, maximum_allowance):
    reasons = []
    for name in LOWER:
        new = measured['4']['groups'][name]
        old = baseline['4']['groups'][name]
        if new['rmse_px'] > old['rmse_px'] + group_allowance + 1e-8:
            reasons.append(f'right {name} RMSE exceeds frozen v8 + {group_allowance} px')
        if new['max_px'] > old['max_px'] + maximum_allowance + 1e-8:
            reasons.append(f'right {name} maximum absolute error exceeds frozen v8 + {maximum_allowance} px')
    return not reasons, reasons


def complete_protection(base, model, top0, S2, top2, pair, ear_path, nose_path):
    """Freeze surfaces, then their whole CC stencils, then the mirror closure."""
    n = len(base)
    uv, exterior, oral0 = native_exterior_uv(top0, n)
    ruv = top2['render_uv']
    lip = ((ruv[:, 0] > .425) & (ruv[:, 0] < .575) &
           (ruv[:, 1] > .449) & (ruv[:, 1] < .505))
    lip2 = np.unique(top2['render_to_vertex'][lip])
    oral = oral_faces(ruv, top2['render_triangles'], top2['render_triangle_material'])
    oral2 = np.unique(top2['render_to_vertex'][top2['render_triangles'][oral]])
    ear = dict(np.load(ear_path))
    nose = dict(np.load(nose_path))
    ear2 = np.flatnonzero(np.linalg.norm(S2 @ ear['delta'].astype(float), axis=1) > 1e-12)
    ear2 = np.unique(np.r_[ear2, ear['anatomical_lobule_l2']])
    nose2 = np.flatnonzero(np.linalg.norm(S2 @ nose['delta'].astype(float), axis=1) > 1e-12)
    named = {'actual_lip_l2': lip2, 'actual_oral_l2': oral2,
             'v8_ear_l2': ear2, 'v8_nose_l2': nose2}
    protected_surface = np.unique(np.concatenate(list(named.values())))
    protected = np.unique(np.r_[S2[protected_surface].indices, oral0,
                               np.flatnonzero(model['component_id'] != 0)])
    protected = np.unique(np.r_[protected, pair[protected]])
    return protected, named, exterior, uv


def make_basis(base, model, top0, protected, exterior, pair, transition_mm, edge_metric):
    """Even fields on the paired surface; the medial field has no X motion."""
    n = len(base)
    skin = model['component_id'] == 0
    ns = int(skin.sum())
    # Pair averages are chart coordinates only; they never replace the v8 mesh.
    sym = .5 * (base + base[pair]) * 1000
    sym[:, 0] = .5 * (base[:, 0] - base[pair, 0]) * 1000
    x, y, z = np.abs(sym[:, 0]), sym[:, 1], sym[:, 2]
    t = (y + z) / np.sqrt(2)
    knots = np.r_[[110.] * 4, np.arange(125., 281., 15.), [295.] * 4]
    B = BSpline.design_matrix(np.clip(t, 110., 295.), knots, 3).toarray()
    # True quad edges avoid triangulation-diagonal anisotropy in the join.
    q = top0['quads']
    q = q[np.all(skin[q], axis=1)]
    edges = np.unique(np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]],
                                             q[:, [2, 3]], q[:, [3, 0]]]), axis=1), axis=0)
    first = np.linalg.norm(base[edges[:, 0]] - base[edges[:, 1]], axis=1)
    second = np.linalg.norm(base[pair[edges[:, 0]]] - base[pair[edges[:, 1]]], axis=1)
    # The shorter side controls the common protection distance. Averaging can
    # underestimate the gradient on the physically compressed side of a pair.
    lengths = np.minimum(first, second) if edge_metric == 'min' else .5 * (first + second)
    graph = coo_matrix((np.r_[lengths, lengths],
                        (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                       shape=(ns, ns)).tocsr()
    distance = np.full(n, np.inf)
    distance[:ns] = dijkstra(graph, directed=False, indices=protected[protected < ns], min_only=True)
    mask = (c2((y - 125.) / 30.) * c2((252. - y) / 25.) *
            c2((z - 15.) / 25.) * c2((75. - x) / 25.) *
            c2(distance * 1000 / transition_mm))
    mask *= skin & exterior
    mask = np.minimum(mask, mask[pair])
    mask[protected] = 0.
    F = B * mask[:, None]
    # Enforce exact equality even if shortest-path tie resolution differed.
    F = .5 * (F + F[pair])
    if np.max(np.abs(F - F[pair])) != 0:
        raise ValueError('Asymmetric field basis')
    return F, mask, knots, t, distance


def geometry_metrics(before, after, tri, component):
    tri = tri[np.all(component[tri] == 0, axis=1)]
    n0 = np.cross(before[tri[:, 1]] - before[tri[:, 0]], before[tri[:, 2]] - before[tri[:, 0]])
    n1 = np.cross(after[tri[:, 1]] - after[tri[:, 0]], after[tri[:, 2]] - after[tri[:, 0]])
    a0, a1 = np.linalg.norm(n0, axis=1), np.linalg.norm(n1, axis=1)
    changed = np.max(np.linalg.norm(after[tri] - before[tri], axis=2), axis=1) > 1e-10
    cosine = np.einsum('ij,ij->i', n0, n1) / np.maximum(a0 * a1, 1e-30)
    ratios = a1 / np.maximum(a0, 1e-30)
    return {'skin_triangles': len(tri), 'affected_triangles': int(changed.sum()),
            'normal_turn_over_90deg_vs_v8': int((cosine <= 0).sum()),
            'max_normal_turn_degrees_affected': float(np.degrees(np.arccos(np.clip(cosine[changed], -1, 1))).max()) if changed.any() else 0.,
            'degenerate': int((a1 < 1e-12).sum()),
            'min_area_ratio_affected': float(ratios[changed].min()) if changed.any() else 1.,
            'max_area_ratio_affected': float(ratios[changed].max()) if changed.any() else 1.,
            'finite': bool(np.isfinite(after).all())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['baseline', 'model', 'subdivision', 'profiles', 'observations',
                'reference', 'ear-support', 'nose-support', 'out']:
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--iterations', type=int, default=4)
    parser.add_argument('--max-displacement-mm', type=float, default=4.)
    parser.add_argument('--protection-transition-mm', type=float, default=18.)
    parser.add_argument('--pair-edge-metric', choices=['min', 'mean'], default='min')
    parser.add_argument('--right-weight', type=float, default=.30)
    parser.add_argument('--other-view-weight', type=float, default=.28)
    parser.add_argument('--fixed-source-samples')
    parser.add_argument('--right-regression-limit-px', type=float, default=.5)
    parser.add_argument('--right-maximum-regression-limit-px', type=float, default=1.)
    parser.add_argument('--selected-iteration', type=int)
    args = parser.parse_args()
    started = time.time()
    src, sub, out = Path(args.baseline), Path(args.subdivision), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = dict(np.load(args.model))
    base = np.fromfile(src / 'fitted-vertices.bin', '<f4').reshape(-1, 3).astype(float)
    old_disp = np.fromfile(src / 'fitted-displacement.bin', '<f4').reshape(-1, 3).astype(float)
    fit = json.loads((src / 'fitted.json').read_text())
    views = json.loads(Path(args.profiles).read_text())['views']
    observations = json.loads(Path(args.observations).read_text())
    if isinstance(observations, dict):
        observations = observations['observations']
    n = len(base)
    pair = mirror_map(n)
    topology_check = check_topology(model, pair)
    S1, S2 = [load_npz(sub / f'stencil_l{k}.npz') for k in [1, 2]]
    top0, top1, top2 = [dict(np.load(sub / f'topology_l{k}.npz')) for k in [0, 1, 2]]
    protected, surfaces, exterior, uv = complete_protection(
        base, model, top0, S2, top2, pair, args.ear_support, args.nose_support)
    F, mask, knots, chart_t, distance = make_basis(
        base, model, top0, protected, exterior, pair, args.protection_transition_mm, args.pair_edge_metric)
    nb = F.shape[1]
    backend = RasterBackend()
    _, before1, _ = profile_observations(base, fit['cameras'], views, S1, top1['triangles'], backend)
    samples, source_before = None, None
    if args.fixed_source_samples:
        samples = json.loads(Path(args.fixed_source_samples).read_text())
        if samples['source_sha256'] != hashlib.sha256(Path(args.reference).read_bytes()).hexdigest():
            raise ValueError('Frozen source samples belong to a different photograph')
        _, _, baseline_polylines = profile_observations(base, fit['cameras'], views, S2, top2['triangles'], backend)
        source_before = source_distance_metrics(samples, baseline_polylines)
    static = preservation_observations(base, fit['cameras'], observations, S1, top1['triangles'], backend)
    static = [{**o, 'weight': o['weight'] * args.other_view_weight}
              for o in static if o['view'] in [0, 1, 3, 5]]
    # Smooth longitudinal curvature, with a very small zero-motion prior.
    D2 = np.diff(np.eye(nb), n=2, axis=0)
    regularizer = np.zeros((len(D2) * 2, nb * 2))
    regularizer[:len(D2), :nb] = D2 * .45
    regularizer[len(D2):, nb:] = D2 * .45
    bounds = np.full(nb * 2, args.max_displacement_mm)
    coeff = np.zeros(nb * 2)
    history = []
    best_score = (source_before['2']['lower_rmse_px'] + .7 * source_before['4']['lower_rmse_px']
                  if samples else profile_score(before1, 2) + .1 * profile_score(before1, 4))
    best = (best_score, -1, coeff.copy())

    def displacement(c):
        delta = np.zeros_like(base)
        delta[:, 1] = F @ c[:nb] * .001
        delta[:, 2] = F @ c[nb:] * .001
        return delta

    for iteration in range(args.iterations):
        current = base + displacement(coeff)
        dynamic, _, _ = profile_observations(current, fit['cameras'], views, S1, top1['triangles'], backend)
        constraints = list(static)
        for item in dynamic:
            if item['segment'] not in LOWER:
                continue
            weight = 2.5 if item['view'] == 2 else args.right_weight
            # Full endpoint position is semantic; interior samples constrain
            # only contour-normal distance, not tangential parameterization.
            constraints.append({**item, 'weight': weight})
        rows, rhs = [], []
        for item in constraints:
            ids, weights = np.asarray(item['ids']), np.asarray(item['weights'])
            row = weights @ F[ids]
            if np.max(np.abs(row)) < 1e-12:
                continue
            camera = fit['cameras'][item['view']]
            P = np.asarray(camera['R'])[:2] * np.asarray([[camera['scale']], [-camera['scale']]]) * .001
            axes = np.asarray(item.get('image_basis', np.eye(2)))
            P = axes @ P
            error = axes @ (np.asarray(item['target']) - project((weights @ base[ids])[None], camera)[0, :2])
            for k in range(len(error)):
                rows.append(np.r_[row * P[k, 1], row * P[k, 2]] * item['weight'])
                rhs.append(error[k] * item['weight'])
        matrix = np.vstack([rows, regularizer, np.eye(nb * 2) * .06])
        target = np.r_[rhs, np.zeros(len(regularizer) + nb * 2)]
        solution = lsq_linear(matrix, target, bounds=(-bounds, bounds), tol=1e-11, max_iter=500)
        if not solution.success:
            raise RuntimeError(solution.message)
        proposed = solution.x
        step = displacement(proposed - coeff)
        proposed = coeff + (proposed - coeff) * min(1., 1.25 / max(np.linalg.norm(step, axis=1).max() * 1000, 1e-20))
        proposed *= min(1., args.max_displacement_mm / max(np.linalg.norm(displacement(proposed), axis=1).max() * 1000, 1e-20))
        coeff = proposed
        _, measured, _ = profile_observations(base + displacement(coeff), fit['cameras'], views, S1, top1['triangles'], backend)
        left, right = profile_score(measured, 2), profile_score(measured, 4)
        score = left + .1 * right
        eligible, rejection_reasons, source_measurement = True, [], None
        if samples:
            _, _, polylines = profile_observations(base + displacement(coeff), fit['cameras'], views, S2, top2['triangles'], backend)
            source_measurement = source_distance_metrics(samples, polylines)
            score = source_measurement['2']['lower_rmse_px'] + .7 * source_measurement['4']['lower_rmse_px']
            eligible, rejection_reasons = source_acceptance(source_measurement, source_before,
                args.right_regression_limit_px, args.right_maximum_regression_limit_px)
        record = {'iteration': iteration, 'left_lower_profile_rmse_px': left,
                  'right_lower_profile_rmse_px': right, 'selection_score': score,
                  'max_increment_mm': float(np.linalg.norm(displacement(coeff), axis=1).max() * 1000),
                  'lsq_success': bool(solution.success),
                  'source_acceptance_eligible': eligible, 'source_rejection_reasons': rejection_reasons,
                  'source_nearest_curve_l2': source_measurement,
                  'field_coefficients_mm': coeff.tolist(),
                  'profiles': [r for r in measured if r['segment'] in LOWER]}
        history.append(record)
        print(json.dumps({k: v for k, v in record.items() if k not in ['profiles', 'source_nearest_curve_l2', 'field_coefficients_mm']}), flush=True)
        if eligible and ((args.selected_iteration is None and score < best[0]) or args.selected_iteration == iteration):
            best = (score, iteration, coeff.copy())

    if args.selected_iteration is not None and best[1] != args.selected_iteration:
        raise ValueError('Preselected iteration did not pass the fixed acceptance gates')
    coeff = best[2]
    unguarded = displacement(coeff)
    # A single scalar guard preserves the linear symmetry constraint. No
    # asymmetric per-vertex clamp is allowed after solving the shared field.
    guard_scale = 1.
    for attempt in range(12):
        delta = unguarded * guard_scale
        geometry = {}
        accepted = True
        for level, S, top in [(0, None, top0), (1, S1, top1), (2, S2, top2)]:
            b = base if S is None else S @ base
            v = base + delta if S is None else S @ (base + delta)
            m = geometry_metrics(b, v, top['triangles'], top['component_id'])
            geometry[str(level)] = m
            accepted &= (m['degenerate'] == 0 and m['normal_turn_over_90deg_vs_v8'] == 0 and
                         m['max_normal_turn_degrees_affected'] < 60. and
                         m['min_area_ratio_affected'] > .5 and m['max_area_ratio_affected'] < 1.8)
        if accepted:
            break
        guard_scale *= .8
    else:
        raise RuntimeError('Whole-field geometry guard could not accept the candidate')
    coeff *= guard_scale
    result = (base + displacement(coeff)).astype('<f4')
    actual = result.astype(float) - base
    if np.max(np.abs(actual[protected])) != 0:
        raise ValueError('A frozen control moved')
    pair_error = actual[pair] - actual * np.array([-1., 1., 1.])
    exact_error = displacement(coeff)[pair] - displacement(coeff) * np.array([-1., 1., 1.])
    if np.max(np.abs(exact_error)) > 1e-14:
        raise ValueError('Shared field violates mirror increment constraint')
    result.tofile(out / 'fitted-vertices.bin')
    (old_disp + actual).astype('<f4').tofile(out / 'fitted-displacement.bin')
    actual.astype('<f4').tofile(out / 'profile-delta.bin')
    (base - old_disp).astype('<f4').tofile(out / 'native-vertices.bin')
    np.savez_compressed(out / 'texture_inputs.npz', vertices=result,
                        cameras=np.asarray([c['R'] for c in fit['cameras']]),
                        scales=np.asarray([c['scale'] for c in fit['cameras']]),
                        translations=np.asarray([[c['tx'], c['ty']] for c in fit['cameras']]))
    np.savez_compressed(out / 'profile-support.npz', delta=actual, intended_delta=displacement(coeff),
                        mask=mask, coefficients=coeff, knots=knots, chart_t=chart_t,
                        protection_distance_m=distance, native_pair=pair, protected_native=protected,
                        **surfaces)
    for name, path in [('profile-targets.json', args.profiles), ('observations.json', args.observations)]:
        (out / name).write_bytes(Path(path).read_bytes())
    before_after = {}
    source_after = None
    for level, S, top in [(1, S1, top1), (2, S2, top2)]:
        _, mb, pb = profile_observations(base, fit['cameras'], views, S, top['triangles'], backend)
        _, ma, pa = profile_observations(result, fit['cameras'], views, S, top['triangles'], backend)
        before_after[str(level)] = {'before': mb, 'after': ma,
            'combined_lower_profile': {'left_before_px': profile_score(mb, 2), 'left_after_px': profile_score(ma, 2),
                                       'right_before_px': profile_score(mb, 4), 'right_after_px': profile_score(ma, 4)}}
        if samples and level == 2:
            source_after = source_distance_metrics(samples, pa)
        image = Image.open(args.reference).convert('RGB')
        draw = ImageDraw.Draw(image)
        for view in views:
            vi = view['view']
            offset = np.array([vi % 3 * 512, vi // 3 * 512])
            target = np.vstack([np.asarray(s['points']) for s in view['segments']])
            draw.line([tuple(p + offset) for p in target], fill='#22b04b', width=2)
            for points, color in [(pb[vi], '#ff851b'), (pa[vi], '#007dff')]:
                draw.line([tuple(p + offset) for p in points], fill=color, width=1)
        image.save(out / f'profile-overlay-l{level}.png')
    protection_report = {name: stats(np.linalg.norm(S2[ids] @ actual, axis=1) * 1000)
                         for name, ids in surfaces.items()}
    report = {'method': __doc__, 'parameters': vars(args), 'baseline': 'published-v8',
              'camera_refit': False, 'native_identity_refit': False, 'expression_refit': False,
              'texture_modified': False, 'coefficient_count': len(coeff),
              'selected_iteration': best[1], 'selection_rule': (
                  'Minimum fixed-source L2 nearest-curve left lower-profile RMSE + 0.7 times right RMSE; '
                  f'right lower segment RMSE may worsen by at most {args.right_regression_limit_px} px, '
                  f'and right segment maximum absolute error by at most {args.right_maximum_regression_limit_px} px. '
                  'All four bounded iterations and any rejection are retained.'
                  if samples else 'Minimum left ordered lower-profile RMSE + 0.1 times right ordered RMSE across four bounded iterations; fixed original targets.'),
              'preselected_iteration': args.selected_iteration,
              'solver_level': 1, 'validation_levels': [1, 2], 'history': history,
              'guard': {'kind': 'single scalar applied to the entire field', 'scale': guard_scale,
                        'normal_turn_limit_deg': 60., 'area_ratio_range': [.5, 1.8]},
              'topology_involution_check': topology_check,
              'shared_increment_symmetry': {'intended_max_abs_mm': float(np.max(np.abs(exact_error)) * 1000),
                                             'float32_output_pair_error_mm': stats(np.linalg.norm(pair_error, axis=1) * 1000),
                                             'x_increment_max_mm': float(np.max(np.abs(actual[:, 0])) * 1000)},
              'actual_l2_frozen_surface_change_mm': protection_report,
              'non_skin_change_mm': stats(np.linalg.norm(actual[model['component_id'] != 0], axis=1) * 1000),
              'changed_native_controls': int((np.linalg.norm(actual, axis=1) > 1e-9).sum()),
              'increment_mm': stats(np.linalg.norm(actual, axis=1) * 1000),
              'geometry': geometry, 'levels': before_after,
              'fixed_source_nearest_curve': {'before': source_before, 'after': source_after,
                  'acceptance': source_acceptance(source_after, source_before,
                      args.right_regression_limit_px, args.right_maximum_regression_limit_px) if samples else None,
                  'sample_file_sha256': hashlib.sha256(Path(args.fixed_source_samples).read_bytes()).hexdigest() if samples else None,
                  'not_held_out': True},
              'limitations': 'Source image residuals are in-sample diagnostics. Symmetric increments preserve existing pair residuals; they do not claim an exactly symmetric whole face or pixel-identical multi-view reconstruction.',
              'source_sha256': {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                               for name, path in [('baseline_vertices', src / 'fitted-vertices.bin'),
                                                 ('baseline_fit', src / 'fitted.json'),
                                                 ('profile_targets', args.profiles),
                                                 ('reference_image', args.reference),
                                                 ('solver_source', __file__)]},
              'duration_seconds': time.time() - started}
    (out / 'profile-refinement-v9.json').write_text(json.dumps(report, indent=2) + '\n')
    fit['leftProfileRefinement'] = {'version': 'v9', 'report': 'profile-refinement-v9.json',
                                  'sourceView': 2, 'symmetricIncrement': True,
                                  'cameraRefit': False, 'nativeCoefficientRefit': False}
    (out / 'fitted.json').write_text(json.dumps(fit, indent=2) + '\n')
    print(json.dumps({'selected_iteration': best[1], 'guard_scale': guard_scale,
                      'combined_l2': before_after['2']['combined_lower_profile'],
                      'protected': protection_report, 'geometry': geometry}), flush=True)


if __name__ == '__main__':
    main()
