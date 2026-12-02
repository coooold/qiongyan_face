#!/usr/bin/env python3
"""Fit a closed-mouth cavity behind the exterior lip without moving lip landmarks.

The shared native lip rim is fixed. Only the 406 interior controls of the
separate oral UV island are free. The same controls serve every camera. Sparse
linearized depth and face-orientation constraints retain the original GNM
components and animation; the upper dental component receives a rigid 1 mm
posterior offset in bind space. This is not a texture/material concealment.
"""
from pathlib import Path
import argparse, json, shutil, hashlib
import numpy as np
from scipy.sparse import coo_matrix, load_npz, eye, diags, vstack, hstack, block_diag
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr
from scipy.ndimage import map_coordinates
from raster_backend import RasterBackend


def oral_faces(uv, uvtri, material):
    skin = material == 0
    t = uvtri[skin]
    a = np.r_[t[:, 0], t[:, 1], t[:, 2]]
    b = np.r_[t[:, 1], t[:, 2], t[:, 0]]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(uv), len(uv))).tocsr()
    _, labels = connected_components(graph, directed=False)
    oral_label = labels[np.argmin(np.linalg.norm(uv - [.93, .95], axis=1))]
    return skin & (labels[uvtri[:, 0]] == oral_label)


def projected(vertices, fit, index, units=1):
    q = vertices @ fit['cameras'][index].T
    s = fit['scales'][index] / units
    t = fit['translations'][index]
    return np.c_[q[:, 0] * s + t[0], -q[:, 1] * s + t[1], q[:, 2]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['fit', 'model', 'uv', 'subdivision', 'out']:
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--iterations-per-phase', type=int, default=24)
    parser.add_argument('--upper-dental-retreat-mm', type=float, default=1)
    args = parser.parse_args()
    source = Path(args.fit); dest = Path(args.out); sub = Path(args.subdivision)
    if source.resolve() == dest.resolve():
        raise ValueError('Use a separate output directory to preserve the pre-clearance fit.')
    dest.mkdir(parents=True, exist_ok=True)
    model = dict(np.load(args.model)); uv = dict(np.load(args.uv))
    fit = dict(np.load(source / 'texture_inputs.npz'))
    v = fit['vertices'].astype(float); v0 = v * 1000; nv = len(v)
    tri = model['triangles']; material = model['material_id'][tri[:, 0]]
    skin = material == 0
    oral = oral_faces(uv['vertex_uvs'], uv['uv_triangles'], material)
    oral_vertices = np.unique(tri[oral])
    boundary = np.intersect1d(oral_vertices, np.unique(tri[skin & ~oral]))
    interior = np.setdiff1d(oral_vertices, boundary); count = len(interior)
    t = tri[oral]
    edges = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)
    a = np.r_[edges[:, 0], edges[:, 1]]; b = np.r_[edges[:, 1], edges[:, 0]]
    adjacent = coo_matrix((np.ones(len(a)), (a, b)), shape=(nv, nv)).tocsr()
    degree = np.asarray(adjacent.sum(1)).ravel()
    laplace = (eye(nv) - diags(1 / np.maximum(degree, 1)) @ adjacent)[oral_vertices][:, interior].tocsr()
    laplace3 = block_diag([laplace, laplace, laplace], format='csr')
    identity = eye(count * 3, format='csr')
    stencil = load_npz(sub / 'stencil_l2.npz')
    topology = dict(np.load(sub / 'topology_l2.npz'))
    faces = topology['render_to_vertex'][topology['render_triangles']]
    face_material = topology['render_triangle_material']
    skin2 = face_material == 0
    oral2 = oral_faces(topology['render_uv'], topology['render_triangles'], face_material)
    variable_stencil = stencil[:, interior].tocsr()
    oral_ids = np.unique(faces[oral2])
    influence = np.asarray(variable_stencil.sum(1)).ravel()
    oral_ids = oral_ids[influence[oral_ids] > .20]
    sample_stencil = variable_stencil[oral_ids].tocsr()
    backend = RasterBackend(); views = [0, 1, 2, 4, 5]
    native = np.fromfile(source / 'native-vertices.bin', np.float32).reshape(-1, 3) * 1000
    start = stencil @ v0
    depths = []
    for index in views:
        depth = backend.depth(projected(start, fit, index, 1000), faces[skin2 & ~oral2])
        gy, gx = np.gradient(depth)
        depths.append((index, depth, gx, gy))

    # Two independent references prevent a correction from passing through an
    # already refined fold or turning against the solved native GNM surface.
    references = []
    for level in [0, 1, 2]:
        sl = eye(nv, format='csr') if level == 0 else load_npz(sub / f'stencil_l{level}.npz')
        top = None if level == 0 else dict(np.load(sub / f'topology_l{level}.npz'))
        tt = tri if level == 0 else top['triangles']
        component = model['component_id'] if level == 0 else top['component_id']
        sv = sl[:, interior]
        affected = np.asarray(sv.sum(1)).ravel() > 0
        tt = tt[np.all(component[tt] == 0, axis=1) & np.any(affected[tt], axis=1)]
        coords = sl @ v0
        for reference in [v0, native]:
            rr = sl @ reference
            normal = np.cross(rr[tt[:, 1]] - rr[tt[:, 0]], rr[tt[:, 2]] - rr[tt[:, 0]])
            area = np.linalg.norm(normal, axis=1); unit = normal / area[:, None]
            current = np.cross(coords[tt[:, 1]] - coords[tt[:, 0]], coords[tt[:, 2]] - coords[tt[:, 0]])
            signed = np.einsum('ij,ij->i', current, unit) / area
            floor = np.minimum(.10, signed * .5)
            references.append((sl, sv, tt, unit, area, floor))

    def check_orientation(delta):
        vertices = v0.copy(); vertices[interior] += delta
        bad = 0; minimum = 1.
        for sl, _, tt, normal, area, _ in references:
            x = sl @ vertices
            cross = np.cross(x[tt[:, 1]] - x[tt[:, 0]], x[tt[:, 2]] - x[tt[:, 0]])
            signed = np.einsum('ij,ij->i', cross, normal) / area
            bad += int((signed <= 0).sum()); minimum = min(minimum, float(signed.min()))
        return bad, minimum

    delta = np.zeros((count, 3)); history = []
    for phase in [0, 1]:
        if phase == 1:
            # A float32 checkpoint makes replay identical to the exported
            # browser controls, rather than relying on hidden float64 state.
            checkpoint = v0.copy(); checkpoint[interior] += delta
            checkpoint = np.asarray(checkpoint / 1000, dtype=np.float32)
            delta = (checkpoint * 1000 - v0)[interior]
        margin = .08 if phase == 0 else .25
        for iteration in range(args.iterations_per_phase):
            vertices = v0.copy(); vertices[interior] += delta
            surface = stencil @ vertices; blocks = []; targets = []; errors = []
            for index, depth, gx, gy in depths:
                if phase == 1:
                    depth = backend.depth(projected(surface, fit, index, 1000), faces[skin2 & ~oral2])
                    gy, gx = np.gradient(depth)
                rotation = fit['cameras'][index]; scale = fit['scales'][index] / 1000; tr = fit['translations'][index]
                q = surface[oral_ids] @ rotation.T
                x = q[:, 0] * scale + tr[0]; y = -q[:, 1] * scale + tr[1]
                exterior = map_coordinates(depth, [y, x], order=1, mode='constant', cval=-1e8)
                gap = q[:, 2] - exterior + margin
                active = (gap > 0) & (exterior > -1e7); ids = np.where(active)[0]
                errors.extend(gap[active].tolist())
                if len(ids):
                    dx = np.clip(map_coordinates(gx, [y[active], x[active]], order=1), -10, 10)
                    dy = np.clip(map_coordinates(gy, [y[active], x[active]], order=1), -10, 10)
                    gradient = rotation[2] - dx[:, None] * scale * rotation[0] + dy[:, None] * scale * rotation[1]
                    mat = sample_stencil[ids]
                    blocks.append(hstack([mat.multiply(gradient[:, c, None]) for c in range(3)], format='csr'))
                    targets.append(-gap[active])
            for sl, sv, tt, normal, area, floor in references:
                x = sl @ vertices; e1 = x[tt[:, 1]] - x[tt[:, 0]]; e2 = x[tt[:, 2]] - x[tt[:, 0]]
                value = np.einsum('ij,ij->i', np.cross(e1, e2), normal) / area
                ids = np.where(value < .35)[0]
                if len(ids):
                    gb = np.cross(e2[ids], normal[ids]) / area[ids, None]
                    gc = np.cross(normal[ids], e1[ids]) / area[ids, None]; ga = -gb - gc
                    sa, sb, sc = (sv[tt[ids, c]] for c in range(3))
                    mat = hstack([sa.multiply(ga[:, c, None]) + sb.multiply(gb[:, c, None]) + sc.multiply(gc[:, c, None]) for c in range(3)], format='csr')
                    blocks.append(mat * 12)
                    targets.append(np.maximum(floor[ids] + .04 - value[ids], 0) * 12)
            flattened = delta.T.ravel()
            blocks.extend([laplace3 * .7, identity * .025])
            targets.extend([-(laplace3 @ flattened) * .7, -flattened * .025])
            matrix = vstack(blocks, format='csr'); rhs = np.concatenate(targets)
            solution = lsmr(matrix, rhs, atol=1e-6, btol=1e-6, maxiter=500)[0]
            step = solution.reshape(3, count).T
            step *= min(1, .45 / max(np.linalg.norm(step, axis=1).max(), 1e-20))
            alpha = 1.
            while alpha > .001 and check_orientation(delta + step * alpha)[0]:
                alpha *= .5
            delta += step * alpha
            bad, minimum = check_orientation(delta)
            if bad:
                raise RuntimeError('Cannot preserve oral surface orientation; inspect this fit manually.')
            record = {'phase': phase, 'iteration': iteration, 'active_depth_samples': len(errors),
                      'mean_clearance_violation_mm': float(np.mean(errors)) if errors else 0,
                      'max_cavity_correction_mm': float(np.linalg.norm(delta, axis=1).max()),
                      'min_signed_orientation_ratio': minimum}
            history.append(record)
            if iteration % 6 == 5:
                print(json.dumps(record), flush=True)

    corrected = v0.copy(); corrected[interior] += delta; corrected /= 1000
    corrected[model['component_id'] == 3, 2] -= args.upper_dental_retreat_mm / 1000
    corrected = corrected.astype(np.float32)
    old_displacement = np.fromfile(source / 'fitted-displacement.bin', np.float32).reshape(-1, 3).astype(float)
    correction = corrected.astype(float) - v
    displacement = (old_displacement + correction).astype(np.float32)
    for filename in ['fitted.json', 'comparison.json', 'observations.json', 'excluded-correspondences.json', 'native-vertices.bin']:
        shutil.copy2(source / filename, dest / filename)
    corrected.tofile(dest / 'fitted-vertices.bin'); displacement.tofile(dest / 'fitted-displacement.bin')
    fit['vertices'] = corrected; np.savez_compressed(dest / 'texture_inputs.npz', **fit)
    observations = json.loads((source / 'observations.json').read_text())
    max_landmark_delta = 0.
    for observation in observations:
        point_delta = np.array(observation['weights']) @ correction[observation['ids']]
        q = point_delta @ fit['cameras'][observation['view']].T
        max_landmark_delta = max(max_landmark_delta, float(np.linalg.norm(q[:2] * fit['scales'][observation['view']])))
    visibility = []
    for index in views:
        record = {'view_index': index}
        for key, controls in [('before', v), ('after', corrected)]:
            pp = projected(stencil @ controls, fit, index)
            total = backend.depth(pp, faces)
            dental = backend.depth(pp, faces[face_material == 1])
            lining = backend.depth(pp, faces[oral2])
            exterior = backend.depth(pp, faces[skin2 & ~oral2])
            visible = (lining > -1e7) & (lining >= total - 1e-6)
            ys, xs = np.where(visible); depths_mm = (lining - exterior)[visible] * 1000
            record[key] = {'visible_tooth_pixels': int(((dental > -1e7) & (dental >= total - 1e-6)).sum()),
                           'visible_oral_pixels': int(visible.sum()),
                           'oral_bbox_xyxy': [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None,
                           'oral_depth_ahead_p50_p95_max_mm': np.percentile(depths_mm, [50, 95, 100]).tolist() if len(xs) else None}
        visibility.append(record)
    length = np.linalg.norm(displacement, axis=1) * 1000
    report = {'method': 'Shared native-cavity inverse solve against five exterior-skin depth maps; sparse Laplacian plus native/L1/L2 face-orientation barriers.',
              'fixed_native_lip_rim_count': len(boundary), 'optimized_native_cavity_count': len(interior),
              'fixed_native_lip_rim': boundary.tolist(), 'optimized_native_cavity_vertices': interior.tolist(),
              'upper_dental_retreat_mm': args.upper_dental_retreat_mm,
              'max_same_landmark_projection_change_px': max_landmark_delta,
              'displacement_mm': {'median': float(np.median(length)), 'p95': float(np.percentile(length, 95)), 'max': float(length.max())},
              'visibility': visibility, 'history': history,
              'input_vertices_sha256': hashlib.sha256((source / 'fitted-vertices.bin').read_bytes()).hexdigest(),
              'output_vertices_sha256': hashlib.sha256((dest / 'fitted-vertices.bin').read_bytes()).hexdigest(),
              'scope': 'Neutral closed-mouth reference. Sparse remaining oral pixels are confined to the lip seam; this is not a proof against every possible self-intersection or expression.'}
    (dest / 'oral-clearance.json').write_text(json.dumps(report, indent=2))
    fitted = json.loads((dest / 'fitted.json').read_text())
    fitted['aggregateMetrics']['residual_max_mm'] = report['displacement_mm']['max']
    fitted['oralClearance'] = {'upperDentalRetreatMm': args.upper_dental_retreat_mm,
                              'oralNativeInteriorVertices': len(interior), 'fixedNativeLipBoundaryVertices': len(boundary),
                              'method': report['method'], 'viewIndices': views,
                              'visibleOralPixelsBefore': [x['before']['visible_oral_pixels'] for x in visibility],
                              'visibleOralPixelsAfter': [x['after']['visible_oral_pixels'] for x in visibility],
                              'visibleToothPixelsBefore': [x['before']['visible_tooth_pixels'] for x in visibility],
                              'visibleToothPixelsAfter': [x['after']['visible_tooth_pixels'] for x in visibility],
                              'report': 'oral-clearance.json'}
    (dest / 'fitted.json').write_text(json.dumps(fitted, indent=2))
    comparison = json.loads((dest / 'comparison.json').read_text())
    comparison['oral_clearance'] = {key: report[key] for key in ['method', 'fixed_native_lip_rim_count', 'optimized_native_cavity_count', 'upper_dental_retreat_mm', 'max_same_landmark_projection_change_px', 'displacement_mm', 'visibility']}
    (dest / 'comparison.json').write_text(json.dumps(comparison, indent=2))
    print(json.dumps({'displacement_mm': report['displacement_mm'], 'max_landmark_change_px': max_landmark_delta, 'visibility': visibility}), flush=True)


if __name__ == '__main__':
    main()
