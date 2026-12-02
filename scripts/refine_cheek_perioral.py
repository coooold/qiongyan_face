"""Fair the exterior cheek and perioral skin in a frozen fitted head (metres)."""
import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, diags, load_npz, vstack
from scipy.spatial import cKDTree

from audit_face_details_v18 import focused_contacts
from audit_face_surface_v13 import continuous_triangle_area
from raster_backend import RasterBackend
from refine_neck_chest import ASSETS, ROOT, SUB, project, ramp, read, sha, write

DATA = ROOT/'scripts/data/cheek-perioral'
FIXED = ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz'
PAIR = ROOT/'scripts/data/v10/ears/final/subdivision-mirror-l2.npz'
RINGS = ROOT/'scripts/data/v13/fairing/lip-rings-final/mouth-ring-grid-v13.npz'


def ellipse(x, y, cx, cy, rx, ry):
    return ramp((1-np.hypot((x-cx)/rx, (y-cy)/ry))/.48)


def contour_vertices(v, faces, cams, renderer):
    boundary = []
    for cam in cams:
        q = project(v, cam)
        q[:, :2] = 2*(q[:, :2]+.5)
        _, hit, _ = renderer.hits(q, faces, 1024)
        foreground = hit >= 0
        rim = foreground & ~binary_erosion(foreground, iterations=2)
        boundary.append(np.unique(faces[hit[rim]]))
    return np.unique(np.concatenate(boundary))


def fair(base, plane, cams, renderer):
    tri = np.load(SUB/'topology_l0.npz')['triangles']
    s2 = load_npz(SUB/'stencil_l2.npz')
    v2 = s2@base
    t2 = np.load(SUB/'topology_l2.npz')['triangles']
    fixed = np.load(FIXED)
    rings = np.load(RINGS)['ring_grid'].ravel()
    lips = fixed['lip_surface_l2']
    # Lock the closed seam and both corners through their S2 stencils. Let
    # the outer roll meet the surrounding skin smoothly above and below them.
    x2 = abs(v2[lips, 0]-plane)*1000
    half_height = np.interp(x2, [0, 6, 13, 20, 22], [4.8, 4.8, 4, 2.5, 2])
    lip_band = lips[(x2 < 22) & (abs(v2[lips, 1]*1000-232.5) < half_height)]
    # The historical nose rectangle includes the same infraorbital cheek we
    # are fairing. Use the nasal bridge, alae and archived aperture instead.
    nasal = fixed['nose_surface_l2']
    side = abs(v2[nasal, 0]-plane)
    nasal = nasal[(side < .0095) | ((side < .019) & (v2[nasal, 2] > .1225))]
    nose_controls = np.load(ROOT/'scripts/data/v15/nostril/final/nostril-support-v15.npz')
    nasal = np.union1d(nasal, np.flatnonzero(np.asarray(
        s2[:, np.unique(np.r_[nose_controls['rim_native'], nose_controls['inside_native'],
                              nose_controls['tip_dorsum_native']])].getnnz(axis=1)) > 0))
    protected = np.unique(np.r_[lip_band, nasal, *(fixed[k] for k in (
        'oral_surface_l2', 'ear_surface_l2', 'eyelid_surface_l2', 'non_skin_surface_l2'))])
    border = contour_vertices(v2, t2, cams, renderer)
    protected = np.union1d(protected, border)
    locked = np.unique(np.r_[s2[protected].indices, rings])
    pair = np.load(PAIR)['native_pair'].copy()
    pair[pair < 0] = np.flatnonzero(pair < 0)
    locked = np.union1d(locked, pair[locked])

    mm = base*1000
    x, y, z = abs(mm[:, 0]-1000*plane), mm[:, 1], mm[:, 2]
    cheek = ellipse(x, y, 24, 268, 26, 23)
    outer_mouth = ellipse(x, y, 21, 234, 16, 19)
    under_lip = ellipse(x, y, 5, 222, 18, 13)
    above_lip = ellipse(x, y, 7, 243, 16, 10)
    mouth = np.maximum.reduce([outer_mouth, under_lip, above_lip])
    # Select only the first visible skin sheet so hidden oral folds and
    # teeth cannot participate in the fairing solve.
    q = np.column_stack([512+(mm[:, 0]-plane*1000)*4, (410-y)*4, z])
    depth = renderer.depth(q, tri, 1024)
    col, row = np.floor(q[:, :2]).astype(int).clip(0, 1023).T
    visible = abs(z-depth[row, col]) < 1.3
    skin = np.load(SUB/'topology_l0.npz')['component_id'] == 0
    area = np.cross(mm[tri[:, 1]]-mm[tri[:, 0]], mm[tri[:, 2]]-mm[tri[:, 0]])[:, 2].clip(0)
    mass = np.bincount(tri.ravel(), weights=np.repeat(area, 3), minlength=len(base))
    chart = visible & skin & (mass > 0) & (y > 194) & (y < 305) & (z > 76)
    guard = ramp(cKDTree(mm[locked]).query(mm)[0]/3.5)
    weight = np.maximum(cheek, mouth)*guard*chart*ramp((z-80)/10)
    weight = np.minimum(weight, weight[pair])
    depth_delta = minimize_bending(mm, weight)
    # The short oblique ridge in front of the ear is seen edge-on from the
    # front. Fair its lateral depth in a YZ chart, using the outer skin only.
    lateral = ellipse(z, y-.28*(z-73), 73, 256, 30, 16)
    side_q = np.column_stack([(z+100)*4, (410-y)*4, x])
    side_depth = renderer.depth(side_q, tri, 1024)
    col, row = np.floor(side_q[:, :2]).astype(int).clip(0, 1023).T
    side_weight = lateral*guard*skin*(abs(x-side_depth[row, col]) < 1.5)*ramp((x-49)/3)
    side_weight = np.minimum(side_weight, side_weight[pair])
    assert not np.any((side_weight > .001) & (weight > .001))
    lateral_delta = minimize_bending(mm[:, [1, 2, 0]], side_weight)
    new = base.copy()
    new[:, 0] += (lateral_delta-lateral_delta[pair])/2000
    new[:, 2] += (depth_delta+depth_delta[pair])/2000
    return new.astype('<f4'), protected, rings, pair, dict(cheek=cheek, perioral=mouth, lateralCheek=lateral*skin*ramp((x-49)/3))


def minimize_bending(mm, weight):
    """Linearize S1 face normals, then minimize adjacent normal differences."""
    ids = np.flatnonzero(weight > .001)
    stencil = load_npz(SUB/'stencil_l1.npz')
    v = stencil@mm
    faces = np.load(SUB/'topology_l1.npz')['triangles']
    local = stencil[:, ids]
    faces = faces[np.any((local.getnnz(axis=1) > 0)[faces], axis=1)]
    local = local.tocsr()
    p = v[faces]
    cross = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    area = np.linalg.norm(cross, axis=1)
    n = cross/area[:, None]
    # Since only z moves, d(cross)/dz_i is the opposite edge rotated in XY.
    edge = np.roll(p, -1, axis=1)-np.roll(p, -2, axis=1)
    dx, dy = -edge[:, :, 1], edge[:, :, 0]
    parallel = dx*n[:, 0, None]+dy*n[:, 1, None]
    row = np.repeat(np.arange(len(faces)), 3)
    jac = []
    for axis in range(3):
        raw = dx if axis == 0 else dy if axis == 1 else 0
        deriv = (raw-parallel*n[:, axis, None])/area[:, None]
        mat = coo_matrix((deriv.ravel(), (row, faces.ravel())), shape=(len(faces), len(v)))
        jac.append(mat.tocsr()@local)
    e = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    key = e[:, 0]*np.int64(len(v))+e[:, 1]
    order = np.argsort(key)
    k = np.flatnonzero(np.diff(key[order]) == 0)
    i, j = order[k]//3, order[k+1]//3
    centers = p.mean(1)
    w = np.sqrt((area[i]+area[j])/2)/np.linalg.norm(centers[i]-centers[j], axis=1)
    mat = vstack([diags(w)@(g[i]-g[j]) for g in jac]).tocsr()
    target = ((n[j]-n[i])*w[:, None]).T.ravel()
    stiffness = (.048/np.maximum(weight[ids], .01))**2
    normal_eq = mat.T@mat+diags(stiffness)
    rhs = mat.T@target
    def objective(d):
        hd = normal_eq@d
        return .5*d@hd-d@rhs, hd-rhs
    limit = .90*weight[ids]
    sol = minimize(objective, np.zeros(len(ids)), jac=True, method='L-BFGS-B',
                   bounds=list(zip(-limit, limit)), options={'ftol': 1e-12, 'maxiter': 1500})
    if not sol.success:
        raise RuntimeError(sol.message)
    result = np.zeros(len(mm))
    result[ids] = sol.x
    return result


def turn_rms(v, tri, selected):
    """Area-weighted RMS change of surface normal per metre across triangle edges."""
    a, b, c = v[tri].transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    area = np.linalg.norm(n, axis=1)
    n /= np.maximum(area[:, None], 1e-18)
    ids = np.where(selected)[0]
    sides = np.sort(tri[ids][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    key = sides[:, 0]*np.int64(len(v))+sides[:, 1]
    order = np.argsort(key)
    k = np.where(np.diff(key[order]) == 0)[0]
    i, j = ids[order[k]//3], ids[order[k+1]//3]
    centers = (a+b+c)/3
    change = np.linalg.norm(n[i]-n[j], axis=1)/np.linalg.norm(centers[i]-centers[j], axis=1)
    return float(np.sqrt(np.average(change**2, weights=area[i]+area[j])))


def main(baseline, out):
    out.mkdir(parents=True, exist_ok=True)
    fit = read(baseline/'fitted.json')
    names = [fit['verticesFile'], fit['displacementFile']]
    base, bind = [np.fromfile(baseline/name, '<f4').reshape(-1, 3).astype(float) for name in names]
    hashes = [sha(baseline/name) for name in names]
    release = read(ROOT/'scripts/data/front-neck/release-v29.json')
    assert fit['modelRevision'] == release['revision']
    assert hashes == [release['sha256']['dist/assets/'+name] for name in names]
    assert hashes == [fit['headRefinement'][key] for key in ['geometrySha256', 'bindSha256']]
    plane = read(ASSETS/fit['faceSymmetryFile'])['planeXMetres']
    renderer = RasterBackend()
    new, protected, rings, pair, regions = fair(base, plane, fit['cameras'], renderer)
    delta = new.astype(float)-base
    updated = (bind+delta).astype('<f4')
    assert np.isfinite(new).all() and np.isfinite(updated).all()
    assert abs(updated.astype(float)-bind-delta).max() < 1e-8
    assert np.max(abs(delta-delta[pair]*[-1, 1, 1])) < 2e-8 and not delta[rings].any()
    moved = np.any(delta != 0, axis=1)
    report = dict(baseline=fit['modelRevision'], baselineNativeSha256=hashes[0], baselineBindSha256=hashes[1],
                  changedControls=int(moved.sum()), maxMotionMm=float(abs(delta).max()*1000), regions={}, levels={})
    for k, w in regions.items():
        mask = moved & (w > 0)
        report['regions'][k] = dict(changedControls=int(mask.sum()), maxMotionMm=float(abs(delta[mask]).max()*1000))
    for level in range(3):
        s = load_npz(SUB/f'stencil_l{level}.npz')
        tri = np.load(SUB/f'topology_l{level}.npz')['triangles']
        a, b = s@base, s@new
        affected = np.any((a != b)[tri], axis=(1, 2))
        contacts = [focused_contacts(v, tri, affected, out/f'{tag}-L{level}.json') for tag, v in [('before', a), ('after', b)]]
        assert contacts[0] == contacts[1]
        t = tri[affected]
        continuous = continuous_triangle_area(a, b, t)
        normals = [np.cross(v[t[:,1]]-v[t[:,0]], v[t[:,2]]-v[t[:,0]]) for v in (a, b)]
        assert ((normals[0]*normals[1]).sum(1)>0).all() and continuous['minimum_area_m2'].min()>5e-13
        report['levels'][level] = dict(affectedFaces=int(affected.sum()), existingContacts=len(contacts[0]), addedContacts=0,
                                      minPathAreaRatio=float(continuous['minimum_area_ratio'].min()))
    assert np.array_equal(a[protected], b[protected])
    report['silhouetteChangedPixels1024'] = {}
    for cam in fit['cameras']:
        masks = []
        for v in (a, b):
            q = project(v, cam)
            q[:, :2] = 2*(q[:, :2]+.5)
            masks.append(renderer.depth(q, tri, 1024) > -1e7)
        count = int(np.count_nonzero(masks[0] != masks[1]))
        report['silhouetteChangedPixels1024'][cam['name']] = count
        assert count == 0
    for k, w in regions.items():
        core = (s@(w*moved))[tri].mean(1) > .45
        turns = [turn_rms(v, tri, core) for v in (a, b)]
        report['regions'][k]['s2NormalTurnRmsPerMetreBeforeAfter'] = turns
        assert turns[1] < turns[0]
        for name, sign in [('negativeX', -1), ('positiveX', 1)]:
            half = core & (sign*(a[tri, 0].mean(1)-plane) > 0)
            values = [turn_rms(v, tri, half) for v in (a, b)]
            report['regions'][k][name] = values
            assert values[1] < values[0]
    new.tofile(out/names[0])
    updated.tofile(out/names[1])
    report.update(nativeSha256=sha(out/names[0]), bindSha256=sha(out/names[1]))
    write(out/'cheek-perioral.json', report)
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=DATA/'baseline-v29')
    parser.add_argument('--out', type=Path, default=ROOT/'.work/face-curves/candidate')
    args = parser.parse_args()
    main(args.baseline, args.out)
