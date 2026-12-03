"""Fair the two visible side-profile patches on the frozen v32 head, in millimetres."""
import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags, load_npz, vstack
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from audit_face_details_v18 import focused_contacts
from audit_face_surface_v13 import continuous_triangle_area
from refine_cheek_perioral import FIXED, PAIR, contour_vertices, turn_rms
from refine_neck_chest import ASSETS, ROOT, SUB, project, ramp, read, sha, write
from raster_backend import RasterBackend

DATA = ROOT/'scripts/data/profile-shading'
BASE = DATA/'baseline-v32'
WORK = ROOT/'.work/profile-shading'
REFLECT = np.array([-1, 1, 1])


def topology(level):
    return (load_npz(SUB/f'stencil_l{level}.npz'),
            np.load(SUB/f'topology_l{level}.npz')['triangles'])


def curvature_operator(vertices, faces):
    """Integrated squared mean curvature using cotangents and lumped vertex area."""
    points = vertices[faces]
    area2 = np.linalg.norm(np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0]), axis=1)
    mass = np.bincount(faces.ravel(), np.repeat(area2/6, 3), minlength=len(vertices))
    weights = []
    for corner in range(3):
        u = points[:, (corner+1)%3]-points[:, corner]
        v = points[:, (corner+2)%3]-points[:, corner]
        weights.append(.5*(u*v).sum(1)/np.maximum(area2, 1e-12))
    links = coo_matrix((np.concatenate(weights), (faces[:, [1, 2, 0]].T.ravel(),
                       faces[:, [2, 0, 1]].T.ravel())), shape=(len(vertices),)*2).tocsr()
    links = links+links.T
    return diags(1/np.sqrt(np.maximum(mass, 1e-8)))@(diags(np.asarray(links.sum(1)).ravel())-links)


def local_repair(base, fit, plane, mapping, renderer):
    s2, tri2 = topology(2)
    surface = s2@base
    native_top = np.load(SUB/'topology_l0.npz')
    faces = native_top['triangles']
    pair = mapping['native_pair']
    side = fit['cameras'][2]
    # Express both sides in the calibrated visible left-profile chart.
    folded = base.copy()
    folded[:, 0] = plane+abs(base[:, 0]-plane)
    q = project(folded, side)
    x, y = q[:, :2].T
    cheek = ramp((1-np.hypot((x-191)/72, (y-252)/76))/.40)
    cheek *= ramp((x-149)/15)
    neck = ramp((1-np.hypot((x-307+.34*(y-301))/55, (y-301)/62))/.42)
    # The depth test keeps the chart on the exposed skin sheet.
    depth = renderer.depth(project(base, side), faces, 512)
    col, row = np.floor(q[:, :2]).astype(int).clip(0, 511).T
    visible = ramp((.009-abs(q[:, 2]-depth[row, col]))/.006)
    fixed = np.load(FIXED)
    protected = [fixed[name] for name in ('lip_surface_l2', 'eyelid_surface_l2',
                 'non_skin_surface_l2', 'nose_surface_l2', 'oral_surface_l2')]
    # The archived ear region extends far onto the neck. Protect pinna and
    # attachment inside that region using their outline in the profile view.
    ear = fixed['ear_surface_l2']
    ear_xyz = surface[ear].copy()
    ear_xyz[:, 0] = plane+abs(ear_xyz[:, 0]-plane)
    ex, ey = project(ear_xyz, side)[:, :2].T
    ear_outline = np.hypot((ex-266-.15*(ey-249))/33, (ey-249)/46) < 1
    protected.append(ear[ear_outline])
    protected = np.unique(np.concatenate(protected))
    valid = mapping['vertex_pair'] >= 0
    ids = np.flatnonzero(valid)
    mirror = surface[mapping['vertex_pair'][ids]]*REFLECT+[2*plane, 0, 0]
    asymmetric = ids[np.linalg.norm(surface[ids]-mirror, axis=1) > 1e-7]
    locked = np.unique(s2[np.union1d(asymmetric, protected)].indices)
    locked = np.union1d(locked, pair[locked])
    locked = locked[locked >= 0]
    guard = ramp(cKDTree(base[locked]).query(base)[0]/.005)
    weight = np.maximum(cheek, neck)*visible*guard*(native_top['component_id']==0)
    weight[pair < 0] = 0
    weight = np.minimum(weight, weight[pair])
    donors = np.flatnonzero((weight>.002) & (base[:, 0]>plane) & (pair!=np.arange(len(base))))
    # Solve lateral depth only. The two controls share one scalar and receive
    # opposite X increments about the recorded plane, including at patch edges.
    rows = np.r_[donors, pair[donors]]
    columns = np.tile(np.arange(len(donors)), 2)
    signs = np.repeat([1., -1.], len(donors))
    field = coo_matrix((signs, (rows, columns)), shape=(len(base), len(donors))).tocsr()
    s1, tri1 = topology(1)
    mm = s1@(base*1000)
    curvature = curvature_operator(mm, tri1)
    matrices = [curvature@s1@field]
    target = [-curvature@mm[:, 0]]
    # Resist displacement of the *visible exterior* in each calibrated camera.
    # Let controls either side of an outline move while holding the S2 rim.
    for cam in fit['cameras']:
        rim = contour_vertices(surface, tri2, [cam], renderer)
        for axis in cam['R'][:2]:
            matrices.append(1.5*axis[0]*(s2[rim]@field))
            target.append(np.zeros(len(rim)))
    matrices.append(diags(.012/weight[donors]))
    target.append(np.zeros(len(donors)))
    design = vstack(matrices,format='csr')
    offsets = spsolve(design.T@design, design.T@np.concatenate(target))
    lateral = field@offsets/1000
    assert not lateral[locked].any()
    new = base.copy()
    new[:, 0] += lateral
    return new.astype('<f4'), protected, {'cheek':cheek,'neck':neck}, weight


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    fit = read(BASE/'fitted.json')
    release = read(ROOT/'scripts/data/oblique-neck/release-v32.json')
    files = [fit['verticesFile'], fit['displacementFile']]
    for name in ['fitted.json', *files]:
        assert sha(BASE/name) == release['sha256']['dist/assets/'+name]
    base, bind = [np.fromfile(BASE/name, '<f4').reshape(-1,3).astype(float) for name in files]
    plane = read(ASSETS/fit['faceSymmetryFile'])['planeXMetres']
    mapping = np.load(PAIR)
    renderer = RasterBackend()
    new, protected, regions, weight = local_repair(base, fit, plane, mapping, renderer)
    delta = new.astype(float)-base
    updated = (bind+delta).astype('<f4')
    assert np.isfinite(new).all() and np.isfinite(updated).all()
    moved = np.any(delta!=0,axis=1)
    partner = mapping['native_pair'][moved]
    assert np.all(partner>=0)
    pair_error = np.abs(delta[moved]-delta[partner]*REFLECT).max()
    bind_error = abs(updated-bind-delta).max()
    assert pair_error < 3e-8 and bind_error < 1e-8
    report = dict(baseline=fit['modelRevision'], changedControls=int(moved.sum()),
                  maximumMoveMm=float(np.linalg.norm(delta,axis=1).max()*1000),
                  maxMirrorDeltaMm=float(pair_error*1000), maxBindDeltaErrorMm=float(bind_error*1000),
                  levels={},regions={}, silhouetteChangedPixels1024={})
    for level in range(3):
        stencil, tri = topology(level)
        a,b = stencil@base,stencil@new
        changed = np.any(a!=b,axis=1)
        affected = changed[tri].any(1)
        contacts = [focused_contacts(v,tri,affected,out/f'{tag}-L{level}.json') for v,tag in ((a,'before'),(b,'after'))]
        path = continuous_triangle_area(a,b,tri[affected])
        t = tri[affected]
        normals = [np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]) for v in (a,b)]
        assert contacts[0]==contacts[1] and ((normals[0]*normals[1]).sum(1)>0).all()
        assert path['minimum_area_m2'].min()>5e-13
        report['levels'][level] = dict(affectedFaces=int(affected.sum()), addedContacts=0,
            existingContacts=len(contacts[0]), minPathAreaRatio=float(path['minimum_area_ratio'].min()))
    assert np.array_equal(a[protected],b[protected])
    partner = mapping['vertex_pair'][changed]
    assert np.all(partner>=0)
    error = np.linalg.norm(b[changed]-b[partner]*REFLECT-[2*plane,0,0],axis=1).max()
    assert error < 1.2e-7
    report['maximumAffectedS2MirrorErrorMm'] = float(error*1000)
    for name, region in regions.items():
        core = (stencil@(region*weight))[tri].mean(1)>.35
        values = [turn_rms(v,tri,core) for v in (a,b)]
        assert values[1]<values[0]
        report['regions'][name] = dict(s2NormalTurnRmsPerMetre=values)
    for cam in fit['cameras']:
        masks = []
        for v in (a,b):
            q = project(v, cam)
            q[:,:2] = 2*(q[:,:2]+.5)
            masks.append(renderer.depth(q,tri,1024)>-1e7)
        report['silhouetteChangedPixels1024'][cam['name']] = int(np.count_nonzero(masks[0]!=masks[1]))
    assert all(report['silhouetteChangedPixels1024'][cam['name']] == 0 for cam in (fit['cameras'][2], fit['cameras'][4]))
    new.tofile(out/files[0])
    updated.tofile(out/files[1])
    report.update(nativeSha256=sha(out/files[0]),bindSha256=sha(out/files[1]),
                  baselineNativeSha256=sha(BASE/files[0]),baselineBindSha256=sha(BASE/files[1]))
    write(out/'profile-shading.json',report)
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=WORK/'candidate')
    main(parser.parse_args().out)
