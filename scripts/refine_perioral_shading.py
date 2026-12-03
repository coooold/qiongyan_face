"""Rebuild the v34 symmetric perioral transition from the frozen v33 head."""
import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from audit_face_details_v18 import focused_contacts
from audit_face_surface_v13 import continuous_triangle_area
from refine_cheek_perioral import FIXED, PAIR, RINGS, turn_rms
from refine_neck_chest import ASSETS, ROOT, SUB, project, ramp, read, sha, write
from refine_profile_shading import REFLECT, curvature_operator, topology
from raster_backend import RasterBackend

DATA = ROOT/'scripts/data/perioral-shading'
BASE = DATA/'baseline-v33'
WORK = ROOT/'.work/perioral-shading'


def fair(base, plane, mapping, renderer):
    s2, _ = topology(2)
    surface = s2@base
    fixed = np.load(FIXED)
    pair = mapping['native_pair']
    mm = base*1000
    x = abs(mm[:, 0]-1000*plane)
    y, z = mm[:, 1:].T
    # Use the exterior skin sheet only. The mouth contains additional skin
    # surfaces at similar heights and must never enter the frontal depth fit.
    top = np.load(SUB/'topology_l0.npz')
    q = np.column_stack([512+(mm[:,0]-plane*1000)*8, (280-y)*8, z])
    depth = renderer.depth(q, top['triangles'], 1024)
    col,row = np.floor(q[:,:2]).astype(int).clip(0,1023).T
    exterior = (abs(z-depth[row,col]) < 1.05) & (top['component_id']==0)
    lips = fixed['lip_surface_l2']
    lx = abs(surface[lips,0]-plane)*1000
    ly = surface[lips,1]*1000
    core_half_height = np.interp(lx, [0,5,12,18,21], [4.3,4.7,3.6,2.0,1.2])
    seam = lips[(lx<22) & (abs(ly-232.6)<core_half_height)]
    # The archived nasal rectangle extends down over the upper lip. Preserve
    # the actual alae, columella and all S2 stencils above the subnasale.
    nose = fixed['nose_surface_l2']
    nose = nose[surface[nose,1]>.2505]
    protected = np.unique(np.r_[seam,nose,fixed['oral_surface_l2'],fixed['non_skin_surface_l2']])
    rings = np.load(RINGS)['ring_grid'].ravel()
    locked = np.unique(np.r_[s2[protected].indices,rings])
    locked = np.union1d(locked,pair[locked])
    locked = locked[locked>=0]
    guard = ramp(cKDTree(mm[locked]).query(mm)[0]/2.8)

    # The inner taper follows the vermilion narrowing into the commissures.
    # The outer taper dies away on the surrounding muzzle and upper chin.
    upper = np.interp(x,[0,5,12,19,23],[238.8,239.3,237.7,234.8,233.4])
    lower = np.interp(x,[0,5,12,19,23],[226.8,226.6,227.5,230.5,231.5])
    above = ramp((y-upper)/3.1)
    below = ramp((lower-y)/3.1)
    corners = ramp((x-18.5)/5)*ramp((10-abs(y-232.8))/6)
    shell = ramp((1-np.hypot(x/33,(y-231.7)/25))/.28)
    weight = shell*np.maximum.reduce([above,below,corners])*guard*exterior
    weight[pair<0] = 0
    weight = np.minimum(weight,weight[pair])
    ids = np.flatnonzero(weight>.001)
    # One scalar depth increment per mirror pair, including the midline.
    representatives, columns = np.unique(np.minimum(ids,pair[ids]),return_inverse=True)
    field = coo_matrix((np.ones(len(ids)),(ids,columns)),shape=(len(base),len(representatives))).tocsr()
    s1, tri = topology(1)
    vertices = s1@mm
    chart = vertices.copy()
    chart[:,2] *= .45
    operator = curvature_operator(chart,tri)
    transfer = operator@s1@field
    stiffness = diags(.15/weight[representatives])
    system = vstack([transfer,stiffness],format='csr')
    rhs = np.r_[-operator@vertices[:,2],np.zeros(len(representatives))]
    offset = field@spsolve(system.T@system,system.T@rhs)
    assert not np.any(offset[locked])
    new = base.copy()
    new[:,2] += offset/1000
    return new.astype('<f4'), protected, weight, {'upper':above,'lower':below,'corners':corners}


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    fit = read(BASE/'fitted.json')
    names = [fit['verticesFile'],fit['displacementFile']]
    previous = read(ROOT/'scripts/data/profile-shading/release-v33.json')
    for name in [*names,'fitted.json']:
        assert sha(BASE/name)==previous['sha256']['dist/assets/'+name]
    base,bind = [np.fromfile(BASE/name,'<f4').reshape(-1,3).astype(float) for name in names]
    plane = read(ASSETS/fit['faceSymmetryFile'])['planeXMetres']
    mapping = np.load(PAIR)
    renderer = RasterBackend()
    new,protected,weight,regions = fair(base,plane,mapping,renderer)
    delta = new.astype(float)-base
    updated = (bind+delta).astype('<f4')
    moved = np.any(delta!=0,axis=1)
    pair = mapping['native_pair'][moved]
    assert np.isfinite(new).all() and np.isfinite(updated).all() and (pair>=0).all()
    assert abs(delta[moved]-delta[pair]*REFLECT).max()<2e-8
    assert abs(updated-bind-delta).max()<1e-8
    report = dict(baseline=fit['modelRevision'],changedControls=int(moved.sum()),
                  maximumMoveMm=float(abs(delta).max()*1000),levels={},regions={},silhouette={})
    for level in range(3):
        s,tri = topology(level)
        a,b = s@base,s@new
        changed = np.any(a!=b,axis=1)
        affected = changed[tri].any(1)
        t = tri[affected]
        before,after = [focused_contacts(v,tri,affected,out/f'{tag}-L{level}.json')
                        for v,tag in ((a,'before'),(b,'after'))]
        path = continuous_triangle_area(a,b,t)
        normals = [np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]) for v in (a,b)]
        assert before==after and ((normals[0]*normals[1]).sum(1)>0).all()
        assert path['minimum_area_m2'].min()>5e-13
        report['levels'][level] = dict(affectedFaces=int(affected.sum()),existingContacts=len(before),
            newContacts=0,minPathAreaRatio=float(path['minimum_area_ratio'].min()))
    assert np.array_equal(a[protected],b[protected])
    partners = mapping['vertex_pair'][changed]
    assert (partners>=0).all()
    err = np.linalg.norm(b[changed]-b[partners]*REFLECT-[2*plane,0,0],axis=1)
    assert err.max()<1e-7
    report['maximumAffectedS2MirrorErrorMm'] = float(1000*err.max())
    for key,region in regions.items():
        core = (s@(weight*region))[tri].mean(1)>.35
        turns = [turn_rms(v,tri,core) for v in (a,b)]
        assert turns[1]<turns[0],(key,turns)
        report['regions'][key] = dict(s2NormalTurnRmsPerMetre=turns)
    for camera in fit['cameras']:
        masks = []
        for v in (a,b):
            q = project(v,camera)
            q[:,:2] = 2*(q[:,:2]+.5)
            masks.append(renderer.depth(q,tri,1024)>-1e7)
        report['silhouette'][camera['name']] = int(np.count_nonzero(masks[0]!=masks[1]))
    new.tofile(out/names[0])
    updated.tofile(out/names[1])
    report.update(nativeSha256=sha(out/names[0]),bindSha256=sha(out/names[1]),
        baselineNativeSha256=sha(BASE/names[0]),baselineBindSha256=sha(BASE/names[1]))
    write(out/'perioral-shading.json',report)
    print(report)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=WORK/'candidate')
    main(parser.parse_args().out)
