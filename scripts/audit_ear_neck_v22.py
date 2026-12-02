"""Audit the two marked exterior curves and the repaired lateral neck at release."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from audit_face_details_v18 import focused_contacts
from audit_face_surface_v13 import continuous_triangle_area
from raster_backend import RasterBackend
from refine_ear_neck_v22 import BASE, ROOT, SUB, WORK, OuterArc, neck_metrics, read, rms, sha
from refine_front_jaw_v19 import VisibleJaw, photo_samples


def vertices(path):
    return np.fromfile(path,'<f4').reshape(-1,3).astype(float)


def coverage_curve(surface,tri,camera,arc):
    """Independent full-mesh occupancy at eight samples per reference pixel."""
    q = surface@np.array(camera['R']).T
    q[:,:2] = (q[:,:2]*[camera['scale'],-camera['scale']]+[camera['tx'],camera['ty']]-arc.origin)@arc.axes.T
    q[:,:2] = (q[:,:2]+[22,18])*8
    depth = RasterBackend().depth(q,tri,512)
    positions = []
    for s,target in zip(arc.stations,arc.target):
        row = depth[round((s+18)*8)]
        pixels = np.flatnonzero(row[:int((target+15+22)*8)]>-1e7)
        positions.append((pixels[-1]+.5)/8-22)
    return np.asarray(positions)


def audit(folder,out,base=BASE,version=22):
    report = read(folder/f'sublobular-neck-v{version}.json')
    for name,key in [('fitted-vertices.bin','native_sha256'),('fitted-displacement.bin','bind_sha256')]:
        assert sha(folder/name)==report[key]
    old,new = [vertices(p/'fitted-vertices.bin') for p in (base,folder)]
    bind0,bind1 = [vertices(p/'fitted-displacement.bin') for p in (base,folder)]
    assert np.isfinite(new).all() and np.isfinite(bind1).all()
    assert abs((new-old)-(bind1-bind0)).max()<1e-8
    assert np.array_equal(old[:,2],new[:,2])
    levels = {}
    out.mkdir(parents=True,exist_ok=True)
    for level in range(3):
        top = np.load(SUB/f'topology_l{level}.npz')
        S = load_npz(SUB/f'stencil_l{level}.npz')
        a,b = S@old,S@new
        tri = top['triangles']
        moved = np.any(a!=b,axis=1)
        affected = np.any(moved[tri],axis=1)
        hits = [focused_contacts(v,tri,affected,out/f'{name}-L{level}.json') for v,name in ((a,'old'),(b,'new'))]
        assert hits[0]==hits[1],(level,len(hits[0]),len(hits[1]))
        t = tri[affected]
        area = continuous_triangle_area(a,b,t)
        normals = [np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]) for v in (a,b)]
        assert ((normals[0]*normals[1]).sum(axis=1)>0).all()
        assert area['minimum_area_m2'].min()>5e-13
        levels[str(level)] = {'affected_faces':len(t),'baseline_contacts':len(hits[0]),'new_contacts':0,
                              'minimum_path_area_ratio':float(area['minimum_area_ratio'].min())}
    fixed = np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    for key in ('nose_surface_l2','eyelid_surface_l2','lip_surface_l2','oral_surface_l2','non_skin_surface_l2'):
        assert not moved[fixed[key]].any(),key
    ears = np.load(ROOT/'scripts/data/v13/fairing/ear-scope/ear-scope-v13.npz')
    plane = ears['plane'].item()
    pin = (a[:,1]>.276)|(abs(a[:,0]-plane)<.022)|(a[:,1]<.164)
    assert not moved[pin].any()
    pair = np.load(ROOT/'scripts/data/v10/ears/final/subdivision-mirror-l2.npz')['vertex_pair'][moved]
    assert (pair>=0).all()
    reflected = b[pair]*[-1,1,1]+[2*plane,0,0]
    symmetry_mm = float(np.linalg.norm(b[moved]-reflected,axis=1).max()*1000)
    assert symmetry_mm<.0002,symmetry_mm
    if version!=22:
        a = S@vertices(BASE/'fitted-vertices.bin')
    camera = read(BASE/'fitted.json')['cameras'][0]
    raster = {}
    for side,label in [(-1,'image_left'),(1,'image_right')]:
        arc = OuterArc(top,camera,side)
        x0,x1 = [coverage_curve(v,tri,camera,arc) for v in (a,b)]
        exact = arc.measure(b)[0]
        agreement = float(np.max(abs(x1-exact)))
        assert agreement<.07,agreement
        raster[label] = {'before_px':rms(x0-arc.target),'after_px':rms(x1-arc.target),
                         'maximum_difference_from_exact_mesh_px':agreement}
        assert raster[label]['after_px']<raster[label]['before_px']
    neck_before,neck_after = (neck_metrics(v,tri) for v in (a,b))
    assert all(neck_after[k]<neck_before[k] for k in neck_before)
    angle,rays,target = photo_samples()
    jaw = VisibleJaw(top,camera)
    central = abs(angle)<=40
    central_motion = float(np.max(abs(jaw.measure(b,rays[central],target[central])[0]-
                                      jaw.measure(a,rays[central],target[central])[0])))
    assert central_motion<.1,central_motion
    report.update(status='pass',levels=levels,maximum_mirror_error_mm=symmetry_mm,
                  independent_8x_mesh_coverage=raster,central_jaw_maximum_change_px=central_motion)
    (out/f'sublobular-neck-v{version}.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
    print(json.dumps({'coverage':raster,'levels':levels,'central':central_motion,'symmetry':symmetry_mm},indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=WORK/'candidate')
    parser.add_argument('--out',type=Path,default=WORK/'audit')
    parser.add_argument('--v24',action='store_true',help='Check the v23-to-v24 geometry and the original v21 silhouette.')
    args = parser.parse_args()
    if args.v24:
        from refine_ear_neck_v24 import BASE as prior
        audit(args.candidate,args.out,prior,24)
    else:
        audit(args.candidate,args.out)

