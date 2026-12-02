"""Check the left-profile candidate against the frozen v26 neutral model."""
import argparse

import numpy as np
from scipy.sparse import load_npz

from audit_face_details_v18 import focused_contacts
from audit_face_surface_v13 import continuous_triangle_area
from pathlib import Path
from refine_neck_profile import BASE, ROOT, SUB, WORK, read, write, ASSETS, sha


def audit(out):
    report = read(out/'neck-profile.json')
    old, new = [np.fromfile(p/'fitted-vertices.bin','<f4').reshape(-1,3).astype(float) for p in [BASE,out]]
    assert sha(out/'fitted-vertices.bin')==report['native_sha256']
    assert sha(out/'fitted-displacement.bin')==report['bind_sha256']
    fixed = np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    mirror = np.load(ROOT/'scripts/data/v10/ears/final/subdivision-mirror-l2.npz')
    plane = read(ASSETS/read(BASE/'fitted.json')['faceSymmetryFile'])['planeXMetres']
    levels = {}
    for level in range(3):
        stencil = load_npz(SUB/f'stencil_l{level}.npz')
        faces = np.load(SUB/f'topology_l{level}.npz')['triangles']
        a,b = stencil@old,stencil@new
        moved = np.any(b!=a,axis=1)
        affected = moved[faces].any(1)
        contacts = [focused_contacts(v,faces,affected,out/f'{name}-L{level}.json') for v,name in [(a,'old'),(b,'new')]]
        assert contacts[0]==contacts[1]
        t = faces[affected]
        area = continuous_triangle_area(a,b,t)
        normals = [np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]) for v in [a,b]]
        assert ((normals[0]*normals[1]).sum(1)>0).all() and area['minimum_area_m2'].min()>5e-13
        levels[str(level)] = dict(affected_faces=int(affected.sum()),existing_contacts=len(contacts[0]),
                                  added_contacts=0,min_path_area_ratio=float(area['minimum_area_ratio'].min()))
    for key in ['lip_surface_l2','oral_surface_l2','non_skin_surface_l2','nose_surface_l2','ear_surface_l2','eyelid_surface_l2']:
        assert not moved[fixed[key]].any()
    pair = mirror['vertex_pair'][moved]
    assert (pair>=0).all()
    err = float(np.linalg.norm(b[pair]*[-1,1,1]+[2*plane,0,0]-b[moved],axis=1).max()*1000)
    assert err<.0002
    report.update(levels=levels,max_mirror_error_mm=err)
    write(out/'neck-profile.json',report)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=WORK)
    audit(parser.parse_args().out)
