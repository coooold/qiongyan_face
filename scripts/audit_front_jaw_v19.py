"""Audit the v19 lower-face change on native and subdivided surfaces."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from audit_face_details_v18 import focused_contacts
from audit_face_surface_v13 import continuous_triangle_area
from refine_front_jaw_v19 import BASE, ROOT, SUB, read, sha


def audit(folder, out):
    measurement = read(folder/'front-jaw-v19.json')
    def vertices(path):
        return np.fromfile(path,'<f4').reshape(-1,3).astype(float)
    base = vertices(BASE/'fitted-vertices.bin')
    candidate = vertices(folder/'fitted-vertices.bin')
    old_bind = vertices(BASE/'fitted-displacement.bin')
    bind = vertices(folder/'fitted-displacement.bin')
    delta = candidate-base
    out.mkdir(parents=True,exist_ok=True)
    assert sha(folder/'fitted-vertices.bin') == measurement['native_sha256']
    assert sha(folder/'fitted-displacement.bin') == measurement['bind_sha256']
    assert np.isfinite(candidate).all() and np.isfinite(bind).all()
    assert np.abs((bind-old_bind)-delta).max()<1e-8
    assert np.array_equal(candidate[:,2],base[:,2])
    levels = {}
    for level in range(3):
        stencil = load_npz(SUB/f'stencil_l{level}.npz')
        top = np.load(SUB/f'topology_l{level}.npz')
        tri = top['triangles']
        old,new = stencil@base,stencil@candidate
        affected = np.any(np.any(old!=new,axis=1)[tri],axis=1)
        contacts = [focused_contacts(v,tri,affected,out/f'{name}-contacts-l{level}.json')
                    for v,name in [(old,'baseline'),(new,'candidate')]]
        assert contacts[0]==contacts[1]
        affected_tri = tri[affected]
        path = continuous_triangle_area(old,new,affected_tri)
        normals = [np.cross(v[affected_tri[:,1]]-v[affected_tri[:,0]],v[affected_tri[:,2]]-v[affected_tri[:,0]]) for v in (old,new)]
        assert np.all(np.sum(normals[0]*normals[1],axis=1)>0)
        assert path['minimum_area_m2'].min()>5e-13
        levels[str(level)] = {'affected_triangles':int(affected.sum()),'new_contact_pairs':0,
                              'existing_contacts_on_affected_faces':len(contacts[0]),
                              'minimum_continuous_area_ratio':float(path['minimum_area_ratio'].min()),
                              'minimum_continuous_area_m2':float(path['minimum_area_m2'].min())}
    fixed = np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    for key in ('lip_surface_l2','oral_surface_l2','nose_surface_l2','eyelid_surface_l2','ear_surface_l2','non_skin_surface_l2'):
        assert np.array_equal(old[fixed[key]],new[fixed[key]]),key
    ears = np.load(ROOT/'scripts/data/v13/fairing/ear-scope/ear-scope-v13.npz')['l2']
    assert np.array_equal(old[ears],new[ears])
    symmetry = read(BASE/'face-animation-symmetry-v18.json')
    mapping = np.load(ROOT/'scripts/data/v10/ears/final/subdivision-mirror-l2.npz')
    changed = np.any(old!=new,axis=1)
    pair = mapping['vertex_pair'][changed]
    assert (pair>=0).all()
    reflected = new[pair].copy()
    reflected[:,0] = 2*symmetry['planeXMetres']-reflected[:,0]
    mirror_mm = float(np.linalg.norm(new[changed]-reflected,axis=1).max()*1000)
    assert mirror_mm < .0002
    report = dict(measurement,version=19,status='pass',levels=levels,s2_changed_surface_mirror_max_mm=mirror_mm)
    (out/'front-jaw-v19.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=ROOT/'.work/jaw-v19/candidate')
    parser.add_argument('--out',type=Path,default=ROOT/'.work/jaw-v19/audit')
    args = parser.parse_args()
    audit(args.candidate,args.out)
