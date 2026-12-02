"""Verify the v20 change relative to the frozen v19 native and bind geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from audit_face_details_v18 import focused_contacts
from audit_face_surface_v13 import continuous_triangle_area
from bake_reference_texture import vertex_normals
from refine_ear_jaw_v20 import BASE, ROOT, SUB, WORK, read, sha


def vertices(path):
    return np.fromfile(path,'<f4').reshape(-1,3).astype(float)


def audit(candidate, out):
    report = read(candidate/'lateral-jaw-v20.json')
    before,after = [vertices(d/'fitted-vertices.bin') for d in (BASE,candidate)]
    bind0,bind1 = [vertices(d/'fitted-displacement.bin') for d in (BASE,candidate)]
    assert np.isfinite(after).all() and np.isfinite(bind1).all()
    assert sha(candidate/'fitted-vertices.bin') == report['native_sha256']
    assert sha(candidate/'fitted-displacement.bin') == report['bind_sha256']
    assert sha(BASE/'fitted-vertices.bin') == report['baseline_native_sha256']
    delta = after-before
    assert np.abs(delta-(bind1-bind0)).max()<1e-8
    assert np.array_equal(before[:,2],after[:,2])
    fixed = np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    mirror = np.load(ROOT/'scripts/data/v10/ears/final/subdivision-mirror-l2.npz')
    ears = np.load(ROOT/'scripts/data/v13/fairing/ear-scope/ear-scope-v13.npz')
    plane = float(ears['plane'].item())
    assert not np.any(delta[np.abs(before[:,0]-plane)<.013])
    levels = {}
    out.mkdir(exist_ok=True,parents=True)
    for i in range(3):
        tri = np.load(SUB/f'topology_l{i}.npz')['triangles']
        S = load_npz(SUB/f'stencil_l{i}.npz')
        old,new = S@before,S@after
        moved = np.any(new!=old,axis=1)
        selected = np.any(moved[tri],axis=1)
        faces = tri[selected]
        contacts = [focused_contacts(surface,tri,selected,out/f'{name}-L{i}.json')
                    for name,surface in [('before',old),('after',new)]]
        assert contacts[0] == contacts[1]
        areas = continuous_triangle_area(old,new,faces)
        assert areas['minimum_area_m2'].min()>5e-13
        normals = [np.cross(v[faces[:,1]]-v[faces[:,0]],v[faces[:,2]]-v[faces[:,0]]) for v in (old,new)]
        assert np.all((normals[0]*normals[1]).sum(axis=1)>0)
        edges = np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
        bends = []
        for v in (old,new):
            n = vertex_normals(v,tri)
            n0,n1 = n[edges[:,0]],n[edges[:,1]]
            angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(n0,n1),axis=1),(n0*n1).sum(axis=1)))
            bends.append(np.percentile(angle,[50,95,99,100]).tolist())
        levels[str(i)] = {'affected_faces':len(faces),'affected_contacts_before_after':[len(c) for c in contacts],
                          'minimum_area_ratio_along_path':float(areas['minimum_area_ratio'].min()),
                          'edge_normal_angle_degrees_median_p95_p99_max_before_after':bends}
    guard = np.concatenate([fixed[k] for k in ('lip_surface_l2','oral_surface_l2','ear_surface_l2','eyelid_surface_l2','nose_surface_l2','non_skin_surface_l2')]+[ears['l2']])
    assert not moved[guard].any()
    pair = mirror['vertex_pair'][moved]
    assert (pair>=0).all()
    reflected = new[pair].copy()
    reflected[:,0] = 2*plane-reflected[:,0]
    error = float(np.linalg.norm(new[moved]-reflected,axis=1).max()*1000)
    assert error<.0002
    assert all(m['v20_px']<m['v19_px'] for m in report['metrics'].values())
    report.update(status='pass',s2_changed_surface_mirror_max_mm=error,levels=levels)
    (out/'lateral-jaw-v20.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
    print(json.dumps({'metrics':report['metrics'],'geometry':levels,'symmetry_mm':error},indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=WORK/'reproduced')
    parser.add_argument('--out',type=Path,default=WORK/'audit')
    args = parser.parse_args()
    audit(args.candidate,args.out)

