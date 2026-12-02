"""Fit only lateral neck width to the two exterior edges of the frontal photo."""
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.sparse import load_npz
from audit_face_details_v18 import focused_contacts
from audit_face_surface_v13 import continuous_triangle_area
from refine_neck_chest import ASSETS, ROOT, SUB, PHOTO, project, ramp, read, sha, write
from refine_neck_profile import curve

DATA = ROOT/'scripts/data/front-neck'
BASE = DATA/'baseline-v28'
WORK = ROOT/'.work/front-neck'
REV = '2026-12-03-frontal-neck-v29'


class Contour:
    def __init__(self, q, edges, rows):
        # For X-only moves below 6 mm the calibrated roll causes less than
        # 0.3 px of vertical travel. Include all edges within a full pixel.
        ys = q[edges,1]
        low, high = ys.min(1),ys.max(1)
        self.rows = [(row,edges[(low<=row+1)&(high>row-1)]) for row in rows]

    def measure(self,q):
        result = []
        for row,edges in self.rows:
            a,b = edges.T
            cross = (q[a,1]<=row)!=(q[b,1]<=row)
            a,b = a[cross],b[cross]
            x = q[a,0]+(row-q[a,1])*(q[b,0]-q[a,0])/(q[b,1]-q[a,1])
            result.append([x.min(),x.max()])
        return np.array(result)


def photo_edges(rows):
    im = np.asarray(Image.open(PHOTO).convert('RGB').crop((0,0,512,512))).min(2).astype(float)
    targets = []
    for y in rows:
        l,r = np.flatnonzero(im[y]<232)[[0,-1]]
        def edge(a,b):
            return a+(b-a)*(232-im[y,a])/(im[y,b]-im[y,a])
        targets.append([edge(l-1,l),edge(r+1,r)])
    return np.array(targets)


def build():
    WORK.mkdir(exist_ok=True)
    fit = read(BASE/'fitted.json')
    release = read(ROOT/'scripts/data/rounded-nostril/release-v28.json')['sha256']
    assert sha(PHOTO)==read(ROOT/'scripts/data/neck-profile/release-v27.json')['sha256']['dist/assets/reference.png']
    for p in [BASE/fit['verticesFile'],BASE/fit['displacementFile']]:
        assert sha(p)==release['dist/assets/'+p.name]
    v = np.fromfile(BASE/fit['verticesFile'],'<f4').reshape(-1,3).astype(float)
    bind = np.fromfile(BASE/fit['displacementFile'],'<f4').reshape(-1,3)
    mirror = np.load(ROOT/'scripts/data/v10/ears/final/subdivision-mirror-l2.npz')
    plane = read(ASSETS/fit['faceSymmetryFile'])['planeXMetres']
    x,y,z = v.T
    radius = abs(x-plane)
    support = (ramp((y-.149)/.009)*ramp((.223-y)/.012)*ramp((radius-.025)/.012)
               *ramp((.07-radius)/.012)*ramp((z+.021)/.018)*ramp((.061-z)/.019))
    s = load_npz(SUB/'stencil_l2.npz')
    fixed = np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    keys = ['ear_surface_l2','non_skin_surface_l2','lip_surface_l2','oral_surface_l2','nose_surface_l2','eyelid_surface_l2']
    pair = mirror['native_pair']
    surface = s@v
    boundary = (abs(surface[:,0]-plane)<.021)|(surface[:,1]<.143)|(surface[:,1]>.228)
    protected = np.unique(np.concatenate([s[boundary].indices]+[s[fixed[key]].indices for key in keys]))
    support[protected] = 0
    support[pair[protected][pair[protected]>=0]] = 0
    assert (pair[support>0]>=0).all()
    heights = np.arange(.152,.221,.007)
    basis = .001*(support*np.sign(x-plane))[:,None]*np.exp(-.5*((y[:,None]-heights)/.006)**2)
    basis = (basis-basis[pair])/2
    camera = fit['cameras'][0]
    faces = np.load(SUB/'topology_l2.npz')['triangles']
    edges = np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    rows = np.arange(346,425)
    q = project(surface,camera)
    ys = q[edges,1]
    local = edges[(ys.min(1)<=rows[-1]+1)&(ys.max(1)>rows[0]-1)]
    ids,inverse = np.unique(local,return_inverse=True)
    local = inverse.reshape(-1,2)
    cut = Contour(q[ids],local,rows)
    obs = photo_edges(rows)
    direction = np.asarray(camera['R'])[:,0]*[camera['scale'],-camera['scale'],1]
    sb = s[ids]@basis
    def residual(c):
        pos = q[ids]+(sb@c)[:,None]*direction
        diff = cut.measure(pos)[::2]-obs[::2]
        return np.r_[diff.ravel(),.35*c,.8*np.diff(c,2)]
    coeff = least_squares(residual,np.zeros(len(heights)),bounds=(-4,4)).x
    new = v.copy()
    new[:,0] += basis@coeff
    new = new.astype('<f4')
    delta = new-v
    new_bind = (bind+delta).astype('<f4')
    assert np.isfinite(new).all() and np.isfinite(new_bind).all()
    assert np.array_equal(v[:,1:],new[:,1:]) and np.max(abs((new_bind.astype(float)-bind)-delta))<1e-8
    new.tofile(WORK/fit['verticesFile'])
    new_bind.tofile(WORK/fit['displacementFile'])
    levels = {}
    for level in range(3):
        st = load_npz(SUB/f'stencil_l{level}.npz')
        tri = np.load(SUB/f'topology_l{level}.npz')['triangles']
        a,b = st@v,st@new
        changed = np.any(a!=b,axis=1)
        affected = changed[tri].any(1)
        hits = [focused_contacts(mesh,tri,affected,WORK/f'{name}-L{level}.json') for mesh,name in [(a,'old'),(b,'new')]]
        assert hits[0]==hits[1]
        t = tri[affected]
        area = continuous_triangle_area(a,b,t)
        normals = [np.cross(mesh[t[:,1]]-mesh[t[:,0]],mesh[t[:,2]]-mesh[t[:,0]]) for mesh in [a,b]]
        assert ((normals[0]*normals[1]).sum(1)>0).all() and area['minimum_area_m2'].min()>5e-13
        levels[level] = dict(affected_faces=int(affected.sum()),added_contacts=0,min_path_area_ratio=float(area['minimum_area_ratio'].min()))
    for key in keys:
        assert not changed[fixed[key]].any()
    assert not changed[(abs(a[:,0]-plane)<.021)|(a[:,1]<.143)|(a[:,1]>.228)].any()
    partners = mirror['vertex_pair'][changed]
    assert (partners>=0).all()
    mirror_mm = np.linalg.norm(b[partners]*[-1,1,1]+[2*plane,0,0]-b[changed],axis=1).max()*1000
    assert mirror_mm<.0002
    curves = [cut.measure(project(mesh[ids],camera)) for mesh in [a,b]]
    metrics = [dict(left=float(np.sqrt(np.mean(e[:,0]**2))),right=float(np.sqrt(np.mean(e[:,1]**2))),
                    both=float(np.sqrt(np.mean(e**2)))) for e in [(p-obs)[1::2] for p in curves]]
    assert all(metrics[1][k]<metrics[0][k] for k in metrics[0])
    profile = [curve(mesh,edges,fit['cameras'][2],np.arange(390,493))[0] for mesh in [a,b]]
    drift = float(np.max(abs(profile[1]-profile[0])))
    assert drift<.01
    report = dict(revision=REV,baseline=fit['modelRevision'],heldout_front_rms_px=metrics,
                  rows=[346,424],fit_rows='even',review_rows='odd',threshold_min_rgb=232,
                  left_profile_max_change_px=drift,levels=levels,mirror_error_mm=float(mirror_mm),
                  changed_controls=int(np.any(delta,axis=1).sum()),max_move_mm=float(abs(delta).max()*1000),
                  native_sha256=sha(WORK/fit['verticesFile']),bind_sha256=sha(WORK/fit['displacementFile']))
    write(WORK/'front-neck.json',report)
    np.savez(WORK/'curves.npz',rows=rows,target=obs,before=curves[0],after=curves[1])
    print(report)


if __name__=='__main__':
    build()
