"""Fit the v18 jaw to the original front tile using visible S2 occluding edges."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.sparse import load_npz
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'dist/assets'
BASE = ROOT / 'scripts/data/v18/integration/final'
SUB = ROOT / '.work/refine-v2/subdivision'
PHOTO = ASSETS / 'reference.png'
# Hand-traced guides in the original 512 x 512 tile, clockwise through the chin.
GUIDE = [[186,290],[193,310],[202,328],[208,337],[219,350],[231,362],
         [245,374],[257,381],[268,385],[277,386],[287,384],[300,380],
         [311,373],[324,360],[335,347],[343,335],[352,319],[358,303],[362,290]]
ORIGIN = np.array([275.,268.])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def photo_samples():
    # Search a narrow strip across the trace for the strongest luminance edge.
    # This also follows the jaw against the neck where foreground masks fail.
    guide = np.array(GUIDE) - ORIGIN
    angles = np.arange(-73, 74, 1)
    theta = np.radians(angles)
    rays = np.column_stack([np.sin(theta), np.cos(theta)])
    radii = np.interp(theta, np.arctan2(*guide.T), np.linalg.norm(guide, axis=1))
    photo = np.asarray(Image.open(PHOTO).crop((0,0,512,512)).convert('L'), float)
    steps = np.arange(-4.,4.01,.125)
    xy = ORIGIN + (radii[:,None,None] + steps[None,:,None]) * rays[:,None,:]
    intensity = map_coordinates(gaussian_filter(photo,.8), xy[:,:,::-1].transpose(2,0,1), order=1)
    slope = np.gradient(intensity,axis=1)
    # Below the neck junction the skin becomes darker across the jaw. A
    # stronger positive edge nearby is the silhouette of the neck itself.
    gradient = np.where((np.abs(angles)<45)[:,None], -slope, np.abs(slope))
    offset = steps[gradient[:,4:-4].argmax(axis=1) + 4]
    return angles, rays, radii + offset


def cross2(a,b):
    return a[...,0]*b[...,1] - a[...,1]*b[...,0]


class VisibleJaw:
    def __init__(self, top, camera):
        self.tri = top['triangles']
        self.R = np.array(camera['R'])
        self.scale = camera['scale']
        self.translation = [camera['tx'],camera['ty']]
        # Only two-sided manifold edges can be jaw occluding contours.
        e = np.sort(self.tri[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)
        keys = e[:,0].astype(np.int64) * len(top['component_id']) + e[:,1]
        order = np.argsort(keys)
        ix = np.flatnonzero(np.diff(keys[order]) == 0)
        self.edges = e[order[ix]]
        self.incident = np.column_stack([order[ix],order[ix+1]]) // 3

    def measure(self, surface, rays, target):
        q = surface @ self.R.T
        q[:,:2] = q[:,:2] * [self.scale,-self.scale] + self.translation
        tri = q[self.tri]
        facing = cross2(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]) < 0
        e = self.edges[facing[self.incident[:,0]] != facing[self.incident[:,1]]]
        a,b = q[e[:,0]],q[e[:,1]]
        low,high = tri[:,:,:2].min(axis=1),tri[:,:,:2].max(axis=1)
        values, hits = np.full(len(rays),np.nan), np.full((len(rays),3),np.nan)
        for i,(ray,radius) in enumerate(zip(rays,target)):
            # Intersect the measured photo ray with the actual projected edges.
            edge = b[:,:2]-a[:,:2]
            den = cross2(ray,edge)
            with np.errstate(divide='ignore',invalid='ignore'):
                t = cross2(a[:,:2]-ORIGIN,edge)/den
                u = cross2(a[:,:2]-ORIGIN,ray)/den
            possible = np.flatnonzero((u>=0)&(u<=1)&(np.abs(t-radius)<18))
            for j in possible[np.argsort(abs(t[possible]-radius))]:
                xy = ORIGIN + ray*t[j]
                p = tri[np.all((low<=xy+1e-7)&(high>=xy-1e-7),axis=1)]
                v,w = p[:,1]-p[:,0],p[:,2]-p[:,0]
                area = cross2(v,w)
                with np.errstate(divide='ignore',invalid='ignore'):
                    k = cross2(xy-p[:,0,:2],w)/area
                    l = cross2(v,xy-p[:,0,:2])/area
                inside = (k>=-1e-7)&(l>=-1e-7)&(k+l<=1+1e-7)
                depths = (p[:,0,2]+k*v[:,2]+l*w[:,2])[inside]
                z = a[j,2]+u[j]*(b[j,2]-a[j,2])
                hit = surface[e[j,0]]*(1-u[j])+surface[e[j,1]]*u[j]
                # Exclude a visible neck/background boundary behind the jaw.
                if hit[2] > .025 and z >= depths.max(initial=-np.inf)-1e-7:
                    values[i],hits[i] = t[j],hit
                    break
        return values,hits


def compact(distance, radius):
    t = np.minimum(distance/radius,1.)
    return (1-t)**4 * (1+4*t)


def jaw_fields(base, s2, hits, angles, plane):
    from mirror_jaw_surface_v7 import mirror_map
    pair = mirror_map(len(base))
    fixed = np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    ear = np.load(ROOT/'scripts/data/v13/fairing/ear-scope/ear-scope-v13.npz')
    mouth = np.load(ROOT/'scripts/data/v13/fairing/lip-rings-final/mouth-ring-grid-v13.npz')
    protected_s2 = np.unique(np.concatenate([fixed[k] for k in (
        'lip_surface_l2','oral_surface_l2','nose_surface_l2','eyelid_surface_l2','ear_surface_l2','non_skin_surface_l2')] + [ear['l2']]))
    protected = np.unique(np.r_[s2[protected_s2].indices, ear['native'], mouth['ring_grid'].ravel()])
    protected = np.union1d(protected,pair[protected])
    distance = cKDTree(base[protected]).query(base)[0]
    guard = 1-compact(np.minimum(distance,distance[pair]),.009)
    guard[protected] = 0
    xyz = base.copy()
    xyz[:,0] = abs(xyz[:,0]-plane)
    fields = []
    for angle in (16,25,34,43,52):
        # Average the two measured edge locations on one half of the face.
        samples = hits[np.abs(np.abs(angles)-angle)<=1].copy()
        samples[:,0] = abs(samples[:,0]-plane)
        center = np.median(samples,axis=0)
        w = compact(np.linalg.norm(xyz-center,axis=1),.030)
        w = .5*(w+w[pair])*guard
        direction = np.radians(angle+10.)
        field = np.zeros_like(base)
        field[:,0] = np.sign(base[:,0]-plane)*np.sin(direction)*w
        field[:,1] = -np.cos(direction)*w
        field[pair==np.arange(len(base)),0] = 0
        fields.append(field*.001)
    return np.array(fields), protected, pair


def rms(values):
    return float(np.sqrt(np.mean(values**2)))


def fit_jaw(out):
    release = read(ROOT/'scripts/data/v18/release-v18.json')['assets']
    for name in ('fitted-vertices.bin','fitted-displacement.bin','fitted.json','face-animation-symmetry-v18.json'):
        # Git checkouts may convert JSON line endings.
        raw = (BASE/name).read_bytes()
        if name.endswith('.json'):
            raw = raw.replace(b'\r\n', b'\n')
        assert hashlib.sha256(raw).hexdigest() == release['dist/assets/'+name], name
    assert sha(PHOTO) == '135984e420cc408543f0c7851fd6258208de359c8545137699f3e846d39eef90'
    base = np.fromfile(BASE/'fitted-vertices.bin','<f4').reshape(-1,3).astype(float)
    bind = np.fromfile(BASE/'fitted-displacement.bin','<f4').reshape(-1,3).astype(float)
    camera = read(BASE/'fitted.json')['cameras'][0]
    plane = read(BASE/'face-animation-symmetry-v18.json')['planeXMetres']
    s2 = load_npz(SUB/'stencil_l2.npz')
    mesh = VisibleJaw(np.load(SUB/'topology_l2.npz'),camera)
    angles,rays,target = photo_samples()
    baseline,hits = mesh.measure(s2@base,rays,target)
    assert np.isfinite(baseline).all()
    fields,protected,pair = jaw_fields(base,s2,hits,angles,plane)
    train = (abs(angles)<=55)&(angles%2==0)
    # Small perturbations re-evaluate the subdivided, visibility-tested edge.
    columns = []
    for field in fields:
        shifted,_ = mesh.measure(s2@(base+.2*field),rays,target)
        columns.append((shifted[train]-baseline[train])/.2)
    A = np.column_stack(columns)
    coefficients = np.linalg.lstsq(np.vstack([A,1.1*np.eye(len(fields))]),
                                    np.r_[target[train]-baseline[train],np.zeros(len(fields))],rcond=None)[0]
    result = (base+np.einsum('i,ijk->jk',coefficients,fields)).astype('<f4')
    delta = result-base
    updated_bind = (bind+delta).astype('<f4')
    after,_ = mesh.measure(s2@result,rays,target)
    changed = np.any(delta!=0,axis=1)
    mirror_error = np.linalg.norm(delta-delta[pair]*[-1,1,1],axis=1).max()
    assert np.isfinite(after).all() and not changed[protected].any()
    assert mirror_error < 3e-8 and np.abs((updated_bind-bind)-delta).max()<1e-8
    subsets = {'fit_even_degrees':train,'interleaved_odd_degrees':(abs(angles)<=55)&(angles%2!=0),
               'full_measured_arc':np.ones(len(angles),bool)}
    metrics = {k:{'samples':int(mask.sum()),'before_px':rms((baseline-target)[mask]),
                  'after_px':rms((after-target)[mask])} for k,mask in subsets.items()}
    assert all(m['after_px']<m['before_px'] for m in metrics.values())
    out.mkdir(parents=True,exist_ok=True)
    result.tofile(out/'fitted-vertices.bin')
    updated_bind.tofile(out/'fitted-displacement.bin')
    report = {'photo_sha256':sha(PHOTO),'camera':camera,'baseline_native_sha256':release['dist/assets/fitted-vertices.bin'],
              'baseline_bind_sha256':release['dist/assets/fitted-displacement.bin'],
              'native_sha256':sha(out/'fitted-vertices.bin'),'bind_sha256':sha(out/'fitted-displacement.bin'),
              'measurement':'Radial residual in original front-tile pixels from (275,268) to the visible S2 jaw edge. Odd angles are withheld on the same photograph.',
              'metrics':metrics,'coefficients_mm':coefficients.tolist(),'changed_controls':int(changed.sum()),
              'max_displacement_mm':float(np.linalg.norm(delta,axis=1).max()*1000),
              'mirror_delta_max_mm':float(mirror_error*1000),'protected_controls':len(protected),
              'rays_angle_photo_before_after_px':np.round(np.c_[angles,target,baseline,after],4).tolist()}
    (out/'front-jaw-v19.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(metrics,report['changed_controls'],report['max_displacement_mm'],flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'.work/jaw-v19/candidate')
    fit_jaw(parser.parse_args().out)
