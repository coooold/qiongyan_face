"""Fit the lateral mandibular border to two original views, starting at v19."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import lsq_linear
from scipy.sparse import load_npz
from scipy.spatial import cKDTree

from bake_reference_texture import vertex_normals
from raster_backend import RasterBackend
from refine_front_jaw_v19 import (ROOT, SUB, ASSETS, PHOTO, VisibleJaw, compact,
                                  cross2, photo_samples, read, rms, sha)

BASE = ROOT/'scripts/data/v20/baseline-v19'
WORK = ROOT/'.work/jaw-ear-v20'
# Visible jaw-neck transition from the chin towards the ear on original tiles.
GUIDES = {
    1: [(195,387),(207,383),(220,378),(232,372),(246,365),
        (259,357),(273,347),(285,338),(295,326),(302,313),(309,298),(312,290)],
    2: [(134,382),(147,379),(160,375),(173,371),(186,365),(200,357),
        (212,350),(223,342),(232,332),(238,320),(242,306),(243,298)]}


def sample(array, xy):
    return map_coordinates(array,xy[...,::-1].transpose(2,0,1),order=1,mode='nearest')


def trace(view):
    guide = np.array(GUIDES[view],float)
    distance = np.r_[0,np.cumsum(np.linalg.norm(np.diff(guide,axis=0),axis=1))]
    curve = PchipInterpolator(distance,guide,axis=0)
    t = np.arange(1,distance[-1],3)
    xy,tangent = curve(t),curve(t,1)
    normal = tangent[:,[1,0]]*[-1,1]
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    offsets = np.arange(-3,3.01,.25)
    img = np.asarray(Image.open(PHOTO).crop((512*view,0,512*view+512,512)).convert('L'),float)
    intensity = sample(img,xy[:,None]+offsets[None,:,None]*normal[:,None])
    slope = gaussian_filter1d(intensity,3,axis=1,order=1)
    weight = np.maximum(-slope,0)
    corrections = (weight@offsets)/np.maximum(weight.sum(axis=1),1e-10)
    corrections = gaussian_filter1d(corrections,1.1)
    return xy+corrections[:,None]*normal,normal


class JawView:
    def __init__(self, topology, camera, view):
        self.mesh = VisibleJaw(topology,camera)
        self.target,self.normal = trace(view)
        self.raster = RasterBackend()

    def measure(self, surface, normals):
        """Measure exact visible folds and broad normal transitions independently."""
        mesh = self.mesh
        q = surface@mesh.R.T
        q[:,:2] = q[:,:2]*[mesh.scale,-mesh.scale]+mesh.translation
        tri = q[mesh.tri]
        facing = cross2(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])<0
        edges = mesh.edges[facing[mesh.incident[:,0]]!=facing[mesh.incident[:,1]]]
        a,b = q[edges[:,0]],q[edges[:,1]]
        edge = b[:,:2]-a[:,:2]
        low,high = tri[:,:,:2].min(axis=1),tri[:,:,:2].max(axis=1)
        # Render the full mesh at 2x in a crop enclosing the entire trace.
        origin = self.target.min(axis=0)-20
        raster_q = q.copy()
        raster_q[:,:2] = (q[:,:2]-origin)*2+.5
        _,faces,bary = self.raster.hits(raster_q,mesh.tri)
        down = (normals[mesh.tri[faces],1]*bary).sum(axis=2)
        offsets = np.arange(-13,13.01,.25)
        coords = self.target[:,None]+self.normal[:,None]*offsets[None,:,None]
        curve = sample(down,(coords-origin)*2)
        slope = gaussian_filter1d(curve,6,order=1,axis=1)
        # In the profile the jaw blends into the neck. Use the centroid of
        # the descending normal transition in a fixed window for these soft
        # landmarks. This metric is explicitly separate from silhouette error.
        weight = np.maximum(-slope,0) * np.exp(-.5*(offsets/7)**2)
        turn = (weight@offsets)/np.maximum(weight.sum(axis=1),1e-10)
        rows = np.arange(len(turn))
        fold = np.full(len(rows),np.nan)
        for i,(point,ray) in enumerate(zip(self.target,self.normal)):
            den = cross2(ray,edge)
            with np.errstate(divide='ignore',invalid='ignore'):
                t = cross2(a[:,:2]-point,edge)/den
                u = cross2(a[:,:2]-point,ray)/den
            ids = np.flatnonzero((abs(t)<12)&(u>=0)&(u<=1))
            for j in ids[np.argsort(abs(t[ids]))]:
                xy = point+t[j]*ray
                p = tri[np.all((low<=xy+1e-7)&(high>=xy-1e-7),axis=1)]
                h,k = p[:,1]-p[:,0],p[:,2]-p[:,0]
                with np.errstate(divide='ignore',invalid='ignore'):
                    s = cross2(xy-p[:,0,:2],k)/cross2(h,k)
                    r = cross2(h,xy-p[:,0,:2])/cross2(h,k)
                inside = (s>=-1e-7)&(r>=-1e-7)&(s+r<=1+1e-7)
                nearest = (p[:,0,2]+s*h[:,2]+r*k[:,2])[inside].max(initial=-np.inf)
                hit = (1-u[j])*surface[edges[j,0]]+u[j]*surface[edges[j,1]]
                # The near side of the mandible is positive X in these cameras.
                if hit[0]>.014 and a[j,2]+u[j]*(b[j,2]-a[j,2])>=nearest-1e-7:
                    fold[i] = t[j]
                    break
        return fold,turn



def deformation_fields(base, stencil, plane, pairing):
    fixed = np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    ears = np.load(ROOT/'scripts/data/v13/fairing/ear-scope/ear-scope-v13.npz')
    rings = np.load(ROOT/'scripts/data/v13/fairing/lip-rings-final/mouth-ring-grid-v13.npz')
    domains = [fixed[k] for k in ('ear_surface_l2','lip_surface_l2','oral_surface_l2',
                                   'eyelid_surface_l2','nose_surface_l2','non_skin_surface_l2')]
    frozen = np.unique(np.r_[stencil[np.concatenate(domains+[ears['l2']])].indices,
                             ears['native'],rings['ring_grid'].ravel()])
    # Pin the existing central chin and all non-skin vertices as well.
    frozen = np.union1d(frozen,np.flatnonzero((abs(base[:,0]-plane)<.013)|(base[:,1]<.188)))
    frozen = np.union1d(frozen,pairing[frozen])
    distance = cKDTree(base[frozen]).query(base)[0]
    guard = 1-compact(np.minimum(distance,distance[pairing]),.012)
    xyz = base.copy()*1000
    xyz[:,0] = abs(base[:,0]-plane)*1000
    # Anchors follow the visible v19 lateral jaw in model millimetres.
    fields = []
    for center in [(24,206,84),(34,213,69),(43,222,56),(49,232,45),(53,241,34)]:
        weight = compact(np.linalg.norm(xyz-center,axis=1),39)
        weight = (weight+weight[pairing])*.5*guard*.001
        for axis in (0,1):
            field = np.zeros_like(base)
            field[:,axis] = weight*(np.sign(base[:,0]-plane) if axis==0 else 1)
            fields.append(field)
    # Lateral width can compensate for the small effect that the oblique
    # roll-under motion has on the previously fitted frontal silhouette.
    for center in [(40,216,82)]:
        weight = compact(np.linalg.norm(xyz-center,axis=1),33)
        field = np.zeros_like(base)
        field[:,0] = .0005*(weight+weight[pairing])*guard*np.sign(base[:,0]-plane)
        fields.append(field)
    return np.array(fields)


def fit(out):
    release = read(ROOT/'scripts/data/v19/release-v19.json')['sha256']
    for name in ('fitted-vertices.bin','fitted-displacement.bin'):
        assert sha(BASE/name)==release['dist/assets/'+name]
    assert sha(PHOTO)==release['dist/assets/reference.png']
    fit19 = read(BASE/'fitted.json')
    spec = read(ASSETS/fit19['faceSymmetryFile'])
    assert spec['restGeometrySha256']==sha(BASE/'fitted-vertices.bin')
    base = np.fromfile(BASE/'fitted-vertices.bin','<f4').reshape(-1,3).astype(float)
    bind = np.fromfile(BASE/'fitted-displacement.bin','<f4').reshape(-1,3).astype(float)
    mirror = np.load(ROOT/'scripts/data/v10/ears/final/subdivision-mirror-l2.npz')['native_pair'].copy()
    # This archived pair table is defined only on skin.
    mirror[mirror<0] = np.flatnonzero(mirror<0)
    top = np.load(SUB/'topology_l2.npz')
    S = load_npz(SUB/'stencil_l2.npz')
    fields = deformation_fields(base,S,spec['planeXMetres'],mirror)
    views = [JawView(top,fit19['cameras'][i],i) for i in (1,2)]
    front = VisibleJaw(top,fit19['cameras'][0])
    angle,rays,reference = photo_samples()
    oblique_x,profile_x = (view.target[:,0] for view in views)
    # Common, unambiguous oblique occluding branch. The ear lobe and the
    # external neck boundary beyond the mandibular angle are outside it.
    masks = [(oblique_x>=226)&(oblique_x<=271),(oblique_x>=283)&(oblique_x<=308),
             (profile_x>=184)&(profile_x<=242)]
    def residuals(controls):
        surface = S@controls
        normals = vertex_normals(surface,top['triangles'])
        fold,oblique = views[0].measure(surface,normals)
        _,profile = views[1].measure(surface,normals)
        frontal = front.measure(surface,rays,reference)[0]-reference
        groups = [fold[masks[0]],oblique[masks[1]],profile[masks[2]],frontal]
        assert all(np.isfinite(g).all() for g in groups)
        return groups

    before = residuals(base)
    def samples(groups):
        # Interleave fit and check stations, with equal emphasis on the two
        # original angled views. The central frontal arc stays anchored to v19.
        front_goal = np.where(abs(angle)<55,.4*before[3],0.)
        return np.concatenate([groups[0][::2],groups[1][::2],groups[2][::2],
                               (groups[3]-front_goal)[::2]*2.5])
    initial = samples(before)
    step = .35
    jac = np.column_stack([(samples(residuals(base+step*f))-initial)/step for f in fields])
    damp = np.diag([2.5,1.2]*5+[1.8])
    smooth = np.diff(np.eye(5),axis=0)
    matrix = np.vstack([jac,damp,.8*np.pad(np.kron(smooth,np.eye(2)),((0,0),(0,1)))])
    coeff = lsq_linear(matrix,np.r_[-initial,np.zeros(len(matrix)-len(initial))],bounds=(-3,3)).x
    delta = np.einsum('i,ijk->jk',coeff,fields)
    strength = min(1.,.00165/np.linalg.norm(delta,axis=1).max())
    result = (base+strength*delta).astype('<f4')
    delta = result-base
    updated = (bind+delta).astype('<f4')
    after = residuals(result)
    names = ['oblique_visible_edge','oblique_posterior_normal_turn','profile_normal_turn','front_visible_edge']
    metrics = {}
    for i,name in enumerate(names):
        metrics[name] = {'count':len(before[i]),'v19_px':rms(before[i]),'v20_px':rms(after[i])}
        if i<3:
            metrics[name]['interleaved_check_px'] = [rms(before[i][1::2]),rms(after[i][1::2])]
    out.mkdir(parents=True,exist_ok=True)
    result.tofile(out/'fitted-vertices.bin')
    updated.tofile(out/'fitted-displacement.bin')
    audit = {'version':20,'metrics':metrics,'fit_coefficients_mm':coeff.tolist(),'strength':strength,
             'changed_controls':int(np.any(delta!=0,axis=1).sum()),
             'max_displacement_mm':float(np.linalg.norm(delta,axis=1).max()*1000),
             'native_sha256':sha(out/'fitted-vertices.bin'),'bind_sha256':sha(out/'fitted-displacement.bin'),
             'baseline_native_sha256':sha(BASE/'fitted-vertices.bin'),'baseline_bind_sha256':sha(BASE/'fitted-displacement.bin'),
             'photo_sha256':sha(PHOTO),'method':'Original 512 px tiles. Front and mid-oblique measure visible projected S2 edges. Posterior oblique and profile measure the centroid of the visible downward normal turn in a fixed band relative to the photographic jaw transition. Positive offset is toward the neck.',
             'samples':{name:np.round(np.column_stack([points,old,new]),4).tolist() for name,points,old,new in zip(names,
                  [views[0].target[masks[0]],views[0].target[masks[1]],views[1].target[masks[2]],angle],before,after)}}
    (out/'lateral-jaw-v20.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print(json.dumps(metrics,indent=2),flush=True)
    return audit


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=WORK/'reproduced')
    fit(parser.parse_args().out)

