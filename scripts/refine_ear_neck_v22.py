"""Fit the sublobular outline and fair the lateral neck on paired native controls."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.sparse import load_npz
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree

from refine_front_jaw_v19 import ASSETS, PHOTO, ROOT, SUB, compact, read, rms, sha

BASE = ROOT/'scripts/data/v22/baseline-v21'
WORK = ROOT/'.work/ear-neck-v22'


def ease(x):
    x = np.clip(x,0,1)
    return x**3*(10+x*(-15+6*x))


class OuterArc:
    """Intersect parallel photo normals with the complete projected triangle mesh."""
    def __init__(self, top, camera, side):
        self.tri = top['triangles']
        self.R = np.asarray(camera['R'])
        self.scale = camera['scale']
        self.shift = [camera['tx'],camera['ty']]
        a = np.radians(32)
        self.axes = np.array([[side*np.cos(a),np.sin(a)],[-side*np.sin(a),np.cos(a)]])
        self.origin = np.array([183 if side<0 else 365,286])
        photo = np.asarray(Image.open(PHOTO).crop((0,0,512,512)).convert('L'),float)
        self.stations = np.arange(-17.,44.,1.)
        offsets = np.arange(-22,22.01,.1)
        xy = (self.origin+self.stations[:,None,None]*self.axes[1] +
              offsets[None,:,None]*self.axes[0])
        vals = map_coordinates(photo,xy[...,::-1].transpose(2,0,1),order=1)
        gradient = gaussian_filter1d(vals,5,order=1,axis=1)
        self.target = offsets[np.argmax(gradient[:,10:-10],axis=1)+10]

    def measure(self,v):
        q = v@self.R.T
        q[:,:2] = (q[:,:2]*[self.scale,-self.scale]+self.shift-self.origin)@self.axes.T
        tr = self.tri
        y = q[tr,1]
        tr = tr[(y.max(axis=1)>=self.stations.min())&(y.min(axis=1)<=self.stations.max())]
        y = q[tr,1]
        minima,maxima = y.min(axis=1),y.max(axis=1)
        values,hits = [],[]
        for station,obs in zip(self.stations,self.target):
            faces = tr[(minima<=station)&(maxima>station)]
            ends = faces[:,[1,2,0]]
            start,end = q[faces],q[ends]
            crosses = (start[:,:,1]<=station)!=(end[:,:,1]<=station)
            ids = faces[crosses].reshape(-1,2)
            other = ends[crosses].reshape(-1,2)
            weight = (station-q[ids,1])/(q[other,1]-q[ids,1])
            x = q[ids,0]+weight*(q[other,0]-q[ids,0])
            # Exterior of the union of ALL intervals seen from the adjacent
            # background. This cannot select a hidden jaw or an internal seam.
            outside = obs+15
            assert not ((x.min(axis=1)<outside)&(x.max(axis=1)>outside)).any()
            x[x>outside] = -np.inf
            j,k = np.unravel_index(np.argmax(x),x.shape)
            values.append(x[j,k])
            hits.append(v[ids[j,k]]+weight[j,k]*(v[other[j,k]]-v[ids[j,k]]))
        return np.array(values),np.array(hits)



def neck_sheet(surface, triangles):
    """Sample true lateral skin X at 0.5 mm intervals in the sagittal plane."""
    from raster_backend import RasterBackend
    y = np.arange(196,251,.5)
    z = np.arange(-20,64,.5)
    q = surface[:,[2,1,0]]*1000
    q[:,:2] = (q[:,:2]-[z[0],y[0]])*2+.5
    depth,faces,_ = RasterBackend().hits(q,triangles)
    return y,z,np.where(faces[:len(y),:len(z)]>=0,depth[:len(y),:len(z)],np.nan)


def neck_fairing(base,surface,triangles,pair,plane,broad):
    from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
    from scipy.ndimage import gaussian_filter
    y,z,sheet = neck_sheet(surface,triangles)
    anchors = np.array([-15,-12,8,55,61])
    sections = sheet[:,np.searchsorted(z,anchors)]
    assert np.isfinite(sections).all()
    smooth = PchipInterpolator(anchors,sections,axis=1)(np.clip(z,anchors.min(),anchors.max()))
    change = np.nan_to_num(smooth-sheet,nan=0.)
    # Extend the correction sampled below the ear across the narrow root
    # before tapering it. The hanging lobule is a separate fold in this chart.
    change[y>243] = change[np.searchsorted(y,243)]
    change[y<211] = change[np.searchsorted(y,211)]
    change = gaussian_filter(np.clip(change,-4.5,2.),(9,11),mode='nearest')
    interp = RegularGridInterpolator((y,z),change,bounds_error=False,fill_value=0.)
    xyz = base*1000
    x = abs(xyz[:,0]-plane*1000)
    skin = (np.arange(len(base))<12466)*ease((x-26)/12)
    taper = ease((xyz[:,1]-176)/38)*ease((267-xyz[:,1])/23)
    taper *= ease((xyz[:,2]+17)/9)*ease((63-xyz[:,2])/11)
    taper *= ease((65-x)/12)
    # Reduce retraction immediately at the lobule attachment so the neck
    # continues into its base with a soft tangent.
    if broad:
        taper *= 1-.68*ease((xyz[:,1]-238)/13)*ease((xyz[:,2]-18)/17)
    yz = xyz[:,1:].copy()
    yz[:,0] = np.clip(yz[:,0],y.min(),y.max())
    w = .79*interp(yz)*skin*taper
    result = np.zeros_like(base)
    result[:,0] = .001*np.sign(base[:,0]-plane)*(w+w[pair])*.5
    return result


def contour_fields(base,pair,plane,broad):
    xyz = base*1000
    xyz[:,0] = abs(xyz[:,0]-plane*1000)
    skin = np.arange(len(base))<12466
    fields = []
    # Lower free lobule, attachment fold, anterior cheek and its lower join.
    # The posterior sheet is faired first; it must not be widened to fit the
    # cheek outline again. All fields are shared by existing topological pairs.
    handles = [((65,252,27),(15,12,22),(0,1)),((59,250,40),(10,9,14),(0,1))]
    if not broad:
        handles.extend([((54,248,66),(23,25,34),(0,)),((55,255,60),(18,15,25),(0,)),((50,233,68),(18,20,27),(0,))])
    for center,scale,axes in handles:
        w = compact(np.linalg.norm((xyz-center)/scale,axis=1),1.)*skin
        w = (w+w[pair])*.0005
        for axis in axes:
            field = np.zeros_like(base)
            field[:,axis] = w*(np.sign(base[:,0]-plane) if axis==0 else 1)
            fields.append(field)
    if not broad:
        return np.asarray(fields)
    # Spread the anterior cheek correction across the cheek sheet. A small
    # spherical handle here leaves a highlight on the masseter in side light.
    x,y,z = xyz.T
    w = skin*ease((x-30)/22)*ease((y-226)/25)*ease((275-y)/27)
    w *= ease((z-34)/34)*ease((116-z)/33)
    field = np.zeros_like(base)
    field[:,0] = .0005*(w+w[pair])*np.sign(base[:,0]-plane)
    fields.append(field)
    return np.asarray(fields)


def neck_metrics(v,tri):
    y,z,x = neck_sheet(v,tri)
    # Height of the lump above a chord joining its anterior and posterior
    # flanks, compared on identical anatomical sections and in millimetres.
    rows = (y>=219)&(y<=242)
    left,right = np.searchsorted(z,[12,55])
    w = (z[left:right+1]-z[left])/(z[right]-z[left])
    height = x[rows,left:right+1]-(x[rows,left,None]*(1-w)+x[rows,right,None]*w)
    core = x[rows,left:right+1]
    return {'median_section_peak_mm':float(np.median(height.max(axis=1))),
            'maximum_section_peak_mm':float(height.max()),
            'transverse_second_difference_rms_per_mm':rms(np.diff(core,n=2,axis=1)/.5**2)}


def build(out,broad=False):
    anchored = read(ROOT/'scripts/data/v21/release-v21.json')['sha256']
    for f in ('fitted-vertices.bin','fitted-displacement.bin'):
        assert sha(BASE/f)==anchored['dist/assets/'+f]
    assert sha(PHOTO)==read(ROOT/'scripts/data/v20/release-v20.json')['sha256']['dist/assets/reference.png']
    fit = read(BASE/'fitted.json')
    model = np.fromfile(BASE/fit['verticesFile'],'<f4').reshape(-1,3).astype(float)
    bind = np.fromfile(BASE/fit['displacementFile'],'<f4').reshape(-1,3).astype(float)
    sym = read(ASSETS/fit['faceSymmetryFile'])
    mapping = np.load(ROOT/'scripts/data/v10/ears/final/subdivision-mirror-l2.npz')
    pair = mapping['native_pair'].copy()
    pair[pair<0] = np.flatnonzero(pair<0)
    plane = sym['planeXMetres']
    S = load_npz(SUB/'stencil_l2.npz')
    top = np.load(SUB/'topology_l2.npz')
    tri = top['triangles']
    baseline = S@model
    arcs = [OuterArc(top,fit['cameras'][0],side) for side in (-1,1)]
    def errors(surface):
        return np.asarray([a.measure(surface)[0]-a.target for a in arcs])
    before = errors(baseline)
    fair = neck_fairing(model,baseline,tri,pair,plane,broad)
    # Preserve the pre-existing asymmetric nape outside the paired jaw region.
    # Freeze the exact stencil footprint, with a smooth join into the edit.
    vp = mapping['vertex_pair']
    valid = vp>=0
    reflected = baseline[vp[valid]]*[-1,1,1]+[2*plane,0,0]
    asymmetric = np.flatnonzero(valid)[np.linalg.norm(baseline[valid]-reflected,axis=1)>1e-7]
    fixed = np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    guard_faces = np.concatenate([fixed[k] for k in ('lip_surface_l2','oral_surface_l2',
        'non_skin_surface_l2','nose_surface_l2','eyelid_surface_l2')])
    outer_guard = np.flatnonzero((baseline[:,1]>.276)|(abs(baseline[:,0]-plane)<.022)|(baseline[:,1]<.164))
    protected = np.unique(S[np.r_[asymmetric,guard_faces,outer_guard]].indices)
    protected = np.union1d(protected,pair[protected])
    distance = cKDTree(model[protected]).query(model)[0]
    join = ease(np.minimum(distance,distance[pair])/.012)
    fair *= join[:,None]
    neck = model+fair
    fields = contour_fields(model,pair,plane,broad)*join[None,:,None]
    station = arcs[0].stations
    train = (station%2==0)
    def objective(e):
        # Balance position and shape in both circles. The lobe on the image
        # left already fits closely, so retain its well-located outside edge.
        weight = np.where(station<6,4.8,1.65 if broad else 1.35)
        return np.r_[e[0,train]*weight[train],e[1,train],
                     1.2*np.diff(e[:,train],axis=1).ravel()]
    coeff = np.zeros(len(fields))
    for _ in range(3):
        current = neck+np.einsum('i,ijk->jk',coeff,fields)
        r = objective(errors(S@current))
        jac = np.column_stack([(objective(errors(S@(current+.15*f)))-r)/.15 for f in fields])
        reg = np.diag([2.7,2.8,1.4,1.4]+([1.8] if broad else [1.3,1.5,1.5]))
        inc = lsq_linear(np.vstack([jac,reg]),np.r_[-r,-reg@coeff],
                         bounds=(-3.5-coeff,3.5-coeff)).x
        coeff += .8*inc
    final = (neck+np.einsum('i,ijk->jk',coeff,fields)).astype('<f4')
    delta = final-model
    result_bind = (bind+delta).astype('<f4')
    new = S@final
    after = errors(new)
    metrics = {}
    for key,mask in [('whole',np.ones(len(station),bool)),('junction',(station>=-3)&(station<=14)),
                     ('cheek',(station>=2)&(station<=31)),('withheld_odd',~train)]:
        metrics[key] = {side:{'before_px':rms(before[ids,mask]),'after_px':rms(after[ids,mask])}
                        for side,ids in [('image_left',0),('image_right',1),('pooled',slice(None))]}
    out.mkdir(parents=True,exist_ok=True)
    final.tofile(out/'fitted-vertices.bin')
    result_bind.tofile(out/'fitted-displacement.bin')
    report = {'version':22,'coefficient_mm':coeff.tolist(),'baseline_vertices_sha256':sha(BASE/'fitted-vertices.bin'),
              'baseline_bind_sha256':sha(BASE/'fitted-displacement.bin'),'reference_sha256':sha(PHOTO),
              'native_sha256':sha(out/'fitted-vertices.bin'),'bind_sha256':sha(out/'fitted-displacement.bin'),
              'changed_controls':int(np.any(delta!=0,axis=1).sum()),'peak_control_motion_mm':float(np.linalg.norm(delta,axis=1).max()*1000),
              'contour':metrics,'neck':{'before':neck_metrics(baseline,tri),'after':neck_metrics(new,tri)},
              'measurement':'Original front tile; exact exterior intersection on fixed oblique scanlines, image-left and image-right evaluated separately. The reference edge is the outward photo luminance gradient. Neck prominence is the lateral section peak above a chord at z=12 and 55 mm for rows y=219..242 mm.',
              'stations_target_before_after_px':{label:np.round(np.c_[station,arc.target,arc.target+b,arc.target+c],4).tolist()
                    for label,arc,b,c in zip(('image_left','image_right'),arcs,before,after)}}
    (out/'sublobular-neck-v22.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
    print(json.dumps({k:report[k] for k in ('contour','neck','coefficient_mm','peak_control_motion_mm')},indent=2))
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=WORK/'candidate')
    build(parser.parse_args().out)

