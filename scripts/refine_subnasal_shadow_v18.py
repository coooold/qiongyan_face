#!/usr/bin/env python3
"""Inspect and correct a bounded subnasal region on the frozen v17 surface.

All evidence uses the actual Catmull--Clark limit samples and fixed cameras.
The original photographs are observations; underside cameras are inspection
views only.  No screen-space paint or per-view geometry is used.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import shutil

import numpy as np
from PIL import Image
from scipy.sparse import load_npz, diags, eye as sparse_eye
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from diagnose_nose_v8 import normals, montage
from raster_backend import RasterBackend
from refine_nostril_softness_v15 import cameras, project, graph_data, contacts
from refine_nostril_ghost_v11 import sample, hemispheric_visibility, laplacian
from mirror_jaw_surface_v7 import c2, mirror_map
from refine_nose_lips_v14 import RowContour, metrics as contour_metrics, GROUPS

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'scripts/data/v18/baseline-v17'
SUB = ROOT / '.work/refine-v2/subdivision'
PLANE = -.0003175994788762182


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load():
    manifest = json.loads((BASE/'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        if sha(BASE/name) != expected:
            raise ValueError('Frozen baseline changed: '+name)
    native = np.fromfile(BASE/'fitted-vertices.bin', '<f4').reshape(-1, 3)
    bind = np.fromfile(BASE/'fitted-displacement.bin', '<f4').reshape(-1, 3)
    S = load_npz(SUB/'stencil_l2.npz')
    T = np.load(SUB/'topology_l2.npz')
    fit = json.loads((BASE/'fitted.json').read_text())
    tex = np.asarray(Image.open(BASE/'skin-reference-v16.png').convert('RGB'))
    eye = np.asarray(Image.open(BASE/'eye-reference-v16.png').convert('RGB'))
    return native, bind, S, T, fit, tex, eye


def clay(v, T, c, backend, size, n=None, mode='balanced'):
    faces = T['render_to_vertex'][T['render_triangles']]
    p = project(v, c)
    p[:, :2] += .5
    depth, hit, bary = backend.hits(p, faces, size)
    valid = hit >= 0
    if n is None:
        n = normals(v, T['triangles'])
    nn = np.sum(n[faces[hit[valid]]] * bary[valid, :, None], axis=1)
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-20)
    nn = nn @ np.asarray(c['R']).T
    nn[nn[:, 2] < 0] *= -1
    if mode == 'frontal':
        val = .25 + .75*np.maximum(nn[:, 2], 0)
    else:
        l = np.array([-.65, .35, .68]); l /= np.linalg.norm(l)
        r = l.copy(); r[0] *= -1
        if mode == 'left':
            val = .28 + .72*np.maximum(nn@l, 0)
        elif mode == 'right':
            val = .28 + .72*np.maximum(nn@r, 0)
        else:
            val = .28 + .36*np.maximum(nn@l, 0) + .36*np.maximum(nn@r, 0)
    rgb = np.full((size, size, 3), 244, np.uint8)
    rgb[valid] = np.clip(235*val[:, None], 0, 255)
    return Image.fromarray(rgb), hit, bary


def render(native, S, T, fit, atlas, eye, out, label='baseline', size=600):
    out.mkdir(parents=True, exist_ok=True)
    v = np.asarray(S@native, float)
    n = normals(v, T['triangles'])
    backend = RasterBackend()
    faces = T['render_to_vertex'][T['render_triangles']]
    fixed, photos = cameras(fit, size)
    views = {}
    for c in fixed + photos[:3]:
        p = project(v, c)
        skin, _, _ = backend.render(p, faces, T['render_uv'], T['render_triangles'], T['render_triangle_material'], atlas, eye, size)
        views[c['name'], 'skin'] = Image.fromarray(skin)
        for mode in ['balanced', 'frontal', 'left', 'right']:
            views[c['name'], mode], _, _ = clay(v, T, c, backend, size, n, mode)
        for mode in ['skin', 'balanced', 'frontal', 'left', 'right']:
            views[c['name'], mode].save(out/f"{label}-{c['name']}-{mode}.png")
    ims = []; labels = []
    for c in fixed:
        for mode in ['skin', 'balanced', 'left', 'right']:
            ims.append(views[c['name'], mode]); labels.append(c['name']+' / '+label+' / '+mode)
    montage(ims, labels, 4, 360).save(out/f'{label}-six-views.jpg', quality=95)
    ref = Image.open(ROOT/'dist/assets/reference.png').convert('RGB')
    ims = []; labels = []
    for c in photos[:3]:
        vi = c['view']; row, col = divmod(vi, 3)
        im = ref.crop((col*512, row*512, (col+1)*512, (row+1)*512)).crop(c['box'])
        ims.append(im); labels.append(c['name']+' / source')
        for mode in ['skin', 'balanced', 'frontal']:
            ims.append(views[c['name'], mode]); labels.append(c['name']+' / '+label+' / '+mode)
    montage(ims, labels, 4, 360).save(out/f'{label}-reference-views.jpg', quality=95)
    (out/'diagnostic-cameras.json').write_text(json.dumps({'size':size, 'fixed':fixed, 'photos':photos}, indent=2)+'\n')
    return views


def geometric_refinement(native, bind, S, T, fit, out, strength=40., max_mm=.32, depth_only=False, lower_y=.247, mls_mm=0., upper_y=.256):
    """Fair the double transverse fold below the columella, not the cavity.

    Earlier blanket protection included this old fold in the profile anchor
    set.  This operation fixes the nasal tip/dorsum, actual aperture and cup,
    and all eleven complete mouth rings.  It permits only the short upper
    philtral transition to relax; its source-profile change is reported.
    """
    base = native.astype(float)
    model = np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz')
    ns, edges, G, L = graph_data(base, model)
    old = np.load(ROOT/'scripts/data/v15/nostril/final/nostril-support-v15.npz')
    domains = np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    rings = old['mouth_rings']
    protected_s = np.unique(np.concatenate([domains[k] for k in
        ['oral_surface_l2','ear_surface_l2','eyelid_surface_l2','non_skin_surface_l2']]))
    # The historical generic lip mask includes the requested upper philtrum.
    # Freeze the real vermilion and the complete oral ring stencil instead.
    v = S@base
    vermilion = domains['lip_surface_l2'][v[domains['lip_surface_l2'], 1] < lower_y]
    protected_s = np.unique(np.r_[protected_s, vermilion, rings.ravel()])
    nasal_profile = old['profile_native'][base[old['profile_native'], 1] >= .2545]
    protected = np.unique(np.r_[S[protected_s].indices, rings.ravel(),
        old['inside_native'],old['rim_native'],old['tip_dorsum_native'],nasal_profile])
    pair = mirror_map(len(base))
    protected = np.unique(np.r_[protected, pair[protected]])
    x = np.abs(base[:ns,0]-PLANE); y = base[:ns,1]; z = base[:ns,2]
    allowed = (x < .011)&(y > lower_y)&(y < upper_y)&(z > .124)&(z < .138)
    allowed[protected[protected<ns]] = False
    boundary_distance = dijkstra(G, directed=False, indices=np.flatnonzero(~allowed), min_only=True)
    w = np.zeros(len(base))
    w[:ns] = c2((.011-x)/.004)*c2((y-lower_y)/.002)*c2((upper_y-y)/.0015)*c2((z-.124)/.004)*c2(boundary_distance/.001)
    w[protected] = 0
    w = np.minimum(w, w[pair]); w[w<1e-6] = 0
    ids = np.flatnonzero(w>0)
    A = L[:,ids]
    K = diags(1/np.maximum(w[ids],.01)**2)+strength*(A.T@A)
    d = spsolve(K.tocsc(), -strength*(A.T@(L@base[:ns])))
    if depth_only:
        d[:,:2]=0
    if mls_mm > 0:
        # Use actual spatial spacing: the short, uneven native rows at the
        # subnasale make an unweighted graph fair retain their band pattern.
        # Area-weighted local quadratic fits preserve the broad philtral
        # concavity while removing the shorter transverse corrugations.
        tri=model['triangles'];tri=tri[np.all(tri<ns,axis=1)]
        area=np.linalg.norm(np.cross(base[tri[:,1]]-base[tri[:,0]],base[tri[:,2]]-base[tri[:,0]]),axis=1)/6
        mass=np.zeros(ns)
        for k in range(3): np.add.at(mass,tri[:,k],area)
        nsn=normals(base,model['triangles'])
        chart=(x<.018)&(y>.241)&(y<.263)&(z>.122)&(nsn[:ns,2]>.05)
        chart[old['inside_native']]=False
        samples=np.flatnonzero(chart);tree=cKDTree(base[samples,:2]*1000)
        d[:]=0
        for j,i in enumerate(ids):
            near=samples[tree.query_ball_point(base[i,:2]*1000,mls_mm)]
            q=(base[near,:2]-base[i,:2])*1000/mls_mm
            h=np.c_[np.ones(len(q)),q[:,0],q[:,1],q[:,0]**2,q[:,0]*q[:,1],q[:,1]**2]
            wi=c2(1-np.linalg.norm(q,axis=1))*mass[near]
            reg=np.diag([1e-15,1e-15,1e-15,1e-12,1e-12,1e-12])
            coef=np.linalg.solve(h.T@(wi[:,None]*h)+reg,h.T@(wi*base[near,2]))
            d[j,2]=(coef[0]-base[i,2])*w[i]
    if mls_mm > 0:
        d = max_mm*.001*np.tanh(d/(max_mm*.001))
    else:
        d *= min(1., max_mm*.001/max(np.linalg.norm(d,axis=1).max(),1e-20))
    delta = np.zeros_like(base); delta[ids] = d
    delta = .5*(delta+delta[pair]*np.array([-1.,1.,1.]))
    delta[protected] = 0
    final = np.asarray(base+delta,'<f4')
    changed_pair = np.flatnonzero(np.any(delta[:6128]!=0,axis=1))
    final[changed_pair+6128] = np.asarray(final[changed_pair]*[-1,1,1]+[2*PLANE,0,0],'<f4')
    delta = final.astype(float)-base
    final.tofile(out/'fitted-vertices.bin')
    np.asarray(bind.astype(float)+delta,'<f4').tofile(out/'fitted-displacement.bin')
    np.asarray(delta,'<f4').tofile(out/'native-delta.bin')
    changed = np.flatnonzero(np.any(delta!=0,axis=1))
    np.savez_compressed(out/'subnasal-geometry-support-v18.npz',
        delta=delta,mask=w,changed_native=changed,protected_native=protected,
        protected_surface_l2=protected_s,mouth_rings=rings,nasal_profile_native=nasal_profile,
        inside_native=old['inside_native'],rim_native=old['rim_native'],
        native_pair=pair,plane_x_m=PLANE,boundary_distance_m=boundary_distance)
    targets=json.loads((ROOT/'scripts/data/v14/baseline-v13/profile-targets.json').read_text())
    groups=[g for v0 in targets['views'] if v0['view']==2 for g in v0['segments'] if g['name'] in GROUPS]
    sampler=RowContour(S,T,fit['cameras'][2])
    before=contour_metrics(sampler,base,groups); after=contour_metrics(sampler,final,groups)
    guards={}
    for k in range(3):
        st=load_npz(SUB/f'stencil_l{k}.npz');top=np.load(SUB/f'topology_l{k}.npz')
        vb=st@base;va=st@final;tri=top['triangles'];t=tri[np.any(np.linalg.norm(st@delta,axis=1)[tri]>1e-12,axis=1)]
        fn=np.cross(vb[t[:,1]]-vb[t[:,0]],vb[t[:,2]]-vb[t[:,0]])
        nn=np.cross(va[t[:,1]]-va[t[:,0]],va[t[:,2]]-va[t[:,0]])
        signed=np.sum(nn*fn,axis=1)/np.maximum(np.sum(fn*fn,axis=1),1e-30)
        guards[str(k)]={'changed_triangles':len(t),'flipped':int((signed<=0).sum()),
            'degenerate':int((np.linalg.norm(nn,axis=1)<1e-12).sum()),'min_signed_area_ratio':float(signed.min())}
        assert not guards[str(k)]['flipped'] and not guards[str(k)]['degenerate']
    report=dict(changed_native=len(changed),max_native_delta_mm=float(np.linalg.norm(delta,axis=1).max()*1000),
        max_l2_delta_mm=float(np.linalg.norm(S@delta,axis=1).max()*1000),
        changed_bbox_mm=[list(base[changed].min(0)*1000),list(base[changed].max(0)*1000)],
        mouth_rings_native_exact=bool(np.array_equal(final[rings],native[rings])),
        mouth_rings_l2_max_delta_mm=float(np.max(np.linalg.norm((S@delta)[rings.ravel()],axis=1))*1000),
        protected_surface_max_delta_mm=float(np.linalg.norm((S@delta)[protected_s],axis=1).max()*1000),
        nasal_profile_native_exact=bool(np.array_equal(final[nasal_profile],native[nasal_profile])),
        rim_native_exact=bool(np.array_equal(final[old['rim_native']],native[old['rim_native']])),
        cup_native_exact=bool(np.array_equal(final[old['inside_native']],native[old['inside_native']])),
        profile_before=before,profile_after=after,geometry_guards=guards,
        max_native_mirror_delta_error_mm=float(np.linalg.norm(delta-delta[pair]*[-1,1,1],axis=1).max()*1000),
        native_sha256=sha(out/'fitted-vertices.bin'),bind_sha256=sha(out/'fitted-displacement.bin'),
        native_delta_sha256=sha(out/'native-delta.bin'))
    (out/'subnasal-geometry-v18.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['changed_native','max_native_delta_mm','max_l2_delta_mm','geometry_guards']},indent=2),flush=True)
    return final, report


def nostril_refinement(native, bind, S, T, fit, out, major=.88, minor=.86, blend=.8, max_mm=.9, collar_mm=2.5, distributed=False, rim_fair_mm=0., affine=False, normal_fair=False, medial_mm=0.):
    """Reshape the existing vestibular entrance without moving the nose.

    A mildly tapered, rounded ellipse in the measured aperture plane supplies
    the local target.  It is an aesthetic target, not a population anatomical
    claim.  The real cup, continuous skin topology, and deep anchors remain.
    """
    base=native.astype(float);model=np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz')
    ns,edges,G,L=graph_data(base,model);pair=mirror_map(len(base))
    old=np.load(ROOT/'scripts/data/v15/nostril/final/nostril-support-v15.npz')
    domains=np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    rim=old['rim_native'];inside=old['inside_native'];rings=old['mouth_rings']
    protected_s=np.unique(np.concatenate([domains[k] for k in ['lip_surface_l2','oral_surface_l2','ear_surface_l2','eyelid_surface_l2','non_skin_surface_l2']]))
    protected=np.unique(np.r_[S[protected_s].indices,rings.ravel(),old['profile_native'],old['tip_dorsum_native'],old['deep_native']])
    protected=np.unique(np.r_[protected,pair[protected]])
    dist=dijkstra(G,directed=False,indices=rim,min_only=True)
    deepdist=dijkstra(G,directed=False,indices=old['deep_native'],min_only=True)
    collar=collar_mm*.001
    allowed=(dist<collar)&(np.abs(base[:ns,0]-PLANE)<.0135)&(base[:ns,1]>.251)&(base[:ns,1]<.263)
    allowed[inside]=True
    allowed[protected[protected<ns]]=False
    fixed_dist=dijkstra(G,directed=False,indices=np.flatnonzero(~allowed),min_only=True)
    fixed_transition=.0018 if affine else .0009
    w=np.zeros(len(base));w[:ns]=c2((collar-dist)/(collar*.55))*c2(fixed_dist/fixed_transition)
    w[inside]=np.maximum(w[inside],c2(deepdist[inside]/.003))
    if medial_mm>0:
        # The tiny paired cells alongside the columella form a single thin
        # anatomical unit.  Independent contraction can intersect those
        # native cells even when the subdivided render looks smooth.
        w[:ns]*=c2((np.abs(base[:ns,0]-PLANE)-medial_mm*.001)/.002)
    w[protected]=0;w=np.minimum(w,w[pair]);w[w<1e-6]=0
    ids=np.flatnonzero(w>0)
    rr=rim[base[rim,0]>PLANE];p=base[rr];center=p.mean(0)
    _,_,axes=np.linalg.svd(p-center);q=(p-center)@axes.T
    mid=(q.max(0)+q.min(0))/2;mid[2]=0
    half=(q.max(0)-q.min(0))/2
    angle=np.arctan2((q[:,1]-mid[1])/half[1],(q[:,0]-mid[0])/half[0])
    ellipse=q.copy()
    ellipse[:,0]=mid[0]+major*half[0]*np.cos(angle)
    # The long anterior end is gently narrower. The rim remains round there.
    anterior_sign=float(np.sign(axes[0,2]))
    ellipse[:,1]=mid[1]+minor*half[1]*np.sin(angle)*(1-.10*anterior_sign*np.cos(angle))
    H=np.c_[np.ones(len(q)),np.cos(angle),np.sin(angle),np.cos(2*angle),np.sin(2*angle)]
    coeff=np.linalg.lstsq(H,q[:,2],rcond=None)[0]
    ellipse[:,2]=.6*q[:,2]+.4*(H@coeff)
    target=np.zeros_like(base);target[rr]=blend*((ellipse-q)@axes)
    target[pair[rr]]=target[rr]*[-1,1,1]
    rim_weight=np.zeros(len(base));rim_weight[rim]=60
    if distributed:
        positive=ids[base[ids,0]>PLANE]
        qp=(base[positive]-center)@axes.T
        anglep=np.arctan2((qp[:,1]-mid[1])/half[1],(qp[:,0]-mid[0])/half[0])
        # Extend the rim-plane map through the true exterior roll.  The
        # historical labelled cup boundary is inside this roll, so forcing
        # its vertices alone would leave the visible mouth almost unchanged.
        radius=np.sqrt(((q[:,0]-mid[0])/half[0])**2+((q[:,1]-mid[1])/half[1])**2)
        H4=np.c_[np.ones(len(q)),*[f(k*angle) for k in range(1,5) for f in [np.cos,np.sin]]]
        hp=np.c_[np.ones(len(qp)),*[f(k*anglep) for k in range(1,5) for f in [np.cos,np.sin]]]
        old_radius=hp@np.linalg.lstsq(H4,radius,rcond=None)[0]
        dp=np.zeros_like(qp)
        dp[:,0]=half[0]*np.cos(anglep)*(major-old_radius)
        dp[:,1]=half[1]*np.sin(anglep)*(minor*(1-.10*anterior_sign*np.cos(anglep))-old_radius)
        if affine:
            dp[:,0]=(major-1)*(qp[:,0]-mid[0])
            dp[:,1]=(minor-1-.04*anterior_sign*(qp[:,0]-mid[0])/half[0])*(qp[:,1]-mid[1])
            if normal_fair:
                anterior=(qp[:,0]-mid[0])/half[0]*anterior_sign
                dp*=c2((1.30-anterior)/.50)[:,None]
        target[positive]=blend*(dp@axes)*w[positive,None]
        target[pair[positive]]=target[positive]*[-1,1,1]
        rim_weight[ids]=18
        rim_weight[rim]=45
    A=L[:,ids];diag=.08/np.maximum(w[ids],.01)**2+rim_weight[ids]
    K=(diags(diag)+2.5*(A.T@A)).tocsc()
    delta=np.zeros_like(base)
    delta[ids]=spsolve(K,rim_weight[ids,None]*target[ids])
    delta*=min(1.,max_mm*.001/max(np.linalg.norm(delta,axis=1).max(),1e-20))
    if rim_fair_mm>0:
        trial=base+delta
        Kf=diags(1/np.maximum(w[ids],.02)**2)+6*(A.T@A)
        fair=spsolve(Kf.tocsc(),-6*(A.T@(L@trial[:ns])))
        if normal_fair:
            nn=normals(trial,model['triangles'])[ids]
            fair=np.sum(fair*nn,axis=1)[:,None]*nn
        fair*=min(1.,rim_fair_mm*.001/max(np.linalg.norm(fair,axis=1).max(),1e-20))
        delta[ids]+=fair
    delta=.5*(delta+delta[pair]*[-1,1,1]);delta[protected]=0
    final=np.asarray(base+delta,'<f4')
    changed_pair=np.flatnonzero(np.any(delta[:6128]!=0,axis=1))
    final[changed_pair+6128]=np.asarray(final[changed_pair]*[-1,1,1]+[2*PLANE,0,0],'<f4')
    delta=final.astype(float)-base
    final.tofile(out/'fitted-vertices.bin');np.asarray(bind.astype(float)+delta,'<f4').tofile(out/'fitted-displacement.bin');np.asarray(delta,'<f4').tofile(out/'native-delta.bin')
    np.savez_compressed(out/'nostril-shape-support-v18.npz',delta=delta,mask=w,
        changed_native=np.flatnonzero(np.any(delta!=0,axis=1)),inside_native=inside,
        rim_native=rim,deep_native=old['deep_native'],protected_native=protected,
        protected_surface_l2=protected_s,profile_native=old['profile_native'],
        mouth_rings=rings,native_pair=pair,plane_x_m=PLANE,rim_distance_m=dist,
        aperture_center_m=center,aperture_axes=axes,aperture_before_q=q,aperture_target_q=ellipse)
    report={'stage':'candidate','method':nostril_refinement.__doc__,
        'settings':dict(major=major,minor=minor,blend=blend,max_mm=max_mm,collar_mm=collar_mm,distributed=distributed,rim_fair_mm=rim_fair_mm,affine=affine,normal_fair=normal_fair,medial_mm=medial_mm),
        'baseline_native_sha256':sha(BASE/'fitted-vertices.bin'),
        'native_sha256':sha(out/'fitted-vertices.bin'),'bind_sha256':sha(out/'fitted-displacement.bin'),
        'max_native_delta_mm':float(np.linalg.norm(delta,axis=1).max()*1000),
        'max_s2_delta_mm':float(np.linalg.norm(S@delta,axis=1).max()*1000),
        'changed_native':int(np.any(delta!=0,axis=1).sum()),
        'profile_native_exact':bool(np.array_equal(final[old['profile_native']],native[old['profile_native']])),
        'nasal_tip_dorsum_exact':bool(np.array_equal(final[old['tip_dorsum_native']],native[old['tip_dorsum_native']])),
        'deep_native_exact':bool(np.array_equal(final[old['deep_native']],native[old['deep_native']])),
        'mouth_rings_exact':bool(np.array_equal(final[rings],native[rings])),
        'protected_surface_max_mm':float(np.linalg.norm((S@delta)[protected_s],axis=1).max()*1000),
        'atlas_changed':False}
    guards={}
    for k in range(3):
        st=load_npz(SUB/f'stencil_l{k}.npz');top=np.load(SUB/f'topology_l{k}.npz')
        vb=st@base;va=st@final;tri=top['triangles'];t=tri[np.any(np.linalg.norm(st@delta,axis=1)[tri]>1e-12,axis=1)]
        fn=np.cross(vb[t[:,1]]-vb[t[:,0]],vb[t[:,2]]-vb[t[:,0]])
        nn=np.cross(va[t[:,1]]-va[t[:,0]],va[t[:,2]]-va[t[:,0]])
        signed=np.sum(nn*fn,axis=1)/np.maximum(np.sum(fn*fn,axis=1),1e-30)
        guards[str(k)]={'changed_triangles':len(t),'flipped':int((signed<=0).sum()),
            'degenerate':int((np.linalg.norm(nn,axis=1)<1e-12).sum()),'min_signed_area_ratio':float(signed.min())}
        assert not guards[str(k)]['flipped'] and not guards[str(k)]['degenerate']
    report['geometry_guards']=guards
    (out/'nostril-shape-v18.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    return final,report


def refresh_appearance(final, S, T, before, out, samples=160):
    """Transport only the change in genuine cavity visibility into the atlas.

    The reference atlas already has photographic illumination.  Repainting a
    new black aperture would duplicate it.  Instead, compare the original
    geometry-derived nasal visibility with visibility on the final mesh and
    update that bounded intrinsic field.  No other skin region is changed.
    """
    v=np.asarray(S@final,float);tri=T['triangles'];rtv=T['render_to_vertex']
    uf=T['render_triangles'];faces=rtv[uf];uv=T['render_uv'];mat=T['render_triangle_material']
    source=np.load(ROOT/'scripts/data/v15/nostril/final/nostril-appearance-support-v15.npz')
    ids=source['l2_ids'];pair=np.load(ROOT/'scripts/data/v10/nose/final/nose-support.npz')['l2_pair']
    alpha=np.zeros(len(v));alpha[ids]=source['l2_alpha']
    backend=RasterBackend();cache=ROOT/'.work/v18/nose/ao-final.npz'
    geomhash=hashlib.sha256(np.asarray(final,'<f4').tobytes()).hexdigest()
    if cache.exists():
        cp=np.load(cache)
        valid=str(cp['geometry_sha256'])==geomhash and int(cp['samples'])==samples
    else:valid=False
    if valid:ao=cp['visibility']
    else:
        print('Recomputing visibility on final actual S2 surface',flush=True)
        ao=hemispheric_visibility(v,faces,normals(v,tri),ids,backend,samples)
        np.savez_compressed(cache,geometry_sha256=geomhash,samples=samples,visibility=ao)
    skintri=tri[np.all(T['component_id'][tri]==0,axis=1)]
    edges=np.unique(np.sort(np.concatenate([skintri[:,[0,1]],skintri[:,[1,2]],skintri[:,[2,0]]]),axis=1),axis=0)
    Lv,bounds=laplacian(edges,v,ids,.7)
    rhs=ao.copy()
    for ii,jj,ww in bounds:np.add.at(rhs,ii,ww)
    vis=np.clip(spsolve(sparse_eye(len(ids),format='csr')+Lv,rhs),0,1)
    fullvis=np.ones(len(v));fullvis[ids]=vis
    fullvis[ids]=.5*(fullvis[ids]+fullvis[pair[ids]])
    vis=fullvis[ids];oldvis=source['l2_hemisphere_visibility']
    factor_new=.40+.60*vis;factor_old=.40+.60*oldvis
    warm_new=np.c_[np.ones(len(ids)),1-.07*(1-vis),1-.09*(1-vis)]
    warm_old=np.c_[np.ones(len(ids)),1-.07*(1-oldvis),1-.09*(1-oldvis)]
    prior=np.zeros((len(v),3));count=np.zeros(len(v));colors=sample(before,uv)
    np.add.at(prior,rtv,colors);np.add.at(count,rtv,1);prior/=np.maximum(count[:,None],1)
    residual=prior[ids]*((factor_new/factor_old)[:,None]*(warm_new/warm_old)-1)
    Lr,_=laplacian(edges,v,ids,.6)
    residual=spsolve(sparse_eye(len(ids),format='csr')+Lr,residual)
    correction=np.zeros_like(prior);correction[ids]=residual
    correction[ids]=.5*(correction[ids]+correction[pair[ids]])
    field=prior+correction
    affected=(mat==0)&np.any(alpha[faces]>0,axis=1)
    pmap,cmap,mask=backend.uv_surface(v,correction,faces[affected],uv,uf[affected],len(before));del pmap
    pmap,amap,amask=backend.uv_surface(v,np.repeat(alpha[:,None],3,axis=1),faces[affected],uv,uf[affected],len(before));del pmap
    allowed=mask&amask&(amap[:,:,0]>1e-8);yy,xx=np.where(allowed)
    blend=np.clip(amap[yy,xx,0],0,1)
    # Apply a residual to the original texels.  Re-rasterizing sampled color
    # itself would blur existing photographic detail even for zero change.
    after=before.copy();after[yy,xx]=np.clip(np.rint(before[yy,xx]+cmap[yy,xx]*blend[:,None]),0,255).astype(np.uint8)
    changed=np.any(after!=before,axis=2)
    Image.fromarray(after).save(out/'skin-subnasal-v18.png')
    Image.fromarray((changed*255).astype(np.uint8)).save(out/'atlas-change-mask-v18.png')
    np.savez_compressed(out/'atlas-change-mask-v18.npz',rows=yy.astype(np.int16),cols=xx.astype(np.int16),alpha=blend.astype(np.float32),
        candidate_rgb=after[yy,xx],changed_rows=np.where(changed)[0].astype(np.int16),changed_cols=np.where(changed)[1].astype(np.int16),
        l2_ids=ids,l2_alpha=alpha[ids],l2_target_rgb=field[ids],baseline_visibility=oldvis,final_visibility=vis,
        baseline_atlas_sha256=sha(BASE/'skin-reference-v16.png'),geometry_sha256=geomhash)
    domains=np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz');protection={}
    for name in ['lip_surface_l2','oral_surface_l2','ear_surface_l2','eyelid_surface_l2','non_skin_surface_l2']:
        protected=np.zeros(len(v),bool);protected[domains[name]]=True
        # Only material 0 samples this skin atlas.  Eye/teeth UVs belong to
        # different textures and can legitimately overlap its coordinates.
        ptex=backend.uv_mask(uv,uf[(mat==0)&np.all(protected[faces],axis=1)],len(before))
        protection[name]={'max_surface_alpha':float(alpha[domains[name]].max()),'changed_texels':int((changed&ptex).sum())}
        assert protection[name]['changed_texels']==0 and protection[name]['max_surface_alpha']==0
    report={'method':refresh_appearance.__doc__,'geometry_sha256':geomhash,'samples':samples,
        'baseline_atlas_sha256':sha(BASE/'skin-reference-v16.png'),'atlas_sha256':sha(out/'skin-subnasal-v18.png'),
        'changed_texels':int(changed.sum()),'changed_outside_domain':int((changed&~allowed).sum()),
        'surface_correction_max_mirror_rgb':float(np.max(np.abs(correction[ids]-correction[pair[ids]]))),
        'max_rgb_step':int(np.max(np.abs(after.astype(np.int16)-before.astype(np.int16)))),
        'visibility_delta_percentiles':np.percentile(vis-oldvis,[0,10,50,90,100]).tolist(),
        'protection':protection,'no_black_aperture_paint':True}
    (out/'subnasal-appearance-v18.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    return after,report


def geometric_evidence(base,final,S,T,fit,out):
    """Measure visible labelled inner surfaces with actual z-buffer hits.

    These values describe the visible anatomical vestibule, not dark texels
    and not a claim that a label boundary is the whole outer aperture rim.
    """
    import cv2
    backend=RasterBackend();faces=T['render_to_vertex'][T['render_triangles']]
    marker=np.zeros(len(base));marker[np.load(ROOT/'scripts/data/v15/nostril/final/nostril-support-v15.npz')['inside_native']]=1
    fraction=S@marker;fixed,_=cameras(fit,600);records=[];ims=[];labels=[]
    for c in fixed:
        per={}
        for label,native in [('baseline',base),('candidate',final)]:
            v=S@native;im,hit,bary=clay(v,T,c,backend,600);valid=hit>=0
            inside=np.zeros((600,600));inside[valid]=np.sum(fraction[faces[hit[valid]]]*bary[valid],axis=1)
            m=valid&(inside>=.5);thresholds={}
            for cutoff in [.35,.5,.65]:
                mm=valid&(inside>=cutoff)
                thresholds[str(cutoff)]=float(mm.sum()/c['scale']**2*1e6)
            ys,xs=np.where(m)
            per[label]={'visible_inner_surface_pixels':int(m.sum()),'visible_inner_surface_projected_mm2':float(m.sum()/c['scale']**2*1e6),
                'inner_label_sensitivity_projected_mm2':thresholds,'bbox_xyxy_px':[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())] if len(xs) else []}
            canvas=np.array(im);contours,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas,contours,-1,(20,170,100),1)
            ims.append(Image.fromarray(canvas));labels.append(c['name']+' '+label+' real inner surface')
        records.append({'view':c['name'],**per})
    montage(ims,labels,4,360).save(out/'geometric-inner-surface-before-after-v18.jpg',quality=95)
    vb=S@base;va=S@final;tri=T['triangles'];edges=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
    roi=(np.abs(vb[:,0]-PLANE)<.007)&(vb[:,1]>.248)&(vb[:,1]<.253)&(vb[:,2]>.125)&(fraction<.05)
    ee=edges[np.all(roi[edges],axis=1)]
    curvature={}
    for label,v in [('baseline',vb),('candidate',va)]:
        nn=normals(v,tri);ang=np.arccos(np.clip(np.sum(nn[ee[:,0]]*nn[ee[:,1]],axis=1),-1,1))
        rate=ang/np.maximum(np.linalg.norm(v[ee[:,0]]-v[ee[:,1]],axis=1)*1000,1e-8)
        curvature[label]={'edges':len(ee),'normal_turn_rad_per_mm_percentiles':np.percentile(rate,[50,90,95,99,100]).tolist()}
    result={'method':geometric_evidence.__doc__,'views':records,'subnasal_normal_curvature':curvature,
        'uses_texture_or_pixel_darkness':False,'camera_parameters_unchanged':True}
    (out/'geometric-aperture-evidence-v18.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def assemble(native,bind,S,T,fit,tex,eye,out,shadow,aperture,appearance=False,audit=False):
    base=native.astype(float)
    sd=np.fromfile(shadow/'fitted-vertices.bin','<f4').reshape(-1,3).astype(float)-base
    ad=np.fromfile(aperture/'fitted-vertices.bin','<f4').reshape(-1,3).astype(float)-base
    final=np.asarray(base+sd+ad,'<f4');delta=final.astype(float)-base
    final.tofile(out/'fitted-vertices.bin');np.asarray(bind.astype(float)+delta,'<f4').tofile(out/'fitted-displacement.bin');np.asarray(delta,'<f4').tofile(out/'native-delta.bin')
    support_s=np.load(shadow/'subnasal-geometry-support-v18.npz');support_a=np.load(aperture/'nostril-shape-support-v18.npz')
    for src,name in [(shadow/'subnasal-geometry-v18.json','root-curvature-stage-v18.json'),(aperture/'nostril-shape-v18.json','aperture-stage-v18.json')]:shutil.copyfile(src,out/name)
    pair=mirror_map(len(base));ids=np.flatnonzero(np.any(delta!=0,axis=1));rings=support_a['mouth_rings']
    outside=np.setdiff1d(np.arange(len(base)),ids)
    np.savez_compressed(out/'subnasal-support-v18.npz',delta=delta,root_delta=sd,aperture_delta=ad,
        changed_native=ids,root_changed_native=np.flatnonzero(np.any(sd!=0,axis=1)),aperture_changed_native=np.flatnonzero(np.any(ad!=0,axis=1)),
        unchanged_native=outside,native_pair=pair,plane_x_m=PLANE,mouth_rings=rings,
        inside_native=support_a['inside_native'],rim_native=support_a['rim_native'],deep_native=support_a['deep_native'],
        root_mask=support_s['mask'],aperture_mask=support_a['mask'])
    old=np.load(ROOT/'scripts/data/v15/nostril/final/nostril-support-v15.npz')
    body=np.flatnonzero((np.arange(len(base))<12466)&(np.abs(base[:,0]-PLANE)<.03)&(base[:,1]>.249)&(base[:,1]<.30)&(base[:,2]>.105)&((np.abs(base[:,0]-PLANE)>=.0135)|(base[:,1]>=.263)))
    report={'status':'candidate pending independent review','method':
        'Two bounded symmetric geometry fields: area/distance-weighted quadratic depth fairing of the short subnasal double fold, and a compact aperture-plane contraction plus a rounded local rim transition. The new aperture is the user-requested aesthetic adjustment, not a claim of improved photographic aperture fitting.',
        'baseline_native_sha256':sha(BASE/'fitted-vertices.bin'),'baseline_bind_sha256':sha(BASE/'fitted-displacement.bin'),'baseline_atlas_sha256':sha(BASE/'skin-reference-v16.png'),
        'native_sha256':sha(out/'fitted-vertices.bin'),'bind_sha256':sha(out/'fitted-displacement.bin'),'delta_sha256':sha(out/'native-delta.bin'),
        'changed_native':len(ids),'bbox_mm':[list(base[ids].min(0)*1000),list(base[ids].max(0)*1000)],
        'max_native_delta_mm':float(np.linalg.norm(delta,axis=1).max()*1000),'max_s2_delta_mm':float(np.linalg.norm(S@delta,axis=1).max()*1000),
        'overlap_of_two_local_fields':int(np.sum(np.any(sd!=0,axis=1)&np.any(ad!=0,axis=1))),
        'unchanged_outside_declared_support':bool(np.array_equal(final[outside],native[outside])),
        'nose_body_outer_alar_and_bridge_native_exact':bool(np.array_equal(final[body],native[body])),
        'nasal_tip_dorsum_exact':bool(np.array_equal(final[old['tip_dorsum_native']],native[old['tip_dorsum_native']])),
        'aperture_only_full_profile_native_exact':bool(np.all(ad[old['profile_native']]==0)),
        'mouth_rings_native_exact':bool(np.array_equal(final[rings],native[rings])),
        'mouth_rings_s2_max_mm':float(np.linalg.norm((S@delta)[rings.ravel()],axis=1).max()*1000),
        'deep_seed_s2_max_mm':float(np.linalg.norm((S@delta)[[4785,10913]],axis=1).max()*1000),
        'native_mirror_delta_error_mm':float(np.linalg.norm(delta-delta[pair]*[-1,1,1],axis=1).max()*1000),
        'bind_delta_error_mm':float(np.linalg.norm(np.fromfile(out/'fitted-displacement.bin','<f4').reshape(-1,3).astype(float)-bind.astype(float)-delta,axis=1).max()*1000),
        'camera_or_global_lighting_changed':False,'topology_changed':False,'diagnostic_limit':'Underside observations are inspection cameras, not extra reference photographs.'}
    targets=json.loads((ROOT/'scripts/data/v14/baseline-v13/profile-targets.json').read_text())
    groups=[g for vv in targets['views'] if vv['view']==2 for g in vv['segments'] if g['name'] in GROUPS]
    sampler=RowContour(S,T,fit['cameras'][2]);report['profile_before']=contour_metrics(sampler,base,groups);report['profile_after']=contour_metrics(sampler,final,groups)
    report['geometry_guards']={};report['contact_audit']={}
    for k in range(3):
        st=load_npz(SUB/f'stencil_l{k}.npz');top=np.load(SUB/f'topology_l{k}.npz')
        vb=st@base;va=st@final;tri=top['triangles'];t=tri[np.any(np.linalg.norm(st@delta,axis=1)[tri]>1e-12,axis=1)]
        fn=np.cross(vb[t[:,1]]-vb[t[:,0]],vb[t[:,2]]-vb[t[:,0]]);nn=np.cross(va[t[:,1]]-va[t[:,0]],va[t[:,2]]-va[t[:,0]])
        signed=np.sum(nn*fn,axis=1)/np.maximum(np.sum(fn*fn,axis=1),1e-30)
        from audit_face_surface_v13 import continuous_triangle_area
        ca=continuous_triangle_area(vb,va,t)
        report['geometry_guards'][str(k)]={'changed_triangles':len(t),'flipped':int((signed<=0).sum()),
            'degenerate':int((np.linalg.norm(nn,axis=1)<1e-12).sum()),'min_signed_area_ratio':float(signed.min()),
            'continuous_minimum_area_m2':float(ca['minimum_area_m2'].min()),'continuous_minimum_area_ratio':float(ca['minimum_area_ratio'].min())}
        assert signed.min()>.12 and ca['minimum_area_m2'].min()>5e-13
        if audit:
            baseline_result=contacts(vb,top,out/f'baseline-all-skin-l{k}.json')
            final_result=contacts(va,top,out/f'candidate-all-skin-l{k}.json')
            bp={tuple(r[:2]) for r in baseline_result['intersections']};cp={tuple(r[:2]) for r in final_result['intersections']}
            report['contact_audit'][str(k)]={'baseline_pairs':len(bp),'candidate_pairs':len(cp),'added_pairs':[list(x) for x in sorted(cp-bp)],'removed_pairs':[list(x) for x in sorted(bp-cp)]}
            assert not cp-bp,'New self contacts at level '+str(k)
    if appearance:tex,report['appearance']=refresh_appearance(final,S,T,tex,out)
    else:report['appearance']={'changed':False,'atlas_sha256':sha(BASE/'skin-reference-v16.png')}
    report['atlas_sha256']=report['appearance']['atlas_sha256']
    report['geometric_evidence']=geometric_evidence(base,final,S,T,fit,out)
    (out/'subnasal-shadow-report-v18.json').write_text(json.dumps(report,indent=2)+'\n')
    render(final,S,T,fit,tex,eye,out,label='candidate')
    print(json.dumps({k:report[k] for k in ['status','native_sha256','bind_sha256','atlas_sha256','geometry_guards','contact_audit']},indent=2),flush=True)
    return final,tex,report


def comparison_evidence(baseline_dir,out):
    fixed=['front','under30','under60','underleft','underright','side']
    for mode,label in [('balanced','clay'),('skin','skin')]:
        ims=[];labels=[]
        for name in fixed:
            ims.extend([Image.open(baseline_dir/f'baseline-{name}-{mode}.png'),Image.open(out/f'candidate-{name}-{mode}.png')])
            labels.extend([name+' v17 '+label,name+' candidate '+label])
        montage(ims,labels,4,360).save(out/f'{label}-six-views-before-after-v18.jpg',quality=95)
    fit=json.loads((BASE/'fitted.json').read_text());_,photos=cameras(fit,600)
    ref=Image.open(ROOT/'dist/assets/reference.png').convert('RGB');ims=[];labels=[]
    for c in photos[:3]:
        vi=c['view'];r,col=divmod(vi,3)
        ims.append(ref.crop((col*512,r*512,(col+1)*512,(r+1)*512)).crop(c['box']));labels.append(c['name']+' original observation')
        for stage,mode,path in [('v17','skin',baseline_dir/f"baseline-{c['name']}-skin.png"),('candidate','skin',out/f"candidate-{c['name']}-skin.png"),('candidate','clay',out/f"candidate-{c['name']}-balanced.png")]:
            ims.append(Image.open(path));labels.append(c['name']+' '+stage+' '+mode)
    montage(ims,labels,4,360).save(out/'reference-before-after-v18.jpg',quality=95)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--diagnose-only', action='store_true')
    p.add_argument('--fair-strength', type=float, default=40.)
    p.add_argument('--max-fair-mm', type=float, default=.32)
    p.add_argument('--no-render', action='store_true')
    p.add_argument('--depth-only', action='store_true')
    p.add_argument('--lower-y', type=float, default=.247)
    p.add_argument('--mls-mm', type=float, default=0.)
    p.add_argument('--upper-y', type=float, default=.256)
    p.add_argument('--nostril-only', action='store_true')
    p.add_argument('--major', type=float, default=.88)
    p.add_argument('--minor', type=float, default=.86)
    p.add_argument('--nostril-blend', type=float, default=.8)
    p.add_argument('--collar-mm', type=float, default=2.5)
    p.add_argument('--distributed-aperture', action='store_true')
    p.add_argument('--rim-fair-mm', type=float, default=0.)
    p.add_argument('--affine-aperture', action='store_true')
    p.add_argument('--normal-fair', action='store_true')
    p.add_argument('--medial-mm', type=float, default=0.)
    p.add_argument('--assemble-shadow', type=Path)
    p.add_argument('--assemble-aperture', type=Path)
    p.add_argument('--appearance', action='store_true')
    p.add_argument('--audit', action='store_true')
    p.add_argument('--build-final', action='store_true',help='Reproduce the selected bounded root and aperture stages from frozen v17 inputs.')
    a = p.parse_args()
    native, bind, S, T, fit, tex, eye = load()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.build_final:
        staging=ROOT/'.work/v18/nose/rebuild'
        shadow=staging/'root';aperture=staging/'aperture';baseline_dir=staging/'baseline'
        shadow.mkdir(parents=True,exist_ok=True);aperture.mkdir(parents=True,exist_ok=True)
        geometric_refinement(native,bind,S,T,fit,shadow,strength=40.,max_mm=.65,depth_only=True,lower_y=.2455,mls_mm=5.,upper_y=.2536)
        nostril_refinement(native,bind,S,T,fit,aperture,major=.90,minor=.72,blend=.9,max_mm=1.1,collar_mm=4.,distributed=True,rim_fair_mm=.40,affine=True,normal_fair=True,medial_mm=3.2)
        assemble(native,bind,S,T,fit,tex,eye,a.out,shadow,aperture,appearance=True,audit=True)
        render(native,S,T,fit,tex,eye,baseline_dir,label='baseline')
        comparison_evidence(baseline_dir,a.out)
        return
    if a.assemble_shadow and a.assemble_aperture:
        assemble(native,bind,S,T,fit,tex,eye,a.out,a.assemble_shadow,a.assemble_aperture,a.appearance,a.audit)
        return
    if a.nostril_only:
        final,report=nostril_refinement(native,bind,S,T,fit,a.out,a.major,a.minor,a.nostril_blend,a.max_fair_mm,a.collar_mm,a.distributed_aperture,a.rim_fair_mm,a.affine_aperture,a.normal_fair,a.medial_mm)
        if not a.no_render:render(final,S,T,fit,tex,eye,a.out,label='candidate')
        return
    if not a.diagnose_only:
        final,report=geometric_refinement(native,bind,S,T,fit,a.out,a.fair_strength,a.max_fair_mm,a.depth_only,a.lower_y,a.mls_mm,a.upper_y)
        if not a.no_render:
            render(final,S,T,fit,tex,eye,a.out,label='candidate')
        return
    if not a.no_render:
        render(native, S, T, fit, tex, eye, a.out)
    (a.out/'input-check.json').write_text(json.dumps({
        'native_sha256':sha(BASE/'fitted-vertices.bin'),
        'bind_sha256':sha(BASE/'fitted-displacement.bin'),
        'atlas_sha256':sha(BASE/'skin-reference-v16.png'),
        'no_geometry_edits':True,
        'no_texture_edits':True,
        'surface':'actual S2 welded positions and area-weighted normals',
        'cavity_lighting_runtime':'Skin material 0 does not use mouth material 1/2/3 intensity multiplier.',
    }, indent=2)+'\n')


if __name__ == '__main__':
    main()
