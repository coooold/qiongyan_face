#!/usr/bin/env python3
"""Remove projected duplicate nostril edges using the actual nasal surface.

The v10 geometry, UV topology, fitted cameras and expression binding are frozen.
An intrinsic exterior collar replaces the false photo-painted opening, while
hemisphere visibility of the real cavity controls its continuous interior tone.
No screen-space patches or per-camera textures are introduced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, binary_erosion
from scipy.sparse import coo_matrix, diags, load_npz
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve

from bake_reference_texture import foreground
from complete_nostril_appearance_v8 import interior_distance
from diagnose_nose_v8 import normals, shader, montage
from fit_profile_lips import project
from raster_backend import RasterBackend
from reproject_local_appearance_v8 import smooth5

ROOT = Path(__file__).resolve().parents[1]
BASE_ATLAS_SHA = 'e5c03ad5d46b12cf83e8ccd35c97a774d2fdeffe3c600a7a2f7a57f74be7cc83'
BASE_NATIVE_SHA = '874528a5e20bfef64cc71aad7b05c2d1c8e6de6e761f4e6c9b8ea183684b338c'
PLANE_X = -.0003175994788762182


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sample(atlas, uv):
    size = len(atlas)
    return np.column_stack([map_coordinates(atlas[:, :, k].astype(float),
        [(1-uv[:, 1])*(size-1), uv[:, 0]*(size-1)], order=1, mode='nearest') for k in range(3)])


def camera(name, direction, size=480):
    z = np.asarray(direction, float); z /= np.linalg.norm(z)
    x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x); r = np.stack([x, y, z])
    target = np.array([PLANE_X, .260, .132]); q = r@target
    scale = size/.052
    return dict(name=name, R=r.tolist(), scale=scale, tx=size/2-q[0]*scale,
                ty=size/2+q[1]*scale, size=size)


def laplacian(edges, positions, ids, scale_mm):
    chosen = np.zeros(len(positions), bool); chosen[ids] = True
    edges = edges[np.any(chosen[edges], axis=1)]
    index = np.full(len(positions), -1, np.int32); index[ids] = np.arange(len(ids))
    lengths = np.linalg.norm(positions[edges[:, 0]]-positions[edges[:, 1]], axis=1)
    weight = (2/3)*(scale_mm*.001/2)**2/np.maximum(lengths**2, (.025e-3)**2)
    degree = np.zeros(len(ids)); rows = []; cols = []; values = []; boundary=[]
    for start, end in [(edges[:, 0], edges[:, 1]), (edges[:, 1], edges[:, 0])]:
        active = chosen[start]; start = start[active]; end = end[active]; w = weight[active]
        ii = index[start]; internal = chosen[end]
        np.add.at(degree, ii, w)
        rows.extend(ii[internal]); cols.extend(index[end[internal]]); values.extend(-w[internal])
        boundary.append((ii[~internal], end[~internal], w[~internal]))
    L = coo_matrix((values, (rows, cols)), shape=(len(ids), len(ids))).tocsr()+diags(degree)
    return L, boundary


def hemispheric_visibility(v, faces, n, ids, backend, samples=160):
    """Orthographic visibility quadrature of the full real head, cosine weighted.

    Raster visibility is deterministic and symmetric. The 80 micrometre bias
    prevents self-shadow acne; 1024 samples across the 60mm nasal region keep
    visibility independent of browser texture filtering or triangle sorting.
    """
    total = np.zeros(len(ids)); seen = np.zeros(len(ids)); size=1024
    target=np.array([PLANE_X, .260, .130]); scale=size/.060
    for k in range(samples):
        zz=1-2*(k+.5)/samples; phi=k*np.pi*(3-np.sqrt(5))
        direction=np.array([np.sqrt(1-zz*zz)*np.cos(phi), zz, np.sqrt(1-zz*zz)*np.sin(phi)])
        weight=np.maximum(n[ids]@direction, 0)
        if weight.max()<1e-8: continue
        x=np.cross([0, 1, 0],direction); x/=np.linalg.norm(x); y=np.cross(direction,x)
        R=np.stack([x,y,direction]); q=(v-target)@R.T
        pp=np.c_[q[:,0]*scale+size/2, -q[:,1]*scale+size/2, q[:,2]]
        depth=backend.depth(pp, faces, size)
        at=pp[ids]; xy=at[:,:2]
        visible=map_coordinates(depth,[xy[:,1],xy[:,0]],order=1,mode='nearest')
        # A soft 0.06..0.14mm depth transition avoids a binary sample contour.
        exposure=1-smooth5((visible-at[:,2]-.00006)/.00008)
        seen+=weight*exposure; total+=weight
    return seen/np.maximum(total,1e-12)


def render_report(v, top, before, after, fit, out, backend, fraction, collar):
    faces=top['render_to_vertex'][top['render_triangles']];uv=top['render_uv'];uf=top['render_triangles'];mat=top['render_triangle_material']
    ns=normals(v,top['triangles']);eye=np.asarray(Image.open(ROOT/'dist/assets/eye-reference-v4.png').convert('RGB'))
    fixed=[camera('front',[0,0,1]),camera('under-40',[0,-.65,.76]),camera('under-60',[0,-.866,.5]),
           camera('under-left',[-.5,-.6,.6245]),camera('under-right',[.5,-.6,.6245]),camera('profile',[1,0,0])]
    ims=[]; labels=[]; records=[]
    for c in fixed:
        pp=project(v,c);size=c['size']
        prior,_,_=backend.render(pp,faces,uv,uf,mat,before,eye,size)
        cand,_,_=backend.render(pp,faces,uv,uf,mat,after,eye,size)
        clay,_,_=shader(pp,faces,ns,c['R'],size,backend,'balanced')
        hitp=pp.copy(); hitp[:,:2]+=.5
        _,hit,bary=backend.hits(hitp,faces,size);valid=hit>=0
        interior=np.zeros((size,size));extdist=np.full((size,size),1.)
        interior[valid]=np.sum(fraction[faces[hit[valid]]]*bary[valid],axis=1)
        extdist[valid]=np.sum(collar[faces[hit[valid]]]*bary[valid],axis=1)
        dark0=prior.mean(2)<110;dark1=cand.mean(2)<110
        band=valid&(interior<.02)&(extdist<.006)
        records.append(dict(name=c['name'],exterior_dark_before=int((dark0&band).sum()),exterior_dark_after=int((dark1&band).sum()),
                            cavity_hit_pixels=int((interior>=.5).sum()),geometry_identical=True))
        for im,label in [(prior,'v10 texture'),(cand,'candidate'),(np.asarray(clay),'unchanged geometry')]:
            ims.append(Image.fromarray(im));labels.append(c['name']+' / '+label)
        Image.fromarray(cand).save(out/f"after-{c['name']}.png")
    montage(ims,labels,3,380).save(out/'nostril-multiview-before-after.png')
    ref=np.asarray(Image.open(ROOT/'scripts/data/v10/reference/effective/reference-symmetric-v10.png').convert('RGB'))
    ims=[];labels=[];metrics=[]
    for vi, name, box in [(0,'front',(244,240,312,314)),(1,'left-front',(145,245,210,315)),(2,'left-profile',(64,231,120,312))]:
        pp=project(v,fit['cameras'][vi]);a,_,mb=backend.render(pp,faces,uv,uf,mat,before,eye,512);b,_,ma=backend.render(pp,faces,uv,uf,mat,after,eye,512)
        source=ref[vi//3*512:(vi//3+1)*512,vi%3*512:(vi%3+1)*512];x0,y0,x1,y1=box;sl=np.s_[y0:y1,x0:x1]
        mask=binary_erosion(foreground(source[sl]),iterations=2)&(mb[sl]==0)&(ma[sl]==0)
        metrics.append(dict(view=vi,roi_xyxy=box,pixels=int(mask.sum()),
            before_rmse_255=float(np.sqrt(np.mean((a[sl].astype(float)[mask]-source[sl].astype(float)[mask])**2))),
            after_rmse_255=float(np.sqrt(np.mean((b[sl].astype(float)[mask]-source[sl].astype(float)[mask])**2)))))
        for im,label in [(source[sl],'source'),(a[sl],'v10'),(b[sl],'candidate')]:
            ims.append(Image.fromarray(im));labels.append(name+' / '+label)
    montage(ims,labels,3,360).save(out/'nostril-source-before-after.png')
    return fixed,records,metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--diagnose-only',action='store_true')
    p.add_argument('--collar-mm',type=float,default=10.)
    p.add_argument('--full-collar-mm',type=float,default=7.)
    p.add_argument('--ao-strength',type=float,default=.55)
    p.add_argument('--ao-samples',type=int,default=160)
    p.add_argument('--cavity-start-mm',type=float,default=.30)
    p.add_argument('--interior-retention',type=float,default=.7)
    p.add_argument('--exterior-ao-strength',type=float,default=.10)
    a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    if not a.diagnose_only and (a.collar_mm<7 or a.full_collar_mm>=a.collar_mm):
        raise ValueError('Residual collar must contain the fixed 7mm core and have a positive fade width')
    atlaspath=ROOT/'scripts/data/v10/appearance/final/skin-reference-v10.png';nativepath=ROOT/'scripts/data/v10/integration/final/fitted-vertices.bin'
    if sha(atlaspath)!=BASE_ATLAS_SHA or sha(nativepath)!=BASE_NATIVE_SHA:raise ValueError('Frozen v10 input changed')
    native=np.fromfile(nativepath,'<f4').reshape(-1,3);S=load_npz(ROOT/'.work/refine-v2/subdivision/stencil_l2.npz');T=np.load(ROOT/'.work/refine-v2/subdivision/topology_l2.npz')
    model=np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz');support=np.load(ROOT/'scripts/data/v10/nose/final/nose-support.npz')
    fit=json.loads((ROOT/'scripts/data/v10/integration/final/fitted.json').read_text());v=np.asarray(S@native,np.float32);pair=support['l2_pair']
    marker=np.zeros(len(native),bool);marker[support['inside_native']]=True
    fraction=np.asarray(S@marker.astype(float));distance=np.asarray(S@interior_distance(native,model['triangles'],marker))
    tri=T['triangles'];skintri=tri[np.all(T['component_id'][tri]==0,axis=1)]
    edges=np.unique(np.sort(np.concatenate([skintri[:,[0,1]],skintri[:,[1,2]],skintri[:,[2,0]]]),axis=1),axis=0)
    length=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1)
    graph=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(v),len(v))).tocsr()
    collar=dijkstra(graph,directed=False,indices=np.flatnonzero(fraction>=.5),min_only=True,limit=.013)
    collar[~np.isfinite(collar)]=.020
    before=np.asarray(Image.open(atlaspath).convert('RGB'));backend=RasterBackend()
    if a.diagnose_only:
        cs,records,metrics=render_report(v,T,before,before,fit,out,backend,fraction,collar)
        (out/'diagnosis.json').write_text(json.dumps(dict(cameras=cs,views=records,source_metrics=metrics),indent=2)+'\n');return
    uv=T['render_uv'];rtv=T['render_to_vertex'];uf=T['render_triangles'];faces=rtv[uf];mat=T['render_triangle_material']
    prior=np.zeros((len(v),3));count=np.zeros(len(v));rgb=sample(before,uv)
    np.add.at(prior,rtv,rgb);np.add.at(count,rtv,1);prior/=np.maximum(count[:,None],1)
    # Include the full continuous protection collar. Truncating it at weight
    # .99 leaves a visible triangular patch where the nasal skin joins the
    # philtrum; the alpha below approaches zero smoothly at the actual fixed
    # lip/eyelid boundary instead.
    domain=(collar<a.collar_mm*.001)&(support['weight_l2']>1e-10)&(T['component_id']==0)
    domain &= domain[pair]
    ids=np.flatnonzero(domain);ns=normals(v,tri)
    ns=normals(v,tri)
    ao_cache=ROOT/'.work/v11/nose/ambient-visibility.npz';ao_cache.parent.mkdir(parents=True,exist_ok=True)
    if ao_cache.exists():
        cached=np.load(ao_cache)
        if np.array_equal(cached['ids'],ids) and int(cached['samples'])==a.ao_samples:ao=cached['visibility']
        else:ao=None
    else:ao=None
    if ao is None:
        print('Computing true-cavity hemisphere visibility',len(ids),'vertices',a.ao_samples,'directions',flush=True)
        ao=hemispheric_visibility(v,faces,ns,ids,backend,a.ao_samples)
        np.savez_compressed(ao_cache,ids=ids,visibility=ao,samples=np.array(a.ao_samples))
    # Keep the accepted compact vestibule completion, then extend only its
    # color *residual* to a smooth zero boundary. Re-solving the absolute
    # color on a wide collar would flatten valid alar appearance.
    core=(collar<.007)&(support['weight_l2']>.99)&(T['component_id']==0)
    core &= core[pair]; core_ids=np.flatnonzero(core)
    index=np.full(len(v),-1,np.int32);index[ids]=np.arange(len(ids));ci=index[core_ids]
    Lcore,cb=laplacian(edges,v,core_ids,2.8);crhs=np.zeros((len(core_ids),3))
    for ii,jj,w in cb:np.add.at(crhs,ii,w[:,None]*prior[jj])
    core_skin=np.column_stack([spsolve(Lcore+diags(np.full(len(core_ids),.0001)),crhs[:,k]+.0001*prior[core_ids,k])for k in range(3)])
    Lvis,_=laplacian(edges,v,core_ids,.8)
    cv=np.clip(spsolve(diags(np.ones(len(core_ids)))+Lvis,ao[ci]),0,1)
    interior=smooth5(fraction[core_ids])*smooth5((distance[core_ids]*1000-a.cavity_start_mm)/1.4)
    factor=1-(a.ao_strength*interior+a.exterior_ao_strength*(1-interior))*(1-cv)
    cavity_prior=np.column_stack([spsolve(diags(np.ones(len(core_ids)))+Lvis,prior[core_ids,k])for k in range(3)])
    keep=a.interior_retention*smooth5(fraction[core_ids])*smooth5(distance[core_ids]*1000/1.5)
    core_target=core_skin*factor[:,None]*(1-keep[:,None])+cavity_prior*keep[:,None]
    core_alpha=(1-smooth5((collar[core_ids]*1000-4.5)/2.5))*smooth5(support['weight_l2'][core_ids])
    target_delta=np.zeros((len(ids),3));target_delta[ci]=(core_target-prior[core_ids])*core_alpha[:,None]
    precision=np.full(len(ids),.05);precision[ci]+=20*smooth5(core_alpha)
    Lres,_=laplacian(edges,v,ids,1.2)
    solved_delta=np.column_stack([spsolve(diags(precision)+Lres,precision*target_delta[:,k])for k in range(3)])
    solved=prior[ids]+solved_delta
    vis=ao
    field=prior.copy();field[ids]=solved
    # Exact intrinsic pairing. The color source is averaged to avoid imposing
    # a directional photo shadow on either side of an unobserved cavity.
    field[ids]=.5*(field[ids]+field[pair[ids]])
    alpha=np.zeros(len(v));alpha[ids]=1-smooth5((collar[ids]*1000-a.full_collar_mm)/(a.collar_mm-a.full_collar_mm))
    alpha[ids]*=smooth5(support['weight_l2'][ids])
    alpha[ids]=np.minimum(alpha[ids],alpha[pair[ids]])
    selected=(mat==0)&np.any(alpha[faces]>0,axis=1)
    pm,cm,valid=backend.uv_surface(v,field,faces[selected],uv,uf[selected],len(before))
    yy,xx=np.nonzero(valid);target=cm[yy,xx].copy();del pm,cm
    pm,attr,_=backend.uv_surface(v,np.c_[alpha,alpha,alpha],faces[selected],uv,uf[selected],len(before))
    blend=attr[yy,xx,0].copy();del pm,attr
    after=before.copy();after[yy,xx]=np.rint(np.clip(before[yy,xx]*(1-blend[:,None])+target*blend[:,None],0,255)).astype(np.uint8)
    changed=np.any(after!=before,axis=2);domainmap=np.zeros(changed.shape,bool);domainmap[yy,xx]=blend>0
    if np.any(changed&~domainmap):raise AssertionError('Edit outside declared collar')
    path=out/'skin-reference-v11.png';Image.fromarray(after).save(path,optimize=True)
    np.savez_compressed(out/'color-support.npz',rows=yy.astype(np.int16),cols=xx.astype(np.int16),alpha=blend.astype(np.float32),
                        baseline_atlas_sha256=np.array(BASE_ATLAS_SHA),baseline_native_sha256=np.array(BASE_NATIVE_SHA))
    np.savez_compressed(out/'nostril-color-field-v11.npz',l2_ids=ids,solved_rgb=field[ids],alpha=alpha[ids],ambient_visibility=vis,
        prior_rgb=prior[ids],inside_fraction=fraction[ids],inside_distance_m=distance[ids],collar_distance_m=collar[ids],
        changed_rows=np.where(changed)[0].astype(np.int16),changed_cols=np.where(changed)[1].astype(np.int16),
        changed_rgb=after[changed],base_atlas_sha256=np.array(BASE_ATLAS_SHA),base_native_sha256=np.array(BASE_NATIVE_SHA))
    cs,records,metrics=render_report(v,T,before,after,fit,out,backend,fraction,collar)
    protected=np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    protection={}
    for name in ['lip_surface_l2','oral_surface_l2','ear_surface_l2','eyelid_surface_l2','non_skin_surface_l2']:
        protection[name]=dict(vertices=int(len(protected[name])),max_color_field_alpha=float(alpha[protected[name]].max()),geometry_changed=False)
        if alpha[protected[name]].max()>0:raise AssertionError('Protected surface entered nose color field: '+name)
        mark=np.zeros(len(v),bool);mark[protected[name]]=True
        held=(mat==0)&np.all(mark[faces],axis=1)
        mask=backend.uv_mask(uv,uf[held],len(before))
        protection[name]['changed_protected_skin_texels']=int((changed&mask).sum())
        if np.any(changed&mask):raise AssertionError('Protected UV region changed: '+name)
    actual=np.zeros((len(v),3));np.add.at(actual,rtv,sample(after,uv));actual/=np.maximum(count[:,None],1)
    full=np.flatnonzero((alpha>.99999)&(alpha[pair]>.99999))
    mirror_error=np.linalg.norm(actual[full]-actual[pair[full]],axis=1)
    local_edges=edges[np.any((alpha>.01)[edges],axis=1)]
    variation={}
    for name,values in [('before',prior),('after',actual)]:
        jumps=np.linalg.norm(values[local_edges[:,0]]-values[local_edges[:,1]],axis=1)
        variation[name]=dict(edges=int(len(jumps)),rgb_vector_p95=float(np.percentile(jumps,95)),rgb_vector_max=float(jumps.max()))
    report=dict(method=__doc__,version=11,input_atlas_sha256=BASE_ATLAS_SHA,output_atlas_sha256=sha(path),
        input_native_sha256=BASE_NATIVE_SHA,geometry_changed=False,cameras_changed=False,parameters={k:v for k,v in vars(a).items() if k!='out'},
        continuous_residual=dict(core_collar_mm=7.,core_full_weight_collar_mm=4.5,residual_smoothing_scale_mm=1.2,core_precision=20.,tail_zero_precision=.05),
        diagnosed_cause='Photo dark opening projected onto exterior skin above the actual cavity, creating a second apparent nostril edge in underside views.',
        repair='The compact 7mm vestibule/rim completion removes the false aperture. Its color residual is extended on the actual welded surface to a smooth zero boundary, retaining surrounding low-frequency alar texture. True-cavity hemisphere visibility and retained prior preserve interior variation.',
        l2_color_vertices=int(len(ids)),changed_texels=int(changed.sum()),changed_outside_declared_domain=int((changed&~domainmap).sum()),
        mirror_color_max_rgb=float(np.max(abs(field[ids]-field[pair[ids]]))),geometry_exactly_unchanged=True,
        actual_atlas_mirror_core=dict(vertices=int(len(full)),rgb_vector_rms=float(np.sqrt(np.mean(mirror_error**2))),rgb_vector_p95=float(np.percentile(mirror_error,95)),rgb_vector_max=float(mirror_error.max())),
        local_surface_edge_rgb_variation=variation,
        protection=protection,cameras=cs,views=records,source_rgb_metrics=metrics,
        limits=['Below-nose photography is unavailable; unseen interior tone is a geometry-conditioned completion rather than a newly observed photograph.',
                'Fixed source photograph residuals are reported even if clearing a misprojected dark stroke increases them.'])
    (out/'nostril-ghost-report-v11.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k]for k in ['output_atlas_sha256','l2_color_vertices','changed_texels','mirror_color_max_rgb','views','source_rgb_metrics']},indent=2),flush=True)


if __name__=='__main__':main()
