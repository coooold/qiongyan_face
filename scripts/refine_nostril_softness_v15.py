#!/usr/bin/env python3
"""Bounded, paired nostril entrance refinement on the immutable v14 mesh.

The native surface is edited once for all views.  The full nasal/labial
silhouette support, complete mouth rings, nasal tip/dorsum, and deep cavity
anchors are frozen.  A compact C2 collar shapes and fairs the real entrance;
neither texture darkness nor a view-dependent deformation defines the hole.
"""
from pathlib import Path
import argparse, hashlib, json, struct, subprocess
import numpy as np
from scipy.sparse import coo_matrix, diags, eye, load_npz
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from PIL import Image

from diagnose_nose_v8 import normals, shader, montage
from raster_backend import RasterBackend
from refine_nose_lips_v14 import RowContour, metrics as contour_metrics, GROUPS
from mirror_jaw_surface_v7 import mirror_map, c2

ROOT=Path(__file__).resolve().parents[1]
SUB=ROOT/'.work/refine-v2/subdivision'
PLANE=-0.0003175994788762182
REFLECT=np.array([-1.,1.,1.])


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def graph_data(base, model):
    ns=int((model['component_id']==0).sum())
    q=model['quads'];q=q[np.all(q<ns,axis=1)]
    edges=np.unique(np.sort(np.concatenate([q[:,[0,1]],q[:,[1,2]],q[:,[2,3]],q[:,[3,0]]]),axis=1),axis=0)
    length=np.linalg.norm(base[edges[:,0]]-base[edges[:,1]],axis=1)
    ij=(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])
    A=coo_matrix((np.ones(len(edges)*2),ij),shape=(ns,ns)).tocsr()
    G=coo_matrix((np.r_[length,length],ij),shape=(ns,ns)).tocsr()
    L=eye(ns,format='csr')-diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A
    return ns,edges,G,L


def project(v,c):
    q=v@np.asarray(c['R']).T
    return np.c_[q[:,0]*c['scale']+c['tx'],-q[:,1]*c['scale']+c['ty'],q[:,2]]


def cameras(fit,size=600):
    fixed=[]
    for name,d in [('front',[0,0,1]),('under30',[0,-.5,.8660254]),('under60',[0,-.8660254,.5]),('underleft',[.65,-.45,.613]),('underright',[-.65,-.45,.613]),('side',[1,0,0])]:
        z=np.array(d,float);z/=np.linalg.norm(z);x=np.cross([0,1,0],z);x/=np.linalg.norm(x);y=np.cross(z,x)
        R=np.stack([x,y,z]);q=R@np.array([PLANE,.260,.132]);sc=size/.052
        fixed.append({'name':name,'R':R.tolist(),'scale':sc,'tx':size/2-q[0]*sc,'ty':size/2+q[1]*sc})
    photos=[]
    for vi,box in [(0,(245,245,312,310)),(1,(145,245,210,310)),(2,(65,250,130,315)),(4,(382,250,447,315)),(5,(302,245,367,310))]:
        c=dict(fit['cameras'][vi]);x,y,xx,yy=box;s=size/(xx-x)
        c.update(name='photo'+str(vi),view=vi,box=box,scale=c['scale']*s,tx=(c['tx']-x)*s,ty=(c['ty']-y)*s)
        photos.append(c)
    return fixed,photos


def render_all(base, final, Ss, tops, fit, baseline, out, inside):
    top=tops[2];S=Ss[2];faces=top['render_to_vertex'][top['render_triangles']]
    tex=np.asarray(Image.open(baseline/'skin-reference-v13.png').convert('RGB'))
    eye_tex=np.asarray(Image.open(baseline/'eye-reference-v14.png').convert('RGB'))
    fixed,photos=cameras(fit);size=600;backend=RasterBackend();renders={};vis=[]
    marker=np.zeros(len(base));marker[inside]=1;inner=(S@marker)[faces].mean(1)>.5
    for label,native in [('before',base),('after',final)]:
        v=S@native;n=normals(v,top['triangles']);stage=out/label;stage.mkdir(exist_ok=True)
        for c in fixed+photos:
            p=project(v,c);clay,hit,bary=shader(p,faces,n,c['R'],size,backend,'balanced')
            skin,*_=backend.render(p,faces,top['render_uv'],top['render_triangles'],top['render_triangle_material'],tex,eye_tex,size)
            skin=Image.fromarray(skin)
            for mode,im in [('clay',clay),('skin',skin)]:im.save(stage/(c['name']+'-'+mode+'.png'));renders[label,c['name'],mode]=im
            mask=np.zeros((size,size),bool);ok=hit>=0;mask[ok]=inner[hit[ok]];yy,xx=np.where(mask)
            vis.append({'stage':label,'view':c['name'],'actual_interior_area_mm2':float(mask.sum()/c['scale']**2*1e6),'vertical_span_mm':float((yy.max()-yy.min()+1)/c['scale']*1000) if len(yy) else 0.})
    for mode in ['clay','skin']:
        ims=[];labels=[]
        for c in fixed:
            for label in ['before','after']:ims.append(renders[label,c['name'],mode]);labels.append(c['name']+' '+label+' '+mode)
        montage(ims,labels,4,380).save(out/('nostril-'+mode+'-comparison-v15.jpg'),quality=94)
    ref=Image.open(ROOT/'dist/assets/reference.png').convert('RGB');ims=[];labels=[]
    for c in photos[:3]:
        vi=c['view'];r,col=divmod(vi,3);im=ref.crop((col*512,r*512,(col+1)*512,(r+1)*512)).crop(c['box'])
        ims.append(im);labels.append(c['name']+' source')
        for label,mode in [('before','skin'),('after','skin'),('after','clay')]:ims.append(renders[label,c['name'],mode]);labels.append(c['name']+' '+label+' '+mode)
    montage(ims,labels,4,360).save(out/'nostril-photo-comparison-v15.jpg',quality=95)
    (out/'diagnostic-cameras.json').write_text(json.dumps({'size':size,'fixed':fixed,'photos':photos},indent=2)+'\n')
    return vis


def contacts(v,top,out):
    tri=top['triangles'];fid=np.flatnonzero(np.all(top['component_id'][tri]==0,axis=1));tri=tri[fid]
    records=np.empty(len(tri),dtype=[('indices','<u4',(3,)),('id','<u4'),('affected','u1')]);records['indices']=tri;records['id']=fid;records['affected']=1
    inp=out.with_suffix('.bin')
    with inp.open('wb') as f:f.write(struct.pack('<II',len(v),len(tri)));np.asarray(v,'<f8').tofile(f);records.tofile(f)
    subprocess.run([str(ROOT/'.work/refine-v8/triangle-intersections-v8'),str(inp),str(out)],check=True,capture_output=True,text=True)
    inp.unlink();return json.loads(out.read_text())


def refine_appearance(final,S,top,baseline,out,inside,fit):
    """Geometry-conditioned recess shading with a zero exterior boundary.

    Full genuine intranasal cups receive cosine-weighted hemisphere
    visibility. The 3 mm external collar remains compact and continuous;
    no dark aperture is painted onto unrelated external nasal skin.
    """
    from refine_nostril_ghost_v11 import laplacian, sample, hemispheric_visibility
    v=S@final;tri=top['triangles'];skintri=tri[np.all(top['component_id'][tri]==0,axis=1)]
    edges=np.unique(np.sort(np.concatenate([skintri[:,[0,1]],skintri[:,[1,2]],skintri[:,[2,0]]]),axis=1),axis=0)
    lengths=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1)
    G=coo_matrix((np.r_[lengths,lengths],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(v),len(v))).tocsr()
    native_marker=np.zeros(len(final));native_marker[inside]=1.;fraction=S@native_marker
    crosses=(fraction[edges[:,0]]>=.5)!=(fraction[edges[:,1]]>=.5)
    boundary=np.unique(edges[crosses]);rd=dijkstra(G,directed=False,indices=boundary,min_only=True,limit=.02)
    old=np.load(ROOT/'scripts/data/v10/nose/final/nose-support.npz');pair=old['l2_pair'];protection=old['weight_l2']
    interior=fraction>=.5
    alpha=np.maximum(c2((.003-rd)/.0024),interior.astype(float))*c2(protection)
    alpha[~np.isfinite(rd)]=0;alpha=np.minimum(alpha,alpha[pair])
    ids=np.flatnonzero(alpha>0);rtv=top['render_to_vertex'];uv=top['render_uv'];uf=top['render_triangles'];faces=rtv[uf];mat=top['render_triangle_material']
    before=np.asarray(Image.open(baseline/'skin-reference-v13.png').convert('RGB'))
    rgb=sample(before,uv);prior=np.zeros((len(v),3));counts=np.zeros(len(v));np.add.at(prior,rtv,rgb);np.add.at(counts,rtv,1);prior/=np.maximum(counts[:,None],1)
    backend=RasterBackend();geometry_sha=sha(out/'fitted-vertices.bin')
    cache=ROOT/'.work/v15/nostril/ambient-visibility-final.npz';ao=None
    if cache.exists():
        cached=np.load(cache)
        if np.array_equal(cached['ids'],ids) and str(cached['geometry_sha256'])==geometry_sha and int(cached['samples'])==160:ao=cached['visibility']
    if ao is None:
        print('Computing current nasal cavity visibility',len(ids),'surface points, 160 directions',flush=True)
        ao=hemispheric_visibility(v,faces,normals(v,tri),ids,backend,160)
        np.savez_compressed(cache,ids=ids,visibility=ao,samples=np.array(160),geometry_sha256=np.array(geometry_sha))
    # Extend surrounding real skin color through the connected cavity.
    # The old pale inner polygon is not retained as a false albedo anchor.
    L,bound=laplacian(edges,v,ids,1.35);rhs=np.zeros((len(ids),3))
    for ii,jj,w in bound:np.add.at(rhs,ii,w[:,None]*prior[jj])
    skin=spsolve(L+diags(np.full(len(ids),.0001)),rhs+.0001*prior[ids])
    # Smooth only the visibility samples on the welded surface. Boundary
    # visibility tends to open sky; the external color alpha tends to zero.
    Lv,bv=laplacian(edges,v,ids,.7);vrhs=ao.copy()
    for ii,jj,w in bv:np.add.at(vrhs,ii,w)
    vis=np.clip(spsolve(eye(len(ids))+Lv,vrhs),0,1)
    vf=np.ones(len(v));vf[ids]=vis;vf[ids]=.5*(vf[ids]+vf[pair[ids]]);vis=vf[ids]
    # Use one continuous visibility response on both sides of the rim.
    # Switching a strong interior AO term off at a semantic region boundary
    # creates precisely the flat cutout this pass removes. An open exterior
    # naturally has high visibility, while the real alar crease and recessed
    # wall shade according to their actual geometric exposure.
    # Keep the source's warm soft recess range instead of turning the
    # opening into a black graphic silhouette. The small chromatic term
    # follows the same continuous visibility and never defines an aperture.
    factor=.40+.60*vis
    warm=np.column_stack([np.ones(len(ids)),1-.07*(1-vis),1-.09*(1-vis)])
    target_color=skin*factor[:,None]*warm
    # A small intrinsic residual solve removes sample/UV cell contours
    # without washing the cavity back to a uniform light-filled polygon.
    target_residual=target_color-prior[ids]
    Lr,_=laplacian(edges,v,ids,.45)
    solved_delta=spsolve(eye(len(ids))+Lr,target_residual)
    field=prior.copy();field[ids]=prior[ids]+solved_delta;field[ids]=.5*(field[ids]+field[pair[ids]])
    selected=(mat==0)&np.any(alpha[faces]>0,axis=1)
    _,cm,valid=backend.uv_surface(v,field,faces[selected],uv,uf[selected],len(before));yy,xx=np.nonzero(valid);target=cm[yy,xx].copy();del cm
    _,am,_=backend.uv_surface(v,np.c_[alpha,alpha,alpha],faces[selected],uv,uf[selected],len(before));blend=am[yy,xx,0].copy();del am
    after=before.copy();after[yy,xx]=np.rint(np.clip(before[yy,xx]*(1-blend[:,None])+target*blend[:,None],0,255)).astype(np.uint8)
    changed=np.any(after!=before,axis=2);allowed=np.zeros(changed.shape,bool);allowed[yy,xx]=blend>0
    assert not np.any(changed&~allowed)
    path=out/'skin-reference-nostril-v15.png';Image.fromarray(after).save(path,optimize=True)
    np.savez_compressed(out/'nostril-appearance-support-v15.npz',rows=yy.astype(np.int16),cols=xx.astype(np.int16),alpha=blend.astype(np.float32),candidate_rgb=after[yy,xx],l2_ids=ids,l2_alpha=alpha[ids],l2_target_rgb=field[ids],l2_rim_distance_m=rd[ids],l2_inside_fraction=fraction[ids],l2_hemisphere_visibility=vis,l2_ambient_factor=factor,baseline_atlas_sha256=np.array(sha(baseline/'skin-reference-v13.png')),geometry_sha256=np.array(geometry_sha))
    protected=np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz');checks={}
    for key in ['lip_surface_l2','oral_surface_l2','ear_surface_l2','eyelid_surface_l2','non_skin_surface_l2']:
        assert np.max(alpha[protected[key]])==0
        mk=np.zeros(len(v),bool);mk[protected[key]]=True;ft=(mat==0)&np.all(mk[faces],axis=1)
        pm=backend.uv_mask(uv,uf[ft],len(before));checks[key]={'surface_alpha_max':0.,'changed_protected_texels':int(np.count_nonzero(changed&pm))};assert checks[key]['changed_protected_texels']==0
    actual=np.zeros_like(prior);np.add.at(actual,rtv,sample(after,uv));actual/=np.maximum(counts[:,None],1)
    ee=edges[np.all((alpha>.5)[edges],axis=1)];variation={}
    for name,arr in [('before',prior),('after',actual)]:
        jump=np.linalg.norm(arr[ee[:,0]]-arr[ee[:,1]],axis=1);variation[name]={'edge_count':len(jump),'p95_rgb_vector_step':float(np.percentile(jump,95)),'max_rgb_vector_step':float(jump.max()),'mean_rgb_vector_step':float(jump.mean())}
    ims=[];labels=[];fixed,photos=cameras(fit);eye_tex=np.asarray(Image.open(baseline/'eye-reference-v14.png').convert('RGB'))
    for c in [fixed[3],fixed[4],fixed[5],photos[0],photos[1],photos[2],fixed[1],fixed[2]]:
        for label,tex in [('old color',before),('actual cavity visibility',after)]:
            im,*_=backend.render(project(v,c),faces,uv,uf,mat,tex,eye_tex,600);ims.append(Image.fromarray(im));labels.append(c['name']+' '+label)
    montage(ims,labels,4,380).save(out/'nostril-appearance-comparison-v15.jpg',quality=94)
    source=Image.open(ROOT/'dist/assets/reference.png').convert('RGB');ims=[];labels=[];ns=normals(v,tri)
    for c in photos[:3]:
        r,col=divmod(c['view'],3);ims.append(source.crop((col*512,r*512,(col+1)*512,(r+1)*512)).crop(c['box']));labels.append(c['name']+' source')
        for label,tex in [('old color',before),('final cavity visibility',after)]:
            im,*_=backend.render(project(v,c),faces,uv,uf,mat,tex,eye_tex,600);ims.append(Image.fromarray(im));labels.append(c['name']+' '+label)
        clay,*_=shader(project(v,c),faces,ns,c['R'],600,backend,'balanced');ims.append(clay);labels.append(c['name']+' frozen geometry')
    montage(ims,labels,4,360).save(out/'nostril-source-appearance-comparison-v15.jpg',quality=95)
    report={'method':'Current-surface cosine-weighted 160-direction hemisphere visibility on the genuine intranasal cups; boundary-constrained skin-color extension replaces the old pale internal polygon. Geometry-dependent recess tone passes continuously through the rim to a compact C2 zero exterior boundary. No camera, lighting, normal or geometry changes in appearance stage.','geometry_sha256':geometry_sha,'baseline_atlas_sha256':sha(baseline/'skin-reference-v13.png'),'output_atlas_sha256':sha(path),'changed_texels':int(changed.sum()),'changed_outside_declared_domain':int(np.count_nonzero(changed&~allowed)),'surface_vertices':len(ids),'local_surface_color_variation':variation,'protection':checks,'field_mirror_max_rgb':float(np.max(np.abs(field[ids]-field[pair[ids]]))),'support':{'external_rim_distance_max_mm':float(rd[ids][~interior[ids]].max()*1000),'true_interior_rim_distance_max_mm':float(rd[ids][interior[ids]].max()*1000),'true_interior_surface_vertices':int(interior[ids].sum()),'bbox_mm':[list(v[ids].min(0)*1000),list(v[ids].max(0)*1000)],'rule':'fraction>=0.5 on the fixed true connected nasal cup, OR geodesic distance to its rim <3 mm; intersected with the paired protected nasal appearance domain.'},'visibility':{'hemisphere_samples':160,'smoothed_visibility_percentiles':np.percentile(vis,[0,10,50,90,100]).tolist(),'genuine_interior_visibility_percentiles':np.percentile(vis[interior[ids]],[0,10,50,90,100]).tolist(),'genuine_interior_color_percentiles':np.percentile(field[ids][interior[ids]],[0,10,50,90,100],axis=0).tolist(),'genuine_interior_ambient_factor_percentiles':np.percentile(factor[interior[ids]],[0,10,50,90,100]).tolist()},'limits':'Below-nose photography is unavailable; recess completion follows actual cavity visibility and surrounding photographic skin color. It does not add photographic evidence or change global scene lighting.'}
    report['visibility']['response']='brightness = 0.40 + 0.60 * cosine-weighted hemisphere visibility; continuous paired response across both true rim and interior'
    report['visibility']['warm_recess_chromatic_response']=[1,'1 - 0.07 * (1 - visibility)','1 - 0.09 * (1 - visibility)']
    report['visual_review']={'reviewed_views':['left and right underside','true side','fixed photo front','fixed photo left-front','fixed photo left-profile','under30','under60'],'result':'Removed the pale depth patch and the region-dependent color jump; actual cavity exposure gives a variable warm recess. The frozen geometric rear aperture outline remains visible, not hidden by a painted exterior aperture.'}
    (out/'nostril-appearance-v15.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=Path,default=ROOT/'scripts/data/v15/baseline-v14')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--fair-strength',type=float,default=6.)
    ap.add_argument('--aperture-compression',type=float,default=.38)
    ap.add_argument('--entrance-tilt-degrees',type=float,default=8.)
    ap.add_argument('--max-fair-mm',type=float,default=.6)
    ap.add_argument('--no-render',action='store_true');ap.add_argument('--audit',action='store_true')
    ap.add_argument('--appearance',action='store_true')
    args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    base=np.fromfile(args.baseline/'fitted-vertices.bin','<f4').reshape(-1,3).astype(float)
    bind=np.fromfile(args.baseline/'fitted-displacement.bin','<f4').reshape(-1,3).astype(float)
    assert sha(args.baseline/'fitted-vertices.bin')=='7f996ab33c0e2732458a7eb8bca8157b7241e428b3b7298eae5e252042baf57e'
    model=dict(np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz'));fit=json.loads((args.baseline/'fitted.json').read_text())
    Ss=[load_npz(SUB/f'stencil_l{k}.npz') for k in range(3)];tops=[dict(np.load(SUB/f'topology_l{k}.npz')) for k in range(3)]
    ns,edges,G,L=graph_data(base,model);n=len(base);pair=mirror_map(n)
    oldsupport=np.load(ROOT/'scripts/data/v10/nose/final/nose-support.npz');inside=oldsupport['inside_native']
    ft=model['triangles'][np.isin(model['triangles'],inside).all(1)]
    e,cnt=np.unique(np.sort(np.concatenate([ft[:,[0,1]],ft[:,[1,2]],ft[:,[2,0]]]),axis=1),axis=0,return_counts=True);rim=np.unique(e[cnt==1])
    rings=np.load(ROOT/'scripts/data/v13/fairing/lip-rings-final/mouth-ring-grid-v13.npz')['ring_grid']
    domains=np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    protected_s=np.unique(np.r_[domains['lip_surface_l2'],domains['oral_surface_l2'],domains['ear_surface_l2'],domains['eyelid_surface_l2'],domains['non_skin_surface_l2']])
    protected=np.unique(np.r_[Ss[2][protected_s].indices,rings.ravel(),np.flatnonzero(model['component_id']!=0)])
    # Protect the complete continuous anterior profile at quarter-pixel rows,
    # not merely tip landmarks or a small set of semantic endpoints.
    targets=json.loads((args.baseline/'profile-targets.json').read_text());view=next(v for v in targets['views'] if v['view']==2)
    groups=[g for g in view['segments'] if g['name'] in GROUPS]
    sampler=RowContour(Ss[2],tops[2],fit['cameras'][2])
    yy=np.concatenate([np.asarray(g['points'])[:,1] for g in groups]);rows=np.c_[np.zeros(len(np.arange(yy.min(),yy.max()+.25,.25))),np.arange(yy.min(),yy.max()+.25,.25)]
    records=sampler.sample(base,rows);profile_native=np.unique(np.concatenate([r['row'].indices for r in records]))
    apex=np.unique(Ss[2][np.unique(model['landmark_indices'][27:31])].indices)
    deepdist=dijkstra(G,directed=False,indices=[4785,10913],min_only=True);deep=np.flatnonzero(deepdist<.0027)
    protected=np.unique(np.r_[protected,profile_native,apex,deep]);protected=np.unique(np.r_[protected,pair[protected]])
    fromrim=dijkstra(G,directed=False,indices=rim,min_only=True)
    x=np.abs(base[:ns,0]-PLANE);y=base[:ns,1];z=base[:ns,2]
    allowed=(fromrim<.0055)&(x<.019)&(y>.2485)&(y<.272)&(z>.119)&(z<.142)
    allowed[protected[protected<ns]]=False
    fixed_dist=dijkstra(G,directed=False,indices=np.flatnonzero(~allowed),min_only=True)
    # Preserve the narrow medial septal strip as one unit: its tiny native
    # cells should not be independently pulled while the outer alar roll is
    # rounded.  The C2 rise starts outside 3.2 mm of the mirror plane.
    mask=np.zeros(n);mask[:ns]=c2((.0055-fromrim)/.0035)*c2(fixed_dist/.0023)*c2((x-.0032)/.0022)*c2((.272-y)/.006)*c2((y-.2485)/.0035)
    mask[protected]=0;mask=np.minimum(mask,mask[pair]);free=np.flatnonzero(mask>1e-7)
    mask[mask<=1e-7]=0
    # A common smooth aperture field on the visible rim; the deep wall and
    # anterior silhouette retain their v14 positions exactly.
    rimweight=np.zeros(n);rimweight[:ns]=c2((.0035-fromrim)/.0025)*c2((deepdist-.0027)/.003)*c2((x-.002)/.003)
    target=np.zeros_like(base);target[:,1]=-args.aperture_compression*(base[:,1]-.2568)*mask*rimweight
    # The photo's visible entrance recedes slightly downwards posteriorly;
    # rotate the local entrance around its anterior end, fading at both the
    # deep vestibule and the untouched exterior. This is a 3-D rim edit.
    target[:,1]+=np.tan(np.radians(args.entrance_tilt_degrees))*(base[:,2]-.136)*mask*rimweight
    A=L[:,free];K=(diags(1/np.maximum(mask[free],.025)**2)+1.8*(A.T@A)).tocsc()
    delta=np.zeros_like(base);delta[free]=spsolve(K,target[free]/np.maximum(mask[free,None],.025)**2)
    trial=base+delta
    # Constrained bi-Laplacian fairing rounds the entrance's hard folds.
    # Spatially varying fidelity and a separate displacement cap retain its
    # thickness and depth rather than flattening the cup.
    Kfair=(diags(1/np.maximum(mask[free],.025)**2)+args.fair_strength*(A.T@A)).tocsc()
    fair=spsolve(Kfair,-args.fair_strength*(A.T@(L@trial[:ns])))
    fair*=min(1.,args.max_fair_mm*.001/max(np.linalg.norm(fair,axis=1).max(),1e-20))
    delta[free]+=fair
    delta=.5*(delta+delta[pair]*REFLECT)
    delta[protected]=0;delta[mask==0]=0
    final=np.asarray(base+delta,'<f4')
    # Quantized positions preserve the same mirror plane to float32 accuracy.
    changed_pair=np.flatnonzero(np.any(delta[:6128]!=0,axis=1));final[changed_pair+6128]=np.asarray(final[changed_pair]*REFLECT+[2*PLANE,0,0],'<f4')
    delta=final.astype(float)-base
    final.tofile(out/'fitted-vertices.bin');np.asarray(bind+delta,'<f4').tofile(out/'fitted-displacement.bin');np.asarray(delta,'<f4').tofile(out/'native-delta.bin')
    changed=np.flatnonzero(np.any(delta!=0,axis=1))
    np.savez_compressed(out/'nostril-support-v15.npz',delta=delta,mask=mask,rim_native=rim,inside_native=inside,deep_native=deep,protected_native=protected,protected_surface_l2=protected_s,profile_native=profile_native,tip_dorsum_native=apex,mouth_rings=rings,changed_native=changed,native_pair=pair,plane_x_m=PLANE,rim_distance_m=fromrim,fair_delta=fair,free_native=free)
    before=contour_metrics(sampler,base,groups);after=contour_metrics(sampler,final,groups)
    guards={};audit={}
    for k,(S,top) in enumerate(zip(Ss,tops)):
        vb=S@base;va=S@final;t=top['triangles'];affected=np.any(np.linalg.norm(S@delta,axis=1)[t]>1e-12,axis=1);t=t[affected]
        fn=np.cross(vb[t[:,1]]-vb[t[:,0]],vb[t[:,2]]-vb[t[:,0]]);nn=np.cross(va[t[:,1]]-va[t[:,0]],va[t[:,2]]-va[t[:,0]])
        signed=np.sum(nn*fn,axis=1)/np.maximum(np.sum(fn*fn,axis=1),1e-30)
        guards[str(k)]={'changed_triangles':len(t),'flipped':int((signed<=0).sum()),'degenerate':int((np.linalg.norm(nn,axis=1)<1e-12).sum()),'min_signed_area_ratio':float(signed.min())}
        assert guards[str(k)]['flipped']==0 and guards[str(k)]['degenerate']==0 and signed.min()>.12
        if args.audit:
            rawcontacts=contacts(va,top,out/('all-skin-l'+str(k)+'-contacts.json'))
            oldcontacts=json.loads((ROOT/f'scripts/data/v14/validation/global-contact-l{k}.json').read_text())
            cp={tuple(r[:2]) for r in rawcontacts['intersections']};bp={tuple(r[:2]) for r in oldcontacts['intersections']}
            audit[str(k)]={'baseline_pairs':len(bp),'candidate_pairs':len(cp),'added_pairs':[list(t) for t in sorted(cp-bp)],'removed_pairs':[list(t) for t in sorted(bp-cp)]}
            assert not cp-bp, f'New skin contacts at L{k}: {cp-bp}'
            from audit_face_surface_v13 import continuous_triangle_area
            area=continuous_triangle_area(vb,va,t)
            np.savez_compressed(out/('continuous-area-l'+str(k)+'.npz'),**area) if isinstance(area,dict) else None
            guards[str(k)]['continuous_minimum_area_m2']=float(area['minimum_area_m2'].min())
            guards[str(k)]['continuous_minimum_area_ratio']=float(area['minimum_area_ratio'].min())
            guards[str(k)]['continuous_degenerate_triangles']=int((area['minimum_area_m2']<5e-13).sum())
            assert guards[str(k)]['continuous_degenerate_triangles']==0
    v0=Ss[2]@base;v1=Ss[2]@final;depth=[]
    outward=np.array([0.,-.5,.8660254038])
    for seed in [4785,10913]:
        ri=rim[np.sign(base[rim,0]-PLANE)==np.sign(base[seed,0]-PLANE)]
        depth.append({'seed':seed,'before_mm':float((v0[ri].mean(0)-v0[seed])@outward*1000),'after_mm':float((v1[ri].mean(0)-v1[seed])@outward*1000),'seed_delta_mm':float(np.linalg.norm(v1[seed]-v0[seed])*1000)})
    report={'method':__doc__,'settings':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'baseline_native_sha256':sha(args.baseline/'fitted-vertices.bin'),'baseline_bind_sha256':sha(args.baseline/'fitted-displacement.bin'),'native_sha256':sha(out/'fitted-vertices.bin'),'bind_sha256':sha(out/'fitted-displacement.bin'),'delta_sha256':sha(out/'native-delta.bin'),'changed_native':len(changed),'max_native_delta_mm':float(np.linalg.norm(delta,axis=1).max()*1000),'max_l2_delta_mm':float(np.linalg.norm(v1-v0,axis=1).max()*1000),'changed_bbox_mm':[list(base[changed].min(0)*1000),list(base[changed].max(0)*1000)],'protected_native_exact':bool(np.array_equal(final[protected],base[protected])),'protected_surface_max_delta_mm':float(np.linalg.norm((Ss[2]@delta)[protected_s],axis=1).max()*1000),'full_mouth_ring_exact':bool(np.array_equal(final[rings],base[rings])),'profile_native_exact':bool(np.array_equal(final[profile_native],base[profile_native])),'profile_before':before,'profile_after':after,'depth':depth,'geometry_guards':guards,'all_skin_contacts':audit,'native_mirror_error_mm':float(np.max(np.linalg.norm(final[:6128]*REFLECT+[2*PLANE,0,0]-final[6128:12256],axis=1))*1000),'bind_delta_error_mm':float(np.max(np.linalg.norm(np.fromfile(out/'fitted-displacement.bin','<f4').reshape(-1,3).astype(float)-bind-delta,axis=1))*1000),'camera_identity_expression_changed':False,'texture_changed':False,'limits':'Underside reference is unavailable; cavity depth and unseen entrance curvature are constrained plausible geometry, not a unique photographic reconstruction.'}
    all_before_error=np.linalg.norm(base[:6128]*REFLECT+[2*PLANE,0,0]-base[6128:12256],axis=1)*1000
    all_after_error=np.linalg.norm(final[:6128]*REFLECT+[2*PLANE,0,0]-final[6128:12256],axis=1)*1000
    local_pairs=changed[changed<6128]
    report['native_mirror_error_mm']=float(all_after_error[local_pairs].max())
    report['delta_mirror_max_error_mm']=float(np.linalg.norm(delta[:6128]*REFLECT-delta[6128:12256],axis=1).max()*1000)
    report['inherited_whole_skin_mirror_error']={'baseline_max_mm':float(all_before_error.max()),'candidate_max_mm':float(all_after_error.max()),'maximum_native_index':int(np.argmax(all_after_error)),'maximum_native_position_mm':list(base[int(np.argmax(all_after_error))]*1000),'scope_note':'Inherited posterior scalp asymmetry outside the nostril support; unchanged. The reported native_mirror_error_mm is the actual edited paired region.'}
    report['support_sha256']=sha(out/'nostril-support-v15.npz')
    report['baseline_fitted_json_sha256']=sha(args.baseline/'fitted.json')
    assert report['protected_native_exact'] and report['full_mouth_ring_exact'] and report['profile_native_exact']
    if not args.no_render:report['true_interior_visibility']=render_all(base,final,Ss,tops,fit,args.baseline,out,inside)
    if args.appearance:
        report['appearance']=refine_appearance(final,Ss[2],tops[2],args.baseline,out,inside,fit)
        report['appearance_created_separately']=True
    (out/'nostril-refinement-v15.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['changed_native','max_native_delta_mm','max_l2_delta_mm','geometry_guards','depth','profile_native_exact','full_mouth_ring_exact']},indent=2))


if __name__=='__main__':main()
