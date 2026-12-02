#!/usr/bin/env python3
"""Symmetric fixed-camera L2 geometric nose/lip profile refinement.

Uses exact intersections of the projected triangle edges with source-image
rows. The first intersection is the anterior geometric silhouette. No atlas,
normal map, lighting parameter, camera or GNM coefficient is optimized.
"""
from pathlib import Path
import argparse, hashlib, json, shutil
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix, load_npz, diags, eye
from scipy.sparse.csgraph import dijkstra
from mirror_jaw_surface_v7 import mirror_map, c2
from fit_profile_lips import project, closest_polyline, profile_observations
from refine_left_profile_v9 import geometry_metrics
from audit_face_surface_v13 import diagnostic_cameras, render, oral_component_exposure, mouth_cameras
from raster_backend import RasterBackend

ROOT=Path(__file__).resolve().parents[1]
SUB=ROOT/'.work/refine-v2/subdivision'
GROUPS=['nose_bridge','nose_underside','philtrum','upper_lip','lower_lip']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def stats(x):
    x=np.asarray(x,float)
    return {'count':len(x),'rmse_px':float(np.sqrt(np.mean(x*x))),'p95_px':float(np.percentile(x,95)),'max_px':float(np.max(x))}

class RowContour:
    def __init__(self, stencil, top, camera):
        self.S=stencil;self.top=top;self.camera=camera
        t=top['triangles'];t=t[np.all(top['component_id'][t]==0,axis=1)]
        self.edges=np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),axis=1),axis=0)
    def sample(self, native, points):
        surface=self.S@native;p=project(surface,self.camera);a,b=p[self.edges[:,0]],p[self.edges[:,1]]
        lo=np.minimum(a[:,1],b[:,1]);hi=np.maximum(a[:,1],b[:,1]);records=[]
        for q in np.asarray(points):
            k=np.flatnonzero((lo<=q[1])&(hi>=q[1])&(hi-lo>1e-8))
            u=(q[1]-a[k,1])/(b[k,1]-a[k,1]);x=(1-u)*a[k,0]+u*b[k,0]
            m=int(np.argmin(x));e=int(k[m]);u=float(u[m]);ids=self.edges[e]
            row=((1-u)*self.S[ids[0]]+u*self.S[ids[1]]).tocsr()
            slope=float((b[e,0]-a[e,0])/(b[e,1]-a[e,1]))
            records.append({'prediction':np.array([x[m],q[1]]),'row':row,'slope':slope,'target':q,'surface_edge':ids})
        return records


def basis(base,model,top0,pair,protected,transition=3.,spacing=5.):
    n=len(base);ns=int((model['component_id']==0).sum());plane=-.0003175994788762182
    chart=base.copy();chart[6128:12256]=base[:6128]
    x=np.abs(chart[:,0]-plane)*1000;y=chart[:,1]*1000;z=chart[:,2]*1000
    q=top0['quads'];q=q[np.all(model['component_id'][q]==0,axis=1)]
    edges=np.unique(np.sort(np.concatenate([q[:,[0,1]],q[:,[1,2]],q[:,[2,3]],q[:,[3,0]]]),axis=1),axis=0)
    lengths=np.linalg.norm(base[edges[:,0]]-base[edges[:,1]],axis=1)*1000
    graph=coo_matrix((np.r_[lengths,lengths],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(ns,ns)).tocsr()
    dist=np.full(n,np.inf);dist[:ns]=dijkstra(graph,directed=False,indices=protected[protected<ns],min_only=True)
    mask=c2((y-224.)/5.)*c2((304.-y)/12.)*c2((34.-x)/20.)*c2((z-86.)/22.)*c2(dist/transition)
    mask*=model['component_id']==0;mask[protected]=0;mask=np.minimum(mask,mask[pair])
    knots=np.r_[[224.]*4,np.arange(229.,299.,spacing),[304.]*4]
    B=BSpline.design_matrix(np.clip(y,224.,304.),knots,3).toarray();F=B*mask[:,None];F=.5*(F+F[pair])
    adjacency=coo_matrix((np.ones(len(edges)*2),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(ns,ns)).tocsr()
    deg=np.asarray(adjacency.sum(1)).ravel();L=eye(ns)-diags(1/deg)@adjacency
    return F,mask,dist,knots,np.asarray(L@F[:ns]),L


def metrics(sampler,native,groups):
    result={};allerrors=[]
    for g in groups:
        records=sampler.sample(native,g['points']);pred=np.array([r['prediction'] for r in records]);target=np.asarray(g['points']);dx=pred[:,0]-target[:,0];nearest,_=closest_polyline(pred,target);euclid=np.linalg.norm(pred-nearest,axis=1)
        result[g['name']]={'horizontal':stats(abs(dx)),'nearest_segment':stats(euclid),'target':target.tolist(),'prediction':pred.tolist(),'signed_horizontal_px':dx.tolist()};allerrors.extend(dx)
    result['aggregate_horizontal']=stats(np.abs(allerrors));return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=Path,default=ROOT/'scripts/data/v14/baseline-v13')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--iterations',type=int,default=6)
    ap.add_argument('--transition-mm',type=float,default=3.)
    ap.add_argument('--regularization',type=float,default=.45)
    ap.add_argument('--max-coefficient-mm',type=float,default=2.)
    ap.add_argument('--lip-transport',action='store_true',help='One common bounded posterior transport for the complete outer/near-inner lip, smoothly exiting into deep oral lining.')
    ap.add_argument('--lip-seam-focus',action='store_true',help='Retain the already close outer vermilion projection by exiting the same volume field ahead of the closed rim.')
    ap.add_argument('--no-render',action='store_true')
    args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    base=np.fromfile(args.baseline/'fitted-vertices.bin','<f4').reshape(-1,3).astype(float)
    bind=np.fromfile(args.baseline/'fitted-displacement.bin','<f4').reshape(-1,3).astype(float)
    fit=json.loads((args.baseline/'fitted.json').read_text());model=dict(np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz'))
    targets=json.loads((args.baseline/'profile-targets.json').read_text());view=next(x for x in targets['views'] if x['view']==2);groups=[x for x in view['segments'] if x['name'] in GROUPS]
    Ss=[load_npz(SUB/f'stencil_l{k}.npz') for k in range(3)];tops=[dict(np.load(SUB/f'topology_l{k}.npz')) for k in range(3)]
    ringfile=ROOT/'scripts/data/v13/fairing/lip-rings-final/mouth-ring-grid-v13.npz';rings=np.load(ringfile)['ring_grid'];pair=mirror_map(len(base))
    eyelid_source=ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz'
    eyelid_surface=np.load(eyelid_source)['eyelid_surface_l2']
    eyelid_native=np.unique(Ss[2][eyelid_surface].indices)
    protected=np.unique(np.r_[rings.ravel(),eyelid_native,np.flatnonzero(model['component_id']!=0)]);protected=np.unique(np.r_[protected,pair[protected]])
    F,mask,dist,knots,LF,L=basis(base,model,tops[0],pair,protected,args.transition_mm)
    longitudinal_count=F.shape[1];transport=np.zeros(len(base))
    if args.lip_transport:
        chart=base.copy();chart[6128:12256]=base[:6128]
        x=np.abs(chart[:,0]+.0003175994788762182)*1000;y=chart[:,1]*1000;z=chart[:,2]*1000
        # Both contacting pages in rings1..4 lie on the constant plateau and
        # receive the same translation. The optional anterior exit retains
        # the already-close vermilion projection in the outermost ring.
        transport=c2((y-224.)/3.5)*c2((250.-y)/12.)*c2((36.-x)/17.)*c2((z-74.)/37.)
        if args.lip_seam_focus:transport*=c2((131.8-z)/3.7)
        transport*=model['component_id']==0;transport=np.minimum(transport,transport[pair])
        plateau=rings[1:5] if args.lip_seam_focus else rings[:5]
        assert np.max(np.abs(transport[plateau]-1.))<1e-10
        F=np.column_stack([F,transport]);LF=np.column_stack([LF,L@transport[:L.shape[0]]]);mask=np.maximum(mask,transport)
    sampler=RowContour(Ss[2],tops[2],fit['cameras'][2]);before=metrics(sampler,base,groups)
    nb=F.shape[1];coef=np.zeros(nb);history=[];current=base.copy()
    D2=np.diff(np.eye(longitudinal_count),2,axis=0)
    if args.lip_transport:D2=np.column_stack([D2,np.zeros(len(D2))])
    regularizer=np.vstack([D2*args.regularization,LF*.35,np.eye(nb)*.02])
    lower=np.full(nb,-args.max_coefficient_mm);upper=np.full(nb,args.max_coefficient_mm)
    if args.lip_transport:lower[-1]=-1.2;upper[-1]=0.
    P=np.asarray(fit['cameras'][2]['R'])[:2]*np.array([[fit['cameras'][2]['scale']],[-fit['cameras'][2]['scale']]])*.001
    best=(before['aggregate_horizontal']['rmse_px'],coef.copy(),-1)
    for it in range(args.iterations):
        rows=[];rhs=[]
        for g in groups:
            for r in sampler.sample(current,g['points']):
                field=np.asarray(r['row']@F).ravel();gradient=P[0,2]-r['slope']*P[1,2]
                w=1.3 if g['name'] in ['philtrum','upper_lip','lower_lip'] else 1.
                rows.append(field*gradient*w);rhs.append((r['target'][0]-r['prediction'][0])*w+np.dot(rows[-1],coef))
        A=np.vstack([rows,regularizer]);b=np.r_[rhs,np.zeros(len(regularizer))]
        proposed=lsq_linear(A,b,bounds=(lower,upper),tol=1e-11).x
        candidates=[]
        for step in [1.,.5,.25]:
            trialcoef=coef+step*(proposed-coef);v=base.copy();v[:,2]+=F@trialcoef*.001
            m=metrics(sampler,v,groups);candidates.append((m['aggregate_horizontal']['rmse_px'],trialcoef,v,m))
        score,coef,current,measured=min(candidates,key=lambda x:x[0]);history.append({'iteration':it,'aggregate':score,'coefficient_mm':coef.tolist()})
        if score<best[0]:best=(score,coef.copy(),it)
        print('iteration',it,'horizontal_rmse',score,flush=True)
    coef=best[1];delta=np.zeros_like(base);delta[:,2]=F@coef*.001;final=np.asarray(base+delta,'<f4');delta=final.astype(float)-base
    final.tofile(out/'fitted-vertices.bin');np.asarray(bind+delta,'<f4').tofile(out/'fitted-displacement.bin');np.asarray(delta,'<f4').tofile(out/'native-delta.bin')
    for name in ['fitted.json','profile-targets.json']:shutil.copyfile(args.baseline/name,out/name)
    np.savez_compressed(out/'texture_inputs.npz',vertices=final,cameras=np.asarray([c['R'] for c in fit['cameras']]),scales=np.asarray([c['scale'] for c in fit['cameras']]),translations=np.asarray([[c['tx'],c['ty']] for c in fit['cameras']]))
    np.savez_compressed(out/'nose-lips-support-v14.npz',delta=delta,mask=mask,basis=F,coefficient_mm=coef,knots=knots,protected_native=protected,eyelid_native=eyelid_native,eyelid_surface_l2=eyelid_surface,frozen_native=np.flatnonzero(mask==0),movable_native=np.flatnonzero(mask>0),native_pair=pair,ring_grid=rings,geodesic_distance_mm=dist,common_lip_transport_weight=transport)
    after=metrics(sampler,final,groups);guards={}
    for k,(S,top) in enumerate(zip(Ss,tops)):
        guards[str(k)]=geometry_metrics(S@base,S@final,top['triangles'],top['component_id'])
        guards[str(k)]['normal_turn_over_90deg_vs_v13']=guards[str(k)].pop('normal_turn_over_90deg_vs_v8')
    backend=RasterBackend();ordered={}
    for label,v in [('before',base),('after',final)]:
        _,ms,_=profile_observations(v,fit['cameras'],[view],Ss[2],tops[2]['triangles'],backend);ordered[label]=[m for m in ms if m['segment'] in GROUPS]
    exposure={'before':oral_component_exposure(Ss[2]@base,tops[2],mouth_cameras(fit)),'after':oral_component_exposure(Ss[2]@final,tops[2],mouth_cameras(fit))}
    report={'status':'candidate','baseline_native_sha256':sha(args.baseline/'fitted-vertices.bin'),'native_sha256':sha(out/'fitted-vertices.bin'),'bind_sha256':sha(out/'fitted-displacement.bin'),'reference_sha256':sha(ROOT/'dist/assets/reference.png'),'profile_targets_sha256':sha(args.baseline/'profile-targets.json'),'protected_ring_sha256':sha(ringfile),'actual_changed_native':int(np.any(abs(delta)>0,axis=1).sum()),'maximum_delta_mm':float(np.linalg.norm(delta,axis=1).max()*1000),'protected_native_unchanged':bool(np.array_equal(final[protected],base[protected])),'delta_mirror_max_mm':float(np.max(np.abs(delta-delta[pair]))*1000),'support_y_mm':{'minimum_exclusive':224,'maximum_exclusive':304,'shared_zero_boundary_with_chin':224},'camera_unchanged':True,'before':before,'after':after,'ordered_legacy_l2':ordered,'guards':guards,'oral_exposure':exposure,'history':history,'selected_iteration':best[2],'method':'Fixed source-view-2 camera; exact horizontal row intersection of the actual L2 skin triangle union; compact C2 field and cubic longitudinal basis; shared paired Z displacement; complete eleven native mouth rings fixed; no texture or lighting fitting.','limits':'Photo annotations have original approximately 1px uncertainty. Row-normal fitting, legacy ordered arc distance and whole-image identity are distinct measures. Full merged collision review remains required.'}
    (out/'nose-lips-refinement-v14.json').write_text(json.dumps(report,indent=2)+'\n')
    report['complete_eyelid_protection']={'source_sha256':sha(eyelid_source),'surface_count':len(eyelid_surface),'native_stencil_count':len(eyelid_native),'native_exactly_unchanged':bool(np.array_equal(final[eyelid_native],base[eyelid_native])),'maximum_l2_displacement_mm':float(np.linalg.norm(Ss[2][eyelid_surface]@delta,axis=1).max()*1000)}
    report['parameters']={'transition_mm':args.transition_mm,'regularization':args.regularization,'max_coefficient_mm':args.max_coefficient_mm,'iterations':args.iterations,'lip_transport':args.lip_transport,'lip_seam_focus':args.lip_seam_focus}
    report['limits']='Photo annotations have original approximately 1px uncertainty. Fixed-image-row horizontal error, legacy ordered arc distance and whole-image identity are distinct measures. Full merged collision review remains required.'
    assert report['complete_eyelid_protection']['native_exactly_unchanged']
    if args.lip_transport:
        report['method']='Fixed source-view-2 camera and exact actual-L2 geometric silhouette. Compact C2/cubic paired Z field plus one bounded common posterior translation of the closed rim/near-inner rings; continuous ambient-volume exit through deeper lining and anterior vermilion. Complete actual L2 eyelid and non-skin components protected. No independent page offsets, X or Y changes, camera, texture or lighting fitting.'
        report['closure_transport']={'coefficient_mm':float(coef[-1]),'constant_plateau_rings':list(range(1 if args.lip_seam_focus else 0,5)),'plateau_weight_range':[float(transport[plateau].min()),float(transport[plateau].max())],'plateau_translation_residual_mm':float(np.max(np.abs(delta[plateau,2]-coef[-1]*.001))*1000),'deep_ring10_unchanged':bool(np.array_equal(final[rings[10]],base[rings[10]])),'native_changed_in_original_rings':int(np.any(abs(delta[np.unique(rings)])>0,axis=1).sum()),'anterior_exit_z_mm':[128.1,131.8] if args.lip_seam_focus else None}
        report['frozen_native_unchanged']=bool(np.array_equal(final[mask==0],base[mask==0]))
        (out/'nose-lips-refinement-v14.json').write_text(json.dumps(report,indent=2)+'\n')
    else:
        (out/'nose-lips-refinement-v14.json').write_text(json.dumps(report,indent=2)+'\n')
    ref=Image.open(ROOT/'dist/assets/reference.png').convert('RGB').crop((1024,0,1536,512));sheet=Image.new('RGB',(1080,604),'#eee');D=ImageDraw.Draw(sheet)
    for i,(label,m) in enumerate([('reference',None),('v13',before),('candidate',after)]):
        im=ref.copy();draw=ImageDraw.Draw(im)
        for g in groups:draw.line([tuple(p) for p in g['points']],fill='#00ad83',width=1)
        if m:
            for g in groups:draw.line([tuple(p) for p in m[g['name']]['prediction']],fill='#d74365',width=1)
        crop=im.crop((50,226,125,346)).resize((360,576));sheet.paste(crop,(i*360,28));D.text((i*360+8,8),label+' | green target / red geometry',fill='black')
    sheet.save(out/'nose-lips-contour-overlay-v14.jpg',quality=94)
    if not args.no_render:
        cams=diagnostic_cameras(fit);cams=[c for c in cams if c['name'] in ['front','left_profile','left_three_quarter','low_front']]
        images=[]
        for label,v in [('before',base),('candidate',final)]:images.append(render(Ss[2]@v,np.zeros(Ss[2].shape[0]),tops[2],cams,out/label,['balanced','raking_left']))
        for mode in ['balanced','raking_left']:
            sh=Image.new('RGB',(512*len(cams),1080),'#eee');draw=ImageDraw.Draw(sh)
            for row,label in enumerate(['before','candidate']):
                for col,c in enumerate(cams):sh.paste(images[row][c['name'],mode],(col*512,row*540+28));draw.text((col*512+8,row*540+8),label+' | '+c['name'],fill='black')
            sh.save(out/f'nose-lips-{mode}-comparison-v14.jpg',quality=92)
    print(json.dumps({'before':before['aggregate_horizontal'],'after':after['aggregate_horizontal'],'changed':report['actual_changed_native'],'max_delta_mm':report['maximum_delta_mm'],'guards':guards,'exposure':exposure['after']},indent=2))

if __name__=='__main__':main()
