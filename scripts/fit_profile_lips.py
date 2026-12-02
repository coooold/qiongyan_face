#!/usr/bin/env python3
"""Focused, shared-surface correction of ordered profiles and anatomical lips.

Unlike row extrema, the ordered raster boundary retains concave chin-to-throat
segments. Every visible sample is mapped through an exact triangle hit and the
Catmull-Clark stencil to native GNM control vertices. Cameras and native GNM
coefficients remain fixed; a regularized, shared bind-space residual is solved.
"""
from pathlib import Path
import argparse, json, time
import numpy as np
import cv2
from scipy.sparse import load_npz, coo_matrix, csr_matrix, diags, eye
from scipy.sparse.linalg import splu, cg, LinearOperator
from scipy.ndimage import gaussian_filter1d,distance_transform_edt
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw
from raster_backend import RasterBackend
from fit_dense_multiview import protect_surface
from bake_reference_texture import foreground

SEGMENT_KNOTS=[('forehead','forehead_start','nasion'),('nose_bridge','nasion','nose_tip'),('nose_underside','nose_tip','subnasale'),('philtrum','subnasale','upper_lip_start'),('upper_lip','upper_lip_start','lip_seam'),('lower_lip','lip_seam','lower_lip_end'),('labiomental_chin','lower_lip_end','chin_bottom'),('submental','chin_bottom','throat_turn'),('throat_neck','throat_turn','neck_end')]


def project(vertices,camera):
    q=vertices@np.array(camera['R']).T
    return np.c_[q[:,0]*camera['scale']+camera['tx'],-q[:,1]*camera['scale']+camera['ty'],q[:,2]]


def integer_hits(backend,projected,triangles):
    """Rebase the +.5 hit sampler to the existing integer image convention."""
    shifted=projected.copy();shifted[:,:2]+=.5
    return backend.hits(shifted,triangles,512)


def contour(mask):
    cs,_=cv2.findContours(np.asarray(mask,dtype=np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not cs:raise ValueError('No rendered foreground boundary')
    return max(cs,key=cv2.contourArea).reshape(-1,2)


def branch(points,start,end):
    # The scope really extends to the requested image row. A closest 2D point
    # alone can stop several rows early when the neck is displaced sideways.
    endpoints=[]
    for point in [start,end]:
        candidates=np.flatnonzero(np.abs(points[:,1]-point[1])<.55)
        endpoints.append(int(candidates[np.argmin(np.abs(points[candidates,0]-point[0]))]) if len(candidates) else int(np.argmin(np.linalg.norm(points-point,axis=1))))
    a,b=endpoints;n=len(points)
    paths=[]
    for direction in [1,-1]:
        ids=(a+direction*np.arange(n))%n;ids=ids[:np.flatnonzero(ids==b)[0]+1];paths.append(points[ids])
    return min(paths,key=lambda p:np.linalg.norm(np.diff(p,axis=0),axis=1).sum())


def arc_samples(points,n):
    points=np.asarray(points,float)
    if len(points)<2:raise ValueError('A contour segment needs at least two points')
    distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    keep=np.r_[True,np.diff(distance)>1e-8];points=points[keep];distance=distance[keep]
    sample=np.linspace(0,distance[-1],n);a=np.minimum(np.searchsorted(distance,sample,side='right')-1,len(points)-2);a=np.maximum(a,0)
    alpha=(sample-distance[a])/np.maximum(distance[a+1]-distance[a],1e-12)
    return points[a]*(1-alpha[:,None])+points[a+1]*alpha[:,None],a,alpha,keep


def closest_polyline(points,curve):
    start=curve[:-1];edge=np.diff(curve,axis=0);length2=np.maximum(np.sum(edge*edge,axis=1),1e-12)
    u=np.clip(np.einsum('nmc,mc->nm',points[:,None]-start[None],edge)/length2[None],0,1)
    projected=start[None]+u[:,:,None]*edge[None]
    which=np.argmin(np.sum((projected-points[:,None])**2,axis=2),axis=1)
    tangent=edge[which]/np.sqrt(length2[which,None])
    return projected[np.arange(len(points)),which],tangent


def predicted_knots(path,view):
    """Use anatomical turning points for concave jaw endpoints, not nearest y."""
    p=path.astype(float);sm=gaussian_filter1d(p,1.25,axis=0,mode='nearest');anchors=view['anchors'];out={};last=0
    for name in ['forehead_start','nasion','nose_tip','subnasale','upper_lip_start','lip_seam','lower_lip_end','chin_bottom','throat_turn','neck_end']:
        target=np.array(anchors[name]['point'])
        if name=='forehead_start':index=0
        elif name=='neck_end':index=len(p)-1
        else:
            allowed=np.arange(last+1,len(p)-1)
            if name=='nose_tip':
                allowed=allowed[np.abs(p[allowed,1]-target[1])<16]
                sign=1 if view['view']==2 else -1; extreme=np.min(sign*sm[allowed,0]);near=allowed[sign*sm[allowed,0]<extreme+.8];index=int(near[np.argmin(np.linalg.norm(p[near]-target,axis=1))])
            elif name=='chin_bottom':
                allowed=allowed[(np.abs(p[allowed,0]-target[0])<35)&(np.abs(p[allowed,1]-target[1])<20)]
                extreme=sm[allowed,1].max();near=allowed[sm[allowed,1]>extreme-.45];index=int(near[np.argmin(np.abs(p[near,0]-target[0]))])
            elif name=='throat_turn':
                allowed=allowed[(np.abs(p[allowed,0]-target[0])<35)&(p[allowed,1]<target[1]+24)]
                extreme=sm[allowed,1].min();near=allowed[sm[allowed,1]<extreme+.35];index=int(near[np.argmin(np.linalg.norm(p[near]-target,axis=1))])
            elif name=='lip_seam':
                allowed=allowed[(np.abs(p[allowed,1]-target[1])<6)&(np.abs(p[allowed,0]-target[0])<15)]
                sign=1 if view['view']==2 else -1;extreme=np.max(sign*sm[allowed,0]);near=allowed[sign*sm[allowed,0]>extreme-.4];index=int(near[np.argmin(np.linalg.norm(p[near]-target,axis=1))])
            else:index=int(allowed[np.argmin(np.linalg.norm(p[allowed]-target,axis=1))])
        index=max(last+1,index) if name!='forehead_start' else index;index=min(index,len(p)-1);out[name]=index;last=index
    return out


def sample_rows(pixel_path,face_id,bary,triangles,stencil,n):
    points=np.asarray(pixel_path,float);sample,a,alpha,keep=arc_samples(points,n);pixels=np.asarray(pixel_path,int)[keep]
    rows=[]
    for i,mix in zip(a,alpha):
        ids=[];weights=[]
        for k,outer_weight in [(i,1-mix),(i+1,mix)]:
            x,y=pixels[k];face=face_id[y,x]
            if face<0:raise RuntimeError('Contour sample has no triangle hit')
            ids.extend(triangles[face].tolist());weights.extend((bary[y,x]*outer_weight).tolist())
        row=csr_matrix((weights,([0]*len(ids),ids)),shape=(1,stencil.shape[0]))@stencil;rows.append(row)
    return sample,rows


def profile_observations(vertices,cameras,views,stencil,triangles,backend):
    surface=stencil@vertices;result=[];records=[];polylines={}
    for view in views:
        vi=view['view'];_,face_id,bary=integer_hits(backend,project(surface,cameras[vi]),triangles)
        full=contour(face_id>=0);path=branch(full,np.array(view['anchors']['forehead_start']['point']),np.array(view['anchors']['neck_end']['point']));knots=predicted_knots(path,view);segments={s['name']:s for s in view['segments']};polylines[vi]=path.astype(float)
        for name,start,end in SEGMENT_KNOTS:
            source=np.array(segments[name]['points'],float);n=max(4,int(np.ceil(np.linalg.norm(np.diff(source,axis=0),axis=1).sum()/1.8))+1)
            target,*_=arc_samples(source,n);pp=path[knots[start]:knots[end]+1]
            if len(pp)<2:continue
            prediction,rows=sample_rows(pp,face_id,bary,triangles,stencil,n)
            error=np.linalg.norm(prediction-target,axis=1)
            record={'view':vi,'segment':name,'count':n,'ordered_rmse_px':float(np.sqrt(np.mean(error**2))),'p95_px':float(np.percentile(error,95)),'max_px':float(error.max()),'rendered_start':prediction[0].tolist(),'rendered_end':prediction[-1].tolist()};records.append(record)
            weight=1.0
            if name in ['upper_lip','lower_lip']:weight=1.7
            if name in ['submental','throat_neck']:weight=2.0
            if name=='forehead':weight=.35
            closest,tangents=closest_polyline(prediction,source)
            for k,row in enumerate(rows):
                destination=target[k] if k in [0,n-1] else closest[k]
                tangent=tangents[k];normal=np.array([-tangent[1],tangent[0]])
                # Curve samples are not fixed anatomical vertices. Normal
                # alignment is observable; tangential sliding is mostly a
                # parameterization choice. Only semantic endpoints are pinned.
                tangent_weight=1.0 if k in [0,n-1] else 0.0
                result.append({'view':vi,'ids':row.indices.tolist(),'weights':row.data.tolist(),'target':destination.tolist(),'weight':weight,'kind':'ordered_profile','segment':name,'endpoint':start if k==0 else(end if k==n-1 else None),'image_basis':[normal.tolist(),(tangent*tangent_weight).tolist()]})
    return result,records,polylines


def preservation_observations(vertices,cameras,observations,stencil,triangles,backend):
    out=[]
    for o in observations:
        point=np.array(o['weights'])@vertices[o['ids']];target=project(point[None],cameras[o['view']])[0,:2]
        weight=2.4 if o['view'] in [0,1,5] else .7
        if 'gnm68' in o and 48<=o['gnm68']<=67:weight=1.5
        out.append({**o,'target':target.tolist(),'weight':weight,'kind':'preserve_v2_landmark'})
    surface=stencil@vertices
    for vi in [0,1,3,5]:
        _,face_id,bary=integer_hits(backend,project(surface,cameras[vi]),triangles);path=contour(face_id>=0)
        for x,y in path[::5]:
            if not 160<=y<=450:continue
            face=face_id[y,x];ids=triangles[face];row=csr_matrix((bary[y,x],([0]*3,ids)),shape=(1,stencil.shape[0]))@stencil
            out.append({'view':vi,'ids':row.indices.tolist(),'weights':row.data.tolist(),'target':[float(x),float(y)],'weight':.85,'kind':'preserve_v2_other_contour'})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['baseline','model','subdivision','profiles','observations','reference','out']:p.add_argument('--'+name,required=True)
    p.add_argument('--lips');p.add_argument('--scope',choices=['combined','neck'],default='combined');p.add_argument('--endpoint-weight',type=float,default=1);p.add_argument('--chin-hull',action='store_true');p.add_argument('--iterations',type=int,default=12);p.add_argument('--bending',type=float,default=12);p.add_argument('--guard',action='store_true');p.add_argument('--diagnose-only',action='store_true')
    a=p.parse_args();source=Path(a.baseline);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);sub=Path(a.subdivision);d=dict(np.load(a.model));base=np.fromfile(source/'fitted-vertices.bin',np.float32).reshape(-1,3).astype(float);fit=json.loads((source/'fitted.json').read_text());cameras=fit['cameras'];views=json.loads(Path(a.profiles).read_text())['views'];oldobs=json.loads(Path(a.observations).read_text());oldobs=oldobs['observations'] if isinstance(oldobs,dict) else oldobs
    S=load_npz(sub/'stencil_l1.npz');top=dict(np.load(sub/'topology_l1.npz'));triangles=top['triangles'];backend=RasterBackend();before,metrics_before,polylines_before=profile_observations(base,cameras,views,S,triangles,backend)
    (out/'baseline-profile-metrics.json').write_text(json.dumps(metrics_before,indent=2))
    static=preservation_observations(base,cameras,oldobs,S,triangles,backend)
    if a.chin_hull:
        reference=np.asarray(Image.open(a.reference).convert('RGB'));mask=foreground(reference[512:1024,512:1024]);outside,nearest=distance_transform_edt(~mask,return_indices=True)
    # Lip observations may be supplied as explicit native barycentric rows by
    # independent annotation review. Pigment-only curves belong to texture QA.
    if a.lips:
        lipdata=json.loads(Path(a.lips).read_text())
        lipobs=lipdata.get('geometry_observations',lipdata.get('observations',[]))
        lipviews={o['view'] for o in lipobs}
        static=[o for o in static if not(o['view'] in lipviews and 'gnm68' in o and 48<=o['gnm68']<=67)]
        static.extend(lipobs)
        # Preserve the physical opening vector, allowing its centerline to
        # follow the independently observed seam instead of locking both rims
        # to two old and potentially conflicting image locations.
        for upper,lower in [(61,67),(62,66),(63,65)]:
            rows=[]
            for lm in [upper,lower]:
                rows.append(csr_matrix((d['landmark_weights'][lm],([0]*3,d['landmark_indices'][lm])),shape=(1,S.shape[0]))@S)
            row=rows[0]-rows[1]
            static.append({'view':0,'ids':row.indices.tolist(),'weights':row.data.tolist(),'target':(row@base).ravel().tolist(),'weight':3.0,'kind':'preserve_lip_opening_vector','world_constraint':True})
    nskin=int((d['component_id']==0).sum());faces=d['triangles'][np.all(d['component_id'][d['triangles']]==0,axis=1)];edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    adjacency=coo_matrix((np.ones(len(edges)*2),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(nskin,nskin)).tocsr();degree=np.asarray(adjacency.sum(1)).ravel();L=eye(nskin,format='csr')-diags(1/degree)@adjacency;G=diags(degree)-adjacency
    movable_mask=(base[:nskin,1]>.11)&(base[:nskin,1]<.31)
    if a.scope=='neck':
        movable_mask&=base[:nskin,1]<.23
        movable_mask&=~np.isin(d['region_id'][:nskin],[17,18])
        cavity=(d['region_id'][:nskin]==255)&(base[:nskin,1]>.21)&(base[:nskin,2]>.05)&(np.abs(base[:nskin,0])<.05)
        movable_mask[cavity]=False
        S2=load_npz(sub/'stencil_l2.npz');protected=np.unique(S2[np.unique(d['landmark_indices'][48:68])].indices);protected=protected[protected<nskin];movable_mask[protected]=False
    movable=np.flatnonzero(movable_mask);nv=len(movable);lookup=np.full(len(base),-1,int);lookup[movable]=np.arange(nv)
    anchor=np.full(nv,.35);anchor[base[movable,1]<.225]=.06;anchor[base[movable,1]<.13]=.2;anchor[(base[movable,1]>.275)&(np.abs(base[movable,0])>.05)]=.8
    K=(L[:,movable].T@L[:,movable])*a.bending+G[movable][:,movable]*.8+diags(anchor**2);K=K.tocsc();factor=splu(K);delta=np.zeros_like(base);history=[];last=None
    def objective(measurement):
        relevant=[r for r in measurement if r['segment']in['labiomental_chin','submental','throat_neck']] if a.scope=='neck' else [r for r in measurement if r['segment']!='forehead']
        score=float(np.sqrt(sum(r['count']*r['ordered_rmse_px']**2 for r in relevant)/sum(r['count'] for r in relevant)))
        if a.endpoint_weight>1:
            endpoint_error=[]
            for vi,segment,anchor in [(2,'submental','throat_turn'),(4,'labiomental_chin','chin_bottom')]:
                record=next(r for r in measurement if r['view']==vi and r['segment']==segment);target=np.array(next(v for v in views if v['view']==vi)['anchors'][anchor]['point']);endpoint_error.append(np.sum((np.array(record['rendered_end'])-target)**2))
            score+=float(np.sqrt(np.mean(endpoint_error)))*.7
        return score
    best_objective=objective(metrics_before);best_delta=delta.copy();best_iteration=-1
    if not a.diagnose_only:
        for iteration in range(a.iterations):
            dynamic,measurement,_=profile_observations(base+delta,cameras,views,S,triangles,backend)
            if a.scope=='neck':dynamic=[o for o in dynamic if o['segment']in['labiomental_chin','submental','throat_neck']]
            if a.endpoint_weight>1:
                for o in dynamic:
                    if (o['view']==2 and o.get('endpoint')=='throat_turn') or(o['view']==4 and o.get('endpoint')=='chin_bottom'):o['weight']*=a.endpoint_weight
            if a.chin_hull:
                surface=S@(base+delta);pp=project(surface,cameras[4])[:,:2];pixels=np.rint(pp).astype(int);valid=(pp[:,0]>335)&(pp[:,0]<398)&(pp[:,1]>355)&(pp[:,1]<395)&(top['component_id']==0);indices=np.flatnonzero(valid);indices=indices[outside[pixels[indices,1],pixels[indices,0]]>.6]
                # A silhouette is the union of all projected surfaces. These
                # containment constraints include near and far chin layers,
                # preventing a newly exposed neighboring point from restoring
                # the same unwanted lowest-pixel extremum after each step.
                weight=2.5*np.sqrt(60/max(len(indices),60))
                for index in indices:
                    x,y=pixels[index];target=np.array([nearest[1,y,x],nearest[0,y,x]],float);normal=pp[index]-target;normal/=max(np.linalg.norm(normal),1e-12);row=S[index]
                    dynamic.append({'view':4,'ids':row.indices.tolist(),'weights':row.data.tolist(),'target':target.tolist(),'weight':weight,'kind':'right_chin_visual_hull','image_basis':[normal.tolist(),[0,0]]})
            obs=static+dynamic;rr=[];cc=[];data=[];rhs=[];row=0
            for o in obs:
                ids=np.array(o['ids']);ww=np.array(o['weights']);keep=lookup[ids]>=0
                if not keep.any():continue
                if o.get('world_constraint'):
                    error_vector=(np.asarray(o['target'])-ww@base[ids])*1000
                    for axis in range(3):
                        rr.extend([row]*int(keep.sum()));cc.extend((lookup[ids[keep]]+axis*nv).tolist());data.extend((ww[keep]*o['weight']).tolist());rhs.append(error_vector[axis]*o['weight']);row+=1
                    continue
                point=ww@base[ids];target=np.array(o['target']);prediction=project(point[None],cameras[o['view']])[0,:2];R=np.array(cameras[o['view']]['R']);P=R[:2]*np.array([[cameras[o['view']]['scale']],[-cameras[o['view']]['scale']]])*.001;weight=o['weight'];image_basis=np.array(o.get('image_basis',np.eye(2)));P=image_basis@P;error_vector=image_basis@(target-prediction)
                # Huber only rejects accidental visibility jumps, not the known
                # 6-10px under-chin discrepancy which motivated this solve.
                error=np.linalg.norm(project((ww@(base+delta)[ids])[None],cameras[o['view']])[0,:2]-target);weight*=min(1.,15/max(error,1e-8))
                for axis in range(2):
                    for coord in range(3):rr.extend([row]*int(keep.sum()));cc.extend((lookup[ids[keep]]+coord*nv).tolist());data.extend((ww[keep]*P[axis,coord]*weight).tolist())
                    rhs.append(error_vector[axis]*weight);row+=1
            A=coo_matrix((data,(rr,cc)),shape=(row,nv*3)).tocsr();rhs=np.array(rhs)
            def multiply(x):return (K@x.reshape(3,nv).T).T.ravel()+A.T@(A@x)
            def precondition(x):return factor.solve(x.reshape(3,nv).T).T.ravel()
            normal=LinearOperator((nv*3,nv*3),matvec=multiply,dtype=float);pre=LinearOperator((nv*3,nv*3),matvec=precondition,dtype=float)
            start=time.time();solution,status=cg(normal,A.T@rhs,x0=last,M=pre,rtol=2e-7,maxiter=500);last=solution;proposal=np.zeros_like(base);proposal[movable]=solution.reshape(3,nv).T*.001
            step=proposal-delta;step*=min(1.,.001/np.maximum(np.linalg.norm(step,axis=1).max(),1e-20));proposal=delta+step
            if a.guard:proposal,guard=protect_surface(base,proposal,d,edges,a.subdivision)
            delta=proposal;_,verified,_=profile_observations(base+delta,cameras,views,S,triangles,backend);score=objective(verified)
            if score<best_objective:best_objective=score;best_delta=delta.copy();best_iteration=iteration
            record={'iteration':iteration,'ordered_profile_rmse_px_before_step':objective(measurement),'verified_ordered_profile_rmse_px':score,'best_iteration':best_iteration,'max_correction_mm':float(np.linalg.norm(delta,axis=1).max()*1000),'cg_status':status,'seconds':round(time.time()-start,3)};history.append(record);print(json.dumps(record),flush=True)
            (base+delta).astype(np.float32).tofile(out/f'iteration-{iteration:02d}.bin')
    delta=best_delta;result=(base+delta).astype(np.float32);_,metrics_after,polylines_after=profile_observations(result,cameras,views,S,triangles,backend)
    result.tofile(out/'fitted-vertices.bin');old_disp=np.fromfile(source/'fitted-displacement.bin',np.float32).reshape(-1,3).astype(float);displacement=(old_disp+(result.astype(float)-base)).astype(np.float32);displacement.tofile(out/'fitted-displacement.bin');(base-old_disp).astype(np.float32).tofile(out/'native-vertices.bin')
    preservation=[]
    for o in oldobs:
        beforep=project((np.array(o['weights'])@base[o['ids']])[None],cameras[o['view']])[0,:2];afterp=project((np.array(o['weights'])@result[o['ids']])[None],cameras[o['view']])[0,:2];preservation.append({'view':o['view'],'name':o['name'],'drift_px':float(np.linalg.norm(afterp-beforep))})
    report={'method':__doc__,'camera_refit':False,'native_coefficients_refit':False,'surface_fit_level':1,'before':metrics_before,'after':metrics_after,'landmark_preservation':preservation,'history':history,'correction_mm':dict(zip(['median','p95','max'],map(float,np.percentile(np.linalg.norm(delta,axis=1)*1000,[50,95,100]))))};(out/'profile-comparison.json').write_text(json.dumps(report,indent=2))
    fit['profileRefinement']={'report':'profile-comparison.json','cameraRefit':False,'source':'GNM v2 calibrated mesh; ordered full profile boundary, anatomical lip constraints, shared Laplacian bind-space residual'};(out/'fitted.json').write_text(json.dumps(fit,indent=2));(out/'observations.json').write_text(json.dumps(oldobs,indent=2));(out/'comparison.json').write_text(json.dumps(report,indent=2));np.savez_compressed(out/'texture_inputs.npz',vertices=result,cameras=np.array([c['R'] for c in cameras]),scales=np.array([c['scale'] for c in cameras]),translations=np.array([[c['tx'],c['ty']] for c in cameras]))
    image=Image.open(a.reference).convert('RGB');draw=ImageDraw.Draw(image)
    for view in views:
        vi=view['view'];off=np.array([vi%3*512,vi//3*512]);target=np.vstack([np.asarray(s['points']) for s in view['segments']]);draw.line([tuple(p+off) for p in target],fill='#22b04b',width=2)
        for pts,color in [(polylines_before[vi],'#ff851b'),(polylines_after[vi],'#007dff')]:draw.line([tuple(p+off) for p in pts],fill=color,width=1)
    image.save(out/'profile-overlay.png');print(json.dumps({'before':metrics_before,'after':metrics_after,'correction_mm':report['correction_mm']}),flush=True)

if __name__=='__main__':main()
