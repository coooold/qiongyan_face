"""Joint inverse fitting of native GNM parameters, then optional smooth sculpt.

The observation set uses GNM's explicit barycentric face landmarks instead of
the earlier approximate nearest-vertex MediaPipe correspondences. Silhouette
points are re-associated every iteration. All views share one identity,
expression and residual field; only the six orthographic cameras differ.
"""
import argparse,json,pathlib,shutil,time
import numpy as np
from scipy.linalg import solve
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix,coo_matrix,diags,eye,kron,vstack,load_npz
from scipy.sparse.linalg import cg,LinearOperator,splu
from scipy.ndimage import binary_fill_holes,binary_closing,binary_erosion,label
from scipy.spatial import cKDTree
from PIL import Image
from fit_multiview import rotation

MAP68={
17:70,18:63,19:105,20:66,21:107,22:336,23:296,24:334,25:293,26:300,
27:168,28:6,29:197,30:4,31:98,32:97,33:2,34:326,35:327,
36:33,37:160,38:158,39:133,40:153,41:144,
42:362,43:385,44:387,45:263,46:373,47:380,
48:61,49:40,50:37,51:0,52:267,53:270,54:291,55:321,56:314,57:17,58:84,59:91,
60:78,61:81,62:13,63:311,64:308,65:402,66:14,67:178,
8:152}

def main():
    p=argparse.ArgumentParser()
    for name in ['model','baseline','reference','mediapipe','original-observations','out']:p.add_argument('--'+name,required=True)
    p.add_argument('--iterations',type=int,default=35);p.add_argument('--subdivision');p.add_argument('--resume');p.add_argument('--residual',action='store_true');p.add_argument('--image');p.add_argument('--annotations',help='Editable fixed correspondence JSON; only target/weight/enabled normally change.')
    args=p.parse_args();out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
    d=np.load(args.model);baseline_dir=pathlib.Path(args.baseline);old=json.load(open(baseline_dir/'fitted.json'));ref=json.load(open(args.reference));mp=json.load(open(args.mediapipe));oldobs=json.load(open(args.original_observations))
    oldv=np.fromfile(baseline_dir/'fitted-vertices.bin',np.float32).reshape(-1,3).astype(float)
    nv=len(d['template']);skin=np.where(d['component_id']==0)[0];n=len(skin)
    ni=173;ei=np.r_[np.arange(40),np.arange(100,140),np.arange(200,260)]
    identity=np.array(old['identity']);expression=np.array(old['expression']);parameters=np.r_[identity[:ni],expression[ei]]
    if args.resume:
        res=json.load(open(pathlib.Path(args.resume)/'fitted.json'));identity=np.array(res['identity']);expression=np.array(res['expression']);parameters=np.r_[identity[:ni],expression[ei]]
    fullib=(d['identity_basis'].astype(float)*d['identity_scales'][:,None]).reshape(253,nv,3)
    fulleb=(d['expression_basis'].astype(float)*d['expression_scales'][:,None]).reshape(383,nv,3)
    fixedid=identity.copy();fixedid[:ni]=0;fixedex=expression.copy();fixedex[ei]=0
    template=d['template'].astype(float)+np.einsum('d,dvc->vc',fixedid,fullib)+np.einsum('d,dvc->vc',fixedex,fulleb)
    basis=np.concatenate([fullib[:ni],fulleb[ei]],axis=0);nd=len(parameters)
    del fullib,fulleb
    prior=np.r_[np.array(old['identity'])[:ni],np.zeros(len(ei))]
    tris=d['triangles'];sf=tris[np.all(d['component_id'][tris]==0,axis=1)];edges=np.unique(np.sort(np.concatenate([sf[:,[0,1]],sf[:,[1,2]],sf[:,[2,0]]]),axis=1),axis=0)
    cameras=np.array([[c['yaw'],c['pitch'],c['roll'],np.log(c['scale']),c['tx'],c['ty']] for c in (res if args.resume else old)['cameras']]);oldcams=np.array([[c['yaw'],c['pitch'],c['roll'],np.log(c['scale']),c['tx'],c['ty']] for c in old['cameras']]);yaw0=np.deg2rad([0,32,90,180,-88,-33])
    S=eye(nv,format='csr');surface_faces=tris;surface_edges=edges;Sname='native'
    if args.subdivision:
        sp=pathlib.Path(args.subdivision);S=load_npz(sp/'stencil_l1.npz').tocsr();z=np.load(sp/'topology_l1.npz')
        surface_faces=z['triangles'];surface_components=z['component_id'];ss=surface_faces[np.all(surface_components[surface_faces]==0,axis=1)]
        surface_edges=np.unique(np.sort(np.concatenate([ss[:,[0,1]],ss[:,[1,2]],ss[:,[2,0]]]),axis=1),axis=0);Sname='catmull_clark_1'
    # Semantic landmark rows refer to the first native rows after subdivision.
    li=d['landmark_indices'];lw=d['landmark_weights']
    def sparse_row(ids,weights):
        row=csr_matrix((weights,([0]*len(ids),ids)),shape=(1,S.shape[0]))@S
        return row.indices.tolist(),row.data.tolist()
    observations=[];contour_trees=[]
    if args.image:
        image=np.array(Image.open(args.image).convert('RGB')).astype(float)
        for vi,view in enumerate(ref['views']):
            row,col=divmod(vi,3);im=image[row*512:(row+1)*512,col*512:(col+1)*512]
            mask=(im.mean(2)<235)&((im[:,:,0]-im[:,:,2]>4)|(im.mean(2)<200))
            mask=binary_fill_holes(binary_closing(mask,iterations=1));ll,_=label(mask);sizes=np.bincount(ll.ravel());sizes[0]=0;mask=ll==sizes.argmax()
            yy,xx=np.where(mask&~binary_erosion(mask));good=(yy>=20)&(yy<=435);contour_trees.append(cKDTree(np.c_[xx[good],yy[good]]))
            rows=[]
            for yy in range(44,429):
                # Densest sampling around profile nose, lips and chin.
                step=1 if vi in [2,4] and 235<=yy<=390 else 4
                if yy%step:continue
                xx=np.where(mask[yy])[0]
                if len(xx):rows.append([yy,int(xx[0]),int(xx[-1])])
            view['dense_contour_rows']=rows
    for vi in [0,1,5]:
        points=mp[vi]['landmarks']
        if not points:continue
        for lm,mi in MAP68.items():
            if 17<=lm<=26:continue # painted eyebrow outline is not an anatomy landmark
            ids,ww=sparse_row(li[lm].tolist(),lw[lm].tolist())
            weight=.45 if 17<=lm<=26 else (1.5 if 36<=lm<=67 else 1.1)
            observations.append({'view':vi,'name':'gnm68_'+str(lm),'ids':ids,'weights':ww,'target':points[mi][:2],'weight':weight,'axes':[1.,1.],'kind':'semantic_barycentric','gnm68':lm,'mediapipe':mi})
        # Pupil centers are independent from surrounding eyelid anatomy.
        for name in ['eye_center_screen_left','eye_center_screen_right']:
            o=next(o for o in oldobs if o['view']==vi and o['name']==name)
            observations.append({**o,'kind':'pupil_center','weight':1.})
    excluded=[]
    for o in oldobs:
        if o['kind']!='manual':continue
        if 'jaw_angle' in o['name']:
            excluded.append({'view':o['view'],'name':o['name'],'reason':'The annotated apparent jaw angle is not the same anatomical point as the old fixed GNM landmark. Jaw shape is instead constrained by its measured silhouette.'});continue
        if 'brow' in o['name']:continue # now explicit barycentric brow curves
        if o['view'] in [0,1,5] and 'ear' not in o['name']:continue
        if o['name'] in ['nose_base','nose_root','lip_seam','chin_front','lip_lower_tip','lip_upper_tip']:
            # These hand marks mix profile outline and internal features. Their
            # ambiguity is retained in audit; use exact scanline outline for fit.
            excluded.append({'view':o['view'],'name':o['name'],'reason':'Profile outline annotation has no stable point correspondence; replaced by silhouette constraints.'});continue
        oo={**o,'weight':1.4 if 'ear' in o['name'] else 1.2}
        ids,ww=sparse_row(o['ids'],o['weights']);oo.update(ids=ids,weights=ww)
        observations.append(oo)
    if args.annotations:
        annotated=json.load(open(args.annotations));annotated=annotated['observations'] if isinstance(annotated,dict) else annotated
        observations=[]
        for o in annotated:
            if o.get('enabled',True) is False or o.get('weight',1)<=0:continue
            if not(0<=int(o['view'])<6):raise ValueError('Annotation view must be0..5')
            if len(o['target'])!=2 or not np.isfinite(o['target']).all():raise ValueError('Annotation target must be finite[x,y]')
            if len(o['ids'])!=len(o['weights']) or min(o['ids'])<0 or max(o['ids'])>=nv:raise ValueError('Invalid annotation correspondence')
            observations.append(o)
        if len(observations)<12:raise ValueError('At least12 enabled correspondences are required for a stable joint fit')
    (out/'excluded-correspondences.json').write_text(json.dumps(excluded,indent=2))
    (out/'observations.json').write_text(json.dumps(observations,indent=2))
    def project(v,cam):
        q=v@rotation(*cam[:3]).T;s=np.exp(cam[3]);return q[:,:2]*[s,-s]+cam[4:6]
    def silobs(vertices,cams,dense=False):
        surface=S@vertices;obs=[]
        for vi,view in enumerate(ref['views']):
            pp=project(surface,cams[vi]);a=pp[surface_edges[:,0]];b=pp[surface_edges[:,1]]
            target_rows=view.get('dense_contour_rows',view['foreground_rows_y_xmin_xmax'][::(1 if dense else 2)])
            for yy,left,right in target_rows:
                if yy<44 or yy>428:continue
                q=np.where(((a[:,1]<=yy)&(b[:,1]>yy))|((b[:,1]<=yy)&(a[:,1]>yy)))[0]
                if len(q)<2:continue
                t=(yy-a[q,1])/(b[q,1]-a[q,1]);xx=a[q,0]+t*(b[q,0]-a[q,0])
                for side,target in [('left',left),('right',right)]:
                    j=np.argmin(xx) if side=='left' else np.argmax(xx);ids,ww=sparse_row(surface_edges[q[j]].tolist(),[1-t[j],t[j]])
                    if contour_trees:
                        _,close=contour_trees[vi].query([xx[j],yy]);destination=contour_trees[vi].data[close].tolist();axes=[1.,1.]
                    else:destination=[target,yy];axes=[1.,0.]
                    obs.append({'view':vi,'name':'silhouette_'+side,'ids':ids,'weights':ww,'target':destination,'rowTarget':[target,yy],'weight':.75 if yy<360 else .6,'axes':axes,'kind':'silhouette'})
            k=np.argmin(pp[:,1]);ids,ww=sparse_row([int(k)],[1.]);obs.append({'view':vi,'name':'crown','ids':ids,'weights':ww,'target':view['manual_landmarks_px']['crown'],'weight':2.,'axes':[0.,1.],'kind':'crown'})
        return obs
    def obs_arrays(obs):
        a=np.array([np.array(o['weights'])@template[o['ids']] for o in obs]);b=np.array([np.einsum('i,dic->cd',o['weights'],basis[:,o['ids']]) for o in obs]);tar=np.array([o['target'] for o in obs]);w=np.array([o['weight'] for o in obs]);ax=np.array([o['axes'] for o in obs]);vis=np.array([o['view'] for o in obs]);return a,b,tar,w,ax,vis
    def measure(vertices,cams,obs):
        err=[];rows=[]
        for vi in range(6):
            oo=[o for o in obs if o['view']==vi];pts=np.array([np.array(o['weights'])@vertices[o['ids']] for o in oo]);tar=np.array([o['target'] for o in oo]);e=np.linalg.norm(project(pts,cams[vi])-tar,axis=1) if len(oo) else np.array([]);err.extend(e.tolist());rows.append({'view':ref['views'][vi]['name'],'count':len(e),'landmark_rmse_px':float(np.sqrt(np.mean(e**2))) if len(e) else None})
        return {'count':len(err),'rmse_px':float(np.sqrt(np.mean(np.square(err)))),'median_px':float(np.median(err)),'p95_px':float(np.percentile(err,95)),'views':rows}
    def silhouette_metric(v,c):
        oo=[o for o in silobs(v,c) if o['kind']=='silhouette'];err=[];rowerr=[];per=[]
        for vi in range(6):
            x=[]
            for o in oo:
                if o['view']!=vi:continue
                pp=project((np.array(o['weights'])@v[o['ids']])[None],c[vi])[0];x.append(float(np.linalg.norm(pp-o['target'])));rowerr.append(pp[0]-o['rowTarget'][0])
            err+=x;per.append(float(np.sqrt(np.mean(np.square(x)))))
        return {'samples':len(err),'rmse_px':float(np.sqrt(np.mean(np.square(err)))),'row_aligned_rmse_px':float(np.sqrt(np.mean(np.square(rowerr)))),'definition':'Euclidean distance from fitted outer surface contour samples to nearest reference contour pixel; row_aligned_rmse is retained separately because horizontal jaw tangents amplify 1px vertical offsets.','views':per}
    before={'corrected':measure(oldv,oldcams,observations),'original200':measure(oldv,oldcams,oldobs),'silhouette':silhouette_metric(oldv,oldcams)}
    history=[];best=(parameters.copy(),cameras.copy(),-1);bestscore=float('inf')
    for it in range(args.iterations):
        vertices=template+np.einsum('d,dvc->vc',parameters,basis);obs=observations+silobs(vertices,cameras);a,b,tar,w,axes,vis=obs_arrays(obs);AA=[];bb=[]
        for vi in range(6):
            k=vis==vi;s=np.exp(cameras[vi,3]);pr=rotation(*cameras[vi,:3])[:2]*[[s],[-s]];mat=np.einsum('ac,ncd->nad',pr,b[k]);rhs=tar[k]-a[k]@pr.T-cameras[vi,4:6];weights=w[k,None]*axes[k];e=np.linalg.norm((np.einsum('nad,d->na',mat,parameters)-rhs)*axes[k],axis=1);weights*=np.minimum(1.,7./np.maximum(e,1e-8))[:,None];AA.append((mat*weights[:,:,None]).reshape(-1,nd));bb.append((rhs*weights).ravel())
        AA=np.vstack(AA);bb=np.concatenate(bb)
        reg=np.r_[np.linspace(.65,1.7,170),np.ones(3)*1.2,np.linspace(1.4,3.5,40),np.linspace(1.4,3.5,40),np.linspace(1.8,4.5,60)]
        proposal=solve(AA.T@AA+np.diag(reg**2),AA.T@bb+reg**2*prior,assume_a='pos');proposal[:ni]=np.clip(proposal[:ni],-4,4);proposal[ni:]=np.clip(proposal[ni:],-3,3);parameters=.6*proposal+.4*parameters
        pts=a+np.einsum('ncd,d->nc',b,parameters)
        for vi in range(6):
            k=vis==vi
            def fun(cam):return np.r_[((project(pts[k],cam)-tar[k])*w[k,None]*axes[k]).ravel(),(cam[0]-yaw0[vi])*5,cam[1]*3,cam[2]*18]
            yr=.14 if vi in [2,4] else (.07 if vi in [0,3] else .35);lo=[yaw0[vi]-yr,-.23,-.11,np.log(1100),-100,450];hi=[yaw0[vi]+yr,.23,.11,np.log(2400),650,1000];cameras[vi]=least_squares(fun,np.clip(cameras[vi],np.array(lo)+1e-6,np.array(hi)-1e-6),bounds=(lo,hi),loss='soft_l1',f_scale=4,max_nfev=30).x
        vertices=template+np.einsum('d,dvc->vc',parameters,basis);mm=measure(vertices,cameras,observations);sm=silhouette_metric(vertices,cameras);history.append({'iteration':it,'landmark_rmse_px':mm['rmse_px'],'silhouette_rmse_px':sm['rmse_px']});print(it,round(mm['rmse_px'],3),round(sm['rmse_px'],3),flush=True)
        score=mm['rmse_px']**2+sm['rmse_px']**2
        if score<bestscore:bestscore=score;best=(parameters.copy(),cameras.copy(),it)
    parameters,cameras,best_iteration=best
    identity[:ni]=parameters[:ni];expression[ei]=parameters[ni:];vertices=template+np.einsum('d,dvc->vc',parameters,basis);native_v=vertices.copy()
    native={'corrected':measure(vertices,cameras,observations),'original200':measure(vertices,cameras,oldobs),'silhouette':silhouette_metric(vertices,cameras)}
    displacement=np.zeros_like(vertices)
    if args.residual:
        displacement=solve_residual(vertices,cameras,observations,silobs,d,edges,project)
        displacement,guard=protect_surface(vertices,displacement,d,edges,args.subdivision)
        vertices+=displacement
    else:guard=None
    final={'corrected':measure(vertices,cameras,observations),'original200':measure(vertices,cameras,oldobs),'silhouette':silhouette_metric(vertices,cameras)}
    report={'before':before,'native_parameter_fit':native,'after':final,'history':history,'best_iteration':best_iteration,'excluded_correspondences':excluded,'surface':Sname,'identity_components_solved':173,'expression_components_solved':140,'surface_guard':guard}
    (out/'comparison.json').write_text(json.dumps(report,indent=2))
    total_disp=vertices-(d['template'].astype(float)+np.einsum('d,dvc->vc',identity,(d['identity_basis'].astype(float)*d['identity_scales'][:,None]).reshape(253,nv,3))+np.einsum('d,dvc->vc',expression,(d['expression_basis'].astype(float)*d['expression_scales'][:,None]).reshape(383,nv,3)))
    fitted={**old,'identity':identity.tolist(),'expression':expression.tolist(),'fitMethod':'Joint multi-view inverse solve: 173 GNM identity coefficients, 140 expression coefficients, six orthographic cameras, anatomical barycentric landmarks and iterative silhouette constraints.'+(' A shared Laplacian-regularized residual refines remaining structure.' if args.residual else ''),'metrics':final['corrected']['views'],'aggregateMetrics':{'landmark_count':final['corrected']['count'],'landmark_rmse_px':final['corrected']['rmse_px'],'silhouette_samples':final['silhouette']['samples'],'silhouette_rmse_px':final['silhouette']['rmse_px'],'reference_tile_px':512,'residual_max_mm':float(np.linalg.norm(total_disp,axis=1).max()*1000)},'cameras':[{'name':ref['views'][vi]['name'],'yaw':float(c[0]),'pitch':float(c[1]),'roll':float(c[2]),'scale':float(np.exp(c[3])),'tx':float(c[4]),'ty':float(c[5]),'R':rotation(*c[:3]).tolist()} for vi,c in enumerate(cameras)],'displacementFile':'fitted-displacement.bin','comparisonFile':'fit-comparison.json','accuracy':'Measured fitting residuals on the explicit observation set; no pixel-identical claim. See comparison.json for unchanged-observation before/after and old-correspondence audit.'}
    (out/'fitted.json').write_text(json.dumps(fitted,ensure_ascii=False,indent=2));vertices.astype('<f4').tofile(out/'fitted-vertices.bin');native_v.astype('<f4').tofile(out/'native-vertices.bin');total_disp.astype('<f4').tofile(out/'fitted-displacement.bin');np.savez(out/'texture_inputs.npz',vertices=vertices.astype(np.float32),cameras=np.array([rotation(*c[:3]) for c in cameras]),scales=np.exp(cameras[:,3]),translations=cameras[:,4:6],projected68=np.array([project((vertices[li]*lw[...,None]).sum(1),c) for c in cameras]))
    print(json.dumps({'before':before['corrected']['rmse_px'],'native':native['corrected']['rmse_px'],'after':final['corrected']['rmse_px'],'silhouette':final['silhouette']['rmse_px'],'original200':final['original200']['rmse_px']},indent=2),flush=True)


def solve_residual(base,cameras,static,silobs,d,edges,project):
    """Sparse regularized 3D residual with rigid interior components.

    The bending energy is the mesh graph Laplacian of displacement; an edge
    term and a weak positional term prevent unsupported high-frequency shape.
    Eyeballs, teeth and tongue each receive only a rigid translation, so this
    surface correction cannot stretch their anatomy.
    """
    n=int(np.sum(d['component_id']==0));m=n+5
    variable=np.where(d['component_id']==0,np.arange(len(base)),n+d['component_id'].astype(int)-1)
    a=edges[:,0];b=edges[:,1]
    adjacency=coo_matrix((np.ones(len(edges)*2),(np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr()
    degree=np.array(adjacency.sum(1)).ravel();G=diags(degree)-adjacency
    L=eye(n,format='csr')-diags(1/np.maximum(degree,1))@adjacency
    # Units are mm. Extra anchoring at the unsupported lower neck avoids
    # changing the cropped base merely to explain clothing in the photographs.
    anchor=np.ones(n)*.045;anchor[base[:n,1]<.15]=.16
    K=(L.T@L)*12.+G*.045+diags(anchor**2)
    K=coo_matrix(K);K=coo_matrix((np.r_[K.data,np.ones(5)*.18],(np.r_[K.row,np.arange(n,m)],np.r_[K.col,np.arange(n,m)])),shape=(m,m)).tocsc()
    factor=splu(K)
    offsets=np.zeros_like(base);last=None
    for step in range(5):
        obs=static+silobs(base+offsets,cameras,True)
        rr=[];cc=[];vv=[];rhs=[];row=0
        for o in obs:
            vi=o['view'];ids=np.array(o['ids']);weights=np.array(o['weights']);pt=weights@base[ids];target=np.array(o['target']);pp=project(pt[None],cameras[vi])[0];R=rotation(*cameras[vi,:3]);s=np.exp(cameras[vi,3]);pr=R[:2]*np.array([[s],[-s]])*.001
            wt=o['weight'];err=np.linalg.norm(project((weights@(base+offsets)[ids])[None],cameras[vi])[0]-target);wt*=min(1.,8./max(err,1e-8))
            for axis,active in enumerate(o['axes']):
                if active<.5:continue
                for coord in range(3):
                    rr.extend([row]*len(ids));cc.extend((variable[ids]+coord*m).tolist());vv.extend((weights*pr[axis,coord]*wt).tolist())
                rhs.append((target[axis]-pp[axis])*wt);row+=1
        A=coo_matrix((vv,(rr,cc)),shape=(row,m*3)).tocsr();rhs=np.array(rhs)
        def apply(x):
            v=x.reshape(3,m).T
            return (K@v).T.ravel()+A.T@(A@x)
        def precond(x):return factor.solve(x.reshape(3,m).T).T.ravel()
        N=LinearOperator((m*3,m*3),matvec=apply,dtype=float);P=LinearOperator((m*3,m*3),matvec=precond,dtype=float)
        start=time.time();sol,info=cg(N,A.T@rhs,x0=last,M=P,rtol=2e-7,maxiter=350);last=sol
        delta=sol.reshape(3,m).T[variable]*.001
        length=np.linalg.norm(delta,axis=1);delta*=np.minimum(1.,.007/np.maximum(length,1e-20))[:,None]
        offsets=.8*delta+.2*offsets
        print('sparse sculpt',step,'cg',info,'seconds',round(time.time()-start,2),'max_mm',round(float(np.linalg.norm(offsets,axis=1).max()*1000),3),flush=True)
    return offsets


def protect_surface(base,delta,d,edges,subdivision):
    """Local line search protects inner eyelid/lip geometry at rendered L2.

    Attenuation spreads over the coarse mesh graph instead of zeroing individual
    vertices, so this guard removes high-curvature local folds smoothly.
    """
    n=len(base);alpha=np.ones(n)
    tri=d['triangles'];tri=tri[np.all(d['component_id'][tri]==0,axis=1)]
    levels=[(eye(n,format='csr'),tri)]
    if subdivision:
        sp=pathlib.Path(subdivision)
        for level in [1,2]:
            S=load_npz(sp/f'stencil_l{level}.npz').tocsr();top=np.load(sp/f'topology_l{level}.npz');tt=top['triangles'];tt=tt[np.all(top['component_id'][tt]==0,axis=1)];levels.append((S,tt))
    caches=[]
    for S,tt in levels:
        bb=S@base;ref=np.cross(bb[tt[:,1]]-bb[tt[:,0]],bb[tt[:,2]]-bb[tt[:,0]]);refa=np.linalg.norm(ref,axis=1);caches.append((S,tt,ref,refa))
    a,b=edges[:,0],edges[:,1];adj=coo_matrix((np.ones(len(edges)*2),(np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr();degree=np.array(adj.sum(1)).ravel();lastbad=0
    for it in range(30):
        affected=[];counts=[]
        for S,tt,ref,refa in caches:
            vv=S@(base+delta*alpha[:,None]);norm=np.cross(vv[tt[:,1]]-vv[tt[:,0]],vv[tt[:,2]]-vv[tt[:,0]]);area=np.linalg.norm(norm,axis=1);bad=(np.einsum('ij,ij->i',ref,norm)<=0)|(area<refa*.2);counts.append(int(bad.sum()))
            if bad.any():affected.extend(S[np.unique(tt[bad])].indices.tolist())
        lastbad=sum(counts)
        print('surface guard',it,'unsafe triangles by LOD',counts,flush=True)
        if not lastbad:break
        affected=np.unique(affected);alpha[affected]*=.58
        for _ in range(3):
            average=(adj@alpha)/np.maximum(degree,1);alpha[:12466]=np.minimum(alpha[:12466],.7*alpha[:12466]+.3*average[:12466])
    if lastbad:raise RuntimeError('Residual surface protection did not converge')
    return delta*alpha[:,None],{'method':'Smooth local residual attenuation until native, L1 and L2 skin triangles preserve native-parameter orientation and at least20% local area.','iterations':it,'attenuated_native_vertices':int((alpha<.999).sum()),'minimum_attenuation':float(alpha.min()),'unsafe_triangles_after':lastbad}

if __name__=='__main__':main()
