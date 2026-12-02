"""Small, smooth, view-independent residual sculpt after GNM PCA fitting."""
import argparse,json,pathlib,shutil
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

def main():
    p=argparse.ArgumentParser();p.add_argument('--fit',required=True);p.add_argument('--model',required=True);p.add_argument('--reference',required=True);p.add_argument('--out',required=True);args=p.parse_args()
    src=pathlib.Path(args.fit);out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
    fit=json.load(open(src/'fitted.json'));z=np.load(src/'texture_inputs.npz');d=np.load(args.model);ref=json.load(open(args.reference));static=json.load(open(src/'observations.json'))
    base=z['vertices'].astype(float);cameras=z['cameras'];scales=z['scales'];translations=z['translations'];skin=np.where(d['component_id']==0)[0]
    tris=d['triangles'];sf=tris[np.all(d['component_id'][tris]==0,axis=1)];edges=np.unique(np.sort(np.concatenate([sf[:,[0,1]],sf[:,[1,2]],sf[:,[2,0]]]),axis=1),axis=0)
    # Broad centers span the scalp/ears/neck; denser centers near facial
    # landmarks give eyelids and vermilion separate but smooth control.
    candidates=skin[base[skin,1]>.12]
    chosen=[int(candidates[np.argmax(base[candidates,1])])];mind=np.linalg.norm(base[candidates]-base[chosen[0]],axis=1)
    for _ in range(119):
        j=int(candidates[np.argmax(mind)]);chosen.append(j);mind=np.minimum(mind,np.linalg.norm(base[candidates]-base[j],axis=1))
    centers=list(base[chosen]);radii=[.028]*len(centers)
    for o in static:
        if o['kind']=='manual' and ('ear' in o['name'] or 'jaw' in o['name']):continue
        pt=np.array(o['weights'])@base[o['ids']]
        if min(np.linalg.norm(np.array(centers)-pt,axis=1))>.004:
            centers.append(pt);radii.append(.013)
    centers=np.array(centers);radii=np.array(radii);K=len(centers)
    W=np.exp(-.5*(cdist(base,centers)/radii[None,:])**2)
    W/=np.maximum(W.sum(axis=1,keepdims=True),1e-20)
    # Internal components keep their shape, following the neighboring skin
    # residual as a rigid translation; no collapsed or stretched eyeballs.
    for comp in range(1,6):
        k=np.where(d['component_id']==comp)[0];pt=base[k].mean(0)
        ww=np.exp(-.5*(np.linalg.norm(centers-pt,axis=1)/radii)**2);ww/=ww.sum();W[k]=ww
    def project(v,vi):return (v@cameras[vi].T)[:,:2]*[scales[vi],-scales[vi]]+translations[vi]
    def silhouettes(v):
        obs=[]
        for vi,view in enumerate(ref['views']):
            pp=project(v,vi);a=pp[edges[:,0]];b=pp[edges[:,1]]
            for yy,left,right in view['foreground_rows_y_xmin_xmax'][::2]:
                if yy<44 or yy>428:continue
                q=np.where(((a[:,1]<=yy)&(b[:,1]>yy))|((b[:,1]<=yy)&(a[:,1]>yy)))[0]
                if not len(q):continue
                t=(yy-a[q,1])/(b[q,1]-a[q,1]);xx=a[q,0]+t*(b[q,0]-a[q,0])
                for side,target in [('left',left),('right',right)]:
                    j=np.argmin(xx) if side=='left' else np.argmax(xx)
                    obs.append({'view':vi,'name':'silhouette_'+side,'ids':edges[q[j]].tolist(),'weights':[1-t[j],t[j]],'target':[target,yy],'weight':.35,'axes':[1.,1.],'kind':'silhouette'})
        return obs
    offsets=np.zeros_like(base)
    for step in range(5):
        obs=static+silhouettes(base+offsets)
        A=[];rhs=[]
        for o in obs:
            vi=o['view'];w=np.array(o['weights']);pt=w@base[o['ids']];ww=w@W[o['ids']];pr=cameras[vi][:2]*np.array([[scales[vi]],[-scales[vi]]])
            mat=np.einsum('a,kd->kad',ww,pr) if False else np.einsum('ac,k->akc',pr,ww)
            # Unknown control offsets are millimeters; projection is px/m.
            mat=mat.reshape(2,K*3)*.001
            rr=np.array(o['target'])-project(pt[None],vi)[0]
            wt=o['weight']
            if 'jaw_angle' in o['name']:wt*=.35
            if 'ear' in o['name']:wt*=.7
            err=np.linalg.norm(project((pt+w@offsets[o['ids']])[None],vi)[0]-o['target'])
            wt*=min(1.,10./max(err,1e-6))
            A.append(mat*wt);rhs.append(rr*wt)
        A=np.vstack(A);rhs=np.concatenate(rhs)
        # Regularize magnitude and neighboring controls. The smooth field is
        # ~millimeters, and is independent of viewpoint or rendering mode.
        dist=cdist(centers,centers);neighbors=np.exp(-.5*(dist/.02)**2);np.fill_diagonal(neighbors,0);neighbors[dist>.045]=0
        L=np.diag(neighbors.sum(1))-neighbors
        reg=np.kron(np.eye(K)*.28+L*.035,np.eye(3))
        sol=solve(A.T@A+reg,A.T@rhs,assume_a='pos').reshape(K,3)
        offsets=(W@sol)*.001
        length=np.linalg.norm(offsets,axis=1);offsets*=np.minimum(1.,.008/np.maximum(length,1e-20))[:,None]
        print('residual',step,'control count',K,'max mm',round(float(np.linalg.norm(offsets,axis=1).max()*1000),3),'rms mm',round(float(np.sqrt(np.mean(offsets**2))*1000),3),flush=True)
    vertices=base+offsets
    metrics=[];all_err=[];high=[];sils=[]
    for vi,view in enumerate(ref['views']):
        errs=[];p68=[];t68=[]
        for o in static:
            if o['view']!=vi:continue
            pt=np.array(o['weights'])@vertices[o['ids']];p2=project(pt[None],vi)[0];e=float(np.linalg.norm(p2-o['target']));errs.append(e);all_err.append(e)
            if 'ear' not in o['name'] and 'jaw_angle' not in o['name'] and 'brow' not in o['name']:high.append(e)
        ss=[o for o in silhouettes(vertices) if o['view']==vi];se=[]
        for o in ss:
            p2=project((np.array(o['weights'])@vertices[o['ids']])[None],vi)[0];se.append(abs(p2[0]-o['target'][0]));sils+=se[-1:]
        metrics.append({'view':view['name'],'count':len(errs),'landmark_rmse_px':float(np.sqrt(np.mean(np.square(errs)))),'silhouette_rmse_px':float(np.sqrt(np.mean(np.square(se))))})
    aggregate={'landmark_count':len(all_err),'landmark_rmse_px':float(np.sqrt(np.mean(np.square(all_err)))),'high_confidence_feature_rmse_px':float(np.sqrt(np.mean(np.square(high)))),'silhouette_samples':len(sils),'silhouette_rmse_px':float(np.sqrt(np.mean(np.square(sils)))),'reference_tile_px':512,'residual_max_mm':float(np.linalg.norm(offsets,axis=1).max()*1000)}
    fit.update({'displacementFile':'fitted-displacement.bin','textureFile':'skin-reference.jpg','metrics':metrics,'aggregateMetrics':aggregate,'fitMethod':fit['fitMethod']+' Followed by a small smooth 3D residual sculpt shared by all views.','accuracy':'Image landmark/silhouette fitting measured at 512x512. This is not a photometric pixel-identity guarantee. Source views are not calibrated captures.'})
    (out/'fitted.json').write_text(json.dumps(fit,ensure_ascii=False,indent=2));vertices.astype('<f4').tofile(out/'fitted-vertices.bin');offsets.astype('<f4').tofile(out/'fitted-displacement.bin');shutil.copy2(src/'observations.json',out/'observations.json')
    lm=(vertices[d['landmark_indices']]*d['landmark_weights'][...,None]).sum(1);proj=np.array([project(lm,vi) for vi in range(6)])
    np.savez(out/'texture_inputs.npz',vertices=vertices.astype(np.float32),cameras=cameras,scales=scales,translations=translations,projected68=proj)
    (out/'residual-controls.json').write_text(json.dumps({'centers':centers.tolist(),'radius':radii.tolist(),'offsets_mm':sol.tolist()}))
    print(json.dumps(aggregate,indent=2),flush=True)

if __name__=='__main__':main()
