"""Fit Google GNM Head geometry to a six-view contact sheet.

Uses the official GNM identity/expression bases with alternating regularized
linear shape solves and weak-perspective camera solves. Silhouettes use exact
mesh-edge scanline intersections. No photo is placed in the rendered scene.
All inputs/outputs are explicit paths; upstream assets are Apache-2.0.
"""
import argparse, json, pathlib, math
import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import solve


def rotation(yaw, pitch, roll):
    c,s=np.cos(yaw),np.sin(yaw)
    a,b=np.cos(pitch),np.sin(pitch)
    e,f=np.cos(roll),np.sin(roll)
    ry=np.array([[c,0,-s],[0,1,0],[s,0,c]])
    rx=np.array([[1,0,0],[0,a,-b],[0,b,a]])
    rz=np.array([[e,-f,0],[f,e,0],[0,0,1]])
    return rz@rx@ry


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--prior',required=True)
    ap.add_argument('--reference',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--mediapipe')
    ap.add_argument('--correspondence')
    ap.add_argument('--iterations',type=int,default=22)
    args=ap.parse_args()
    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
    d=np.load(args.model)
    template=d['template'].astype(float)
    prior=np.array(json.load(open(args.prior))['identity'])
    ref=json.load(open(args.reference))
    views=ref['views']
    ni=170
    expr_ids=np.r_[np.arange(0,8),np.arange(100,108),np.arange(200,212)]
    ib=(d['identity_basis'][:ni].astype(float)*d['identity_scales'][:ni,None]).reshape(ni,-1,3)
    eb=(d['expression_basis'][expr_ids].astype(float)*d['expression_scales'][expr_ids,None]).reshape(len(expr_ids),-1,3)
    # Keep the eye/teeth identity prior fixed. Head identity remains optimizable.
    fixed=(d['identity_basis'][ni:].astype(float)*d['identity_scales'][ni:,None]).T@prior[ni:]
    template=template+fixed.reshape(-1,3)
    basis=np.concatenate([ib,eb],axis=0)
    params=np.r_[prior[:ni],np.zeros(len(expr_ids))]
    prior_params=params.copy()
    nv=len(template); nd=len(params)
    lidx=d['landmark_indices'];lw=d['landmark_weights']
    basev=template+np.einsum('d,dvc->vc',params,basis)
    skin=np.where(d['component_id']==0)[0]
    faces=d['triangles'];sf=faces[np.all(d['component_id'][faces]==0,axis=1)]
    edges=np.unique(np.sort(np.concatenate([sf[:,[0,1]],sf[:,[1,2]],sf[:,[2,0]]]),axis=1),axis=0)

    def landmark(k): return (lidx[k].tolist(),lw[k].tolist())
    def average(keys):
        ids=[];ww=[]
        for k in keys:
            ii,w=landmark(k);ids+=ii;ww += (np.array(w)/len(keys)).tolist()
        return ids,ww
    def vertex(idx):return [int(idx)],[1.]
    def nearest(xyz,mask=None):
        q=skin if mask is None else skin[mask[skin]]
        j=q[np.argmin(np.linalg.norm(basev[q]-xyz,axis=1))];return vertex(j)
    def ear(side,part):
        x=basev[:,0]*side
        mask=(x>.077)&(basev[:,1]>.235)&(basev[:,1]<.307)&(basev[:,2]>-.01)&(basev[:,2]<.04)
        q=skin[mask[skin]]
        if part=='top': j=q[np.argmax(basev[q,1])]
        elif part=='bottom':j=q[np.argmin(basev[q,1])]
        else:return nearest([side*.080,.275,.015],mask)
        return vertex(j)
    pupils={}
    for side,name in [(-1,'left'),(1,'right')]:
        q=np.where((d['material_id']==6)&(basev[:,0]*side>0))[0]
        pupils[name]=(q.tolist(),(np.ones(len(q))/len(q)).tolist())
    feature={
      'chin':landmark(8),'nose_tip':landmark(30),'subnasale':landmark(33),
      'nose_root':landmark(27),'nose_base':average([31,35]),
      'eye_outer_screen_left':landmark(36),'eye_inner_screen_left':landmark(39),
      'eye_inner_screen_right':landmark(42),'eye_outer_screen_right':landmark(45),
      'eye_center_screen_left':pupils['left'],'eye_center_screen_right':pupils['right'],
      'brow_peak_screen_left':average([18,19]),'brow_peak_screen_right':average([24,25]),
      'nose_wing_screen_left':landmark(31),'nose_wing_screen_right':landmark(35),
      'mouth_corner_screen_left':landmark(48),'mouth_corner_screen_right':landmark(54),
      'lip_upper_center':landmark(51),'lip_upper_tip':landmark(51),
      'lip_lower_center':landmark(57),'lip_lower_tip':landmark(57),
      'lip_seam_center':average([62,66]),'lip_seam':average([62,66]),
      'jaw_angle_screen_left':landmark(5),'jaw_angle_screen_right':landmark(13),
      'ear_top_screen_left':ear(-1,'top'),'ear_bottom_screen_left':ear(-1,'bottom'),
      'ear_top_screen_right':ear(1,'top'),'ear_bottom_screen_right':ear(1,'bottom'),
    }
    chinmask=(np.abs(basev[:,0])<.006)&(basev[:,1]>.195)&(basev[:,1]<.212)
    q=skin[chinmask[skin]];feature['chin_front']=vertex(q[np.argmax(basev[q,2])])
    mp=None
    if args.mediapipe and pathlib.Path(args.mediapipe).exists():
        mp=json.load(open(args.mediapipe))
    semantic_mp={'chin':152,'nose_tip':4,'subnasale':2,
      'eye_outer_screen_left':33,'eye_inner_screen_left':133,
      'eye_inner_screen_right':362,'eye_outer_screen_right':263,
      'eye_center_screen_left':468,'eye_center_screen_right':473,
      'nose_wing_screen_left':98,'nose_wing_screen_right':327,
      'mouth_corner_screen_left':61,'mouth_corner_screen_right':291,
      'lip_upper_center':0,'lip_lower_center':17,'lip_seam_center':13}
    static=[]
    for vi,v in enumerate(views):
        side=1 if vi in [1,2] else -1
        f=feature.copy();f['ear_top']=ear(side,'top');f['ear_bottom']=ear(side,'bottom');f['ear_center']=ear(side,'center')
        f['eye_center']=pupils['right' if side==1 else 'left']
        f['jaw_angle']=landmark(13 if side==1 else 5)
        if vi==3:
            for suffix in ['top','bottom']:
                f['ear_'+suffix+'_screen_left']=ear(1,suffix)
                f['ear_'+suffix+'_screen_right']=ear(-1,suffix)
        for name,target in v['manual_landmarks_px'].items():
            if name not in f:continue
            ids,w=f[name];weight=1.4
            if 'ear' in name:weight=.65
            if 'jaw_angle' in name:weight=.35
            if 'brow' in name:weight=.55
            kind='manual'
            if mp is not None and vi in [0,1,5] and mp[vi]['landmarks'] and name in semantic_mp:
                target=mp[vi]['landmarks'][semantic_mp[name]][:2];kind='mediapipe_semantic'
            static.append({'view':vi,'name':name,'ids':ids,'weights':w,'target':target,'weight':weight,'axes':[1.,1.],'kind':kind})
    # Optional MediaPipe adds precisely traced eyelid/lip surfaces, not its z
    # estimate. Use internal features only; silhouette gets its own treatment.
    if args.mediapipe and pathlib.Path(args.mediapipe).exists() and args.correspondence:
        corr=json.load(open(args.correspondence))
        mpmap=dict(zip(corr['landmarks'],corr['vertices']))
        wanted=[33,160,158,133,153,144,362,385,387,263,373,380,
                61,40,37,0,267,270,291,321,314,17,84,91,78,81,13,311,308,402,14,178,
                168,6,197,4,98,97,2,326,327]
        for vi in [0,1,5]:
            if not mp[vi]['landmarks']:continue
            pts=mp[vi]['landmarks']
            for k in wanted:
                if k not in mpmap:continue
                static.append({'view':vi,'name':'mp_'+str(k),'ids':[mpmap[k]],'weights':[1.],'target':pts[k][:2],'weight':.6,'axes':[1.,1.],'kind':'mediapipe'})

    cameras=[]
    for vi,v in enumerate(views):
        yaw=-np.deg2rad(v['face_direction_yaw_estimate_deg'])
        if vi==3:yaw=np.pi
        crown=np.array(v['manual_landmarks_px']['crown'])
        cy=v['manual_landmarks_px'].get('chin',[0,380])[1]
        scale=(cy-crown[1])/(basev[:,1].max()-basev[lidx[8],1]@lw[8])
        r=rotation(yaw,0,0);nt=basev[lidx[30]].T@lw[30]
        tx=v['manual_landmarks_px'].get('nose_tip',crown)[0]-scale*(r@nt)[0] if vi!=3 else crown[0]
        ty=crown[1]+scale*basev[:,1].max()
        cameras.append(np.array([yaw,0.,0.,np.log(scale),tx,ty]))
    cameras=np.array(cameras)
    yaw0=cameras[:,0].copy()

    def project(v,cam):
        r=rotation(*cam[:3]);q=v@r.T;s=np.exp(cam[3]);return q[:,:2]*[s,-s]+cam[4:6]

    def obs_data(obs):
        a=np.array([np.array(o['weights'])@template[o['ids']] for o in obs])
        b=np.array([np.einsum('i,dic->cd',o['weights'],basis[:,o['ids']]) for o in obs])
        tar=np.array([o['target'] for o in obs]);w=np.array([o['weight'] for o in obs]);ax=np.array([o['axes'] for o in obs])
        vis=np.array([o['view'] for o in obs]);return a,b,tar,w,ax,vis

    def silhouette_obs(vertices):
        obs=[]
        for vi,v in enumerate(views):
            pp=project(vertices,cameras[vi]);a=pp[edges[:,0]];b=pp[edges[:,1]]
            for y,xmin,xmax in v['foreground_rows_y_xmin_xmax'][::2]:
                if y<44 or y>428:continue
                crossing=((a[:,1]<=y)&(b[:,1]>y))|((b[:,1]<=y)&(a[:,1]>y))
                ei=np.where(crossing)[0]
                if len(ei)<2:continue
                t=(y-a[ei,1])/(b[ei,1]-a[ei,1]);x=a[ei,0]+t*(b[ei,0]-a[ei,0])
                for which,target in [('left',xmin),('right',xmax)]:
                    k=np.argmin(x) if which=='left' else np.argmax(x);e=edges[ei[k]]
                    obs.append({'view':vi,'name':'silhouette_'+which,'ids':e.tolist(),'weights':[1-t[k],t[k]],'target':[target,y],'weight':.36 if y>320 else .5,'axes':[1.,1.],'kind':'silhouette'})
            # Crown height is a geometry observation, x is not: a broad smooth
            # cranium can have several almost-equivalent maximum-y vertices.
            k=skin[np.argmin(pp[skin,1])]
            obs.append({'view':vi,'name':'crown','ids':[int(k)],'weights':[1.], 'target':v['manual_landmarks_px']['crown'],'weight':2.,'axes':[0.,1.],'kind':'crown'})
        return obs

    def diagnostics(vertices):
        a,b,tar,w,ax,vis=obs_data(static);pts=a+np.einsum('ncd,d->nc',b,params)
        rows=[]
        for vi,v in enumerate(views):
            k=vis==vi;delta=project(pts[k],cameras[vi])-tar[k]
            rows.append({'view':v['name'],'count':int(k.sum()),'landmark_rmse_px':float(np.sqrt(np.mean(np.sum(delta**2,axis=1)))) if k.any() else None})
        return rows

    history=[]
    for it in range(args.iterations):
        vertices=template+np.einsum('d,dvc->vc',params,basis)
        obs=static+silhouette_obs(vertices)
        a,b,tar,w,ax,vis=obs_data(obs)
        if it<2:w[np.array([o['kind']=='silhouette' for o in obs])]*=.5
        # Alternate the exact linear shape step and independent camera solves.
        aa=[];bb=[]
        for vi in range(6):
            k=vis==vi;r=rotation(*cameras[vi,:3]);s=np.exp(cameras[vi,3]);p=r[:2]*np.array([[s],[-s]])
            mat=np.einsum('ac,ncd->nad',p,b[k]);rhs=tar[k]-a[k]@p.T-cameras[vi,4:6]
            weights=w[k,None]*ax[k]
            # Huber-like reweighting stops a mismatched landmark taking the
            # entire identity off manifold.
            delta=np.linalg.norm(np.einsum('nad,d->na',mat,params)-rhs,axis=1)
            weights*=np.minimum(1.,12./np.maximum(delta,1e-6))[:,None]
            aa.append((mat*weights[:,:,None]).reshape(-1,nd));bb.append((rhs*weights).ravel())
        aa=np.vstack(aa);bb=np.concatenate(bb)
        # Coefficients measured in standard deviations. Tail constraints are
        # stronger because sparse photographs do not determine small anatomy.
        reg=np.r_[np.linspace(1.5,4.,ni),np.ones(len(expr_ids))*7.]
        normal=aa.T@aa+np.diag(reg**2)
        proposal=solve(normal,aa.T@bb+reg**2*prior_params,assume_a='pos')
        proposal[:ni]=np.clip(proposal[:ni],-3.5,3.5)
        proposal[ni:]=np.clip(proposal[ni:],-1.5,1.5)
        params=.65*proposal+.35*params
        pts=a+np.einsum('ncd,d->nc',b,params)
        for vi in range(6):
            k=vis==vi
            def fun(cam):
                rr=((project(pts[k],cam)-tar[k])*w[k,None]*ax[k]).ravel()
                return np.r_[rr,(cam[0]-yaw0[vi])*6.,cam[1]*8.,cam[2]*35.]
            yr=.105 if vi in [2,4] else (.052 if vi in [0,3] else .35)
            lo=[yaw0[vi]-yr,-.2,-.07,np.log(1100),-100,450]
            hi=[yaw0[vi]+yr,.2,.07,np.log(2400),650,1000]
            fit=least_squares(fun,cameras[vi],bounds=(lo,hi),loss='soft_l1',f_scale=6.,max_nfev=50)
            cameras[vi]=fit.x
        diag=diagnostics(vertices);mean=np.mean([r['landmark_rmse_px'] for r in diag if r['landmark_rmse_px'] is not None]);history.append(float(mean))
        print('iter',it,'mean landmark RMS',round(mean,3),'yaw',np.round(np.rad2deg(cameras[:,0]),1).tolist(),flush=True)
        if it in [3,9,args.iterations-1]:
            save(it,template,basis,params,cameras,diag,history,prior,expr_ids,d,views,out,static)


def save(it,template,basis,params,cameras,diag,history,prior,expr_ids,d,views,out,obs):
    vertices=template+np.einsum('d,dvc->vc',params,basis)
    identity=prior.copy();identity[:170]=params[:170]
    expression=np.zeros(383);expression[expr_ids]=params[170:]
    rotations=np.array([rotation(*c[:3]) for c in cameras])
    scales=np.exp(cameras[:,3]);translations=cameras[:,4:6]
    lm=(vertices[d['landmark_indices']]*d['landmark_weights'][...,None]).sum(1)
    proj=np.array([(lm@r.T)[:,:2]*[s,-s]+t for r,s,t in zip(rotations,scales,translations)])
    report={
      'model':'Google GNM Head 3.0','source':'google/GNM + google/xrblocks',
      'fitMethod':'Regularized GNM PCA identity/expression fitting to manual image landmarks and six silhouette constraints; independent orthographic cameras.',
      'identity':identity.tolist(),'expression':expression.tolist(),'iteration':it,
      'verticesFile':'fitted-vertices.bin','vertexCount':len(vertices),'hair':False,
      'cameraConvention':'q = R @ position; pixel = [scale*q.x+tx, -scale*q.y+ty]; R rows are right, up, toward camera. Meters and 512x512 reference tiles.',
      'cameras':[{'name':v['name'],'yaw':float(c[0]),'pitch':float(c[1]),'roll':float(c[2]),'scale':float(s),'tx':float(t[0]),'ty':float(t[1]),'R':r.tolist()} for v,c,r,s,t in zip(views,cameras,rotations,scales,translations)],
      'metrics':diag,'optimizationHistory':history,
      'accuracy':'Measured landmark error only; pixel-level identity is not established. Photo-derived appearance contains baked illumination.'
    }
    (out/'fitted.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    vertices.astype('<f4').tofile(out/'fitted-vertices.bin')
    np.savez(out/'texture_inputs.npz',vertices=vertices.astype(np.float32),cameras=rotations,scales=scales,translations=translations,projected68=proj)
    (out/'observations.json').write_text(json.dumps(obs,ensure_ascii=False))

if __name__=='__main__':main()
