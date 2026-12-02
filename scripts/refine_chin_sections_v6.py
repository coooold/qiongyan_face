#!/usr/bin/env python3
"""Reconstruct the underchin as a convex transverse, smooth longitudinal graph.

The published-v5 parameters and cameras remain fixed. A low-dimensional chart
models the *actual surface*, including the mixed derivatives missed by mean-
curvature fairing. Convex transverse sections have one broad crest and cannot
retain the narrow paired ridges. A bounded smooth join preserves the face,
actual lip surface, mouth lining and non-skin components.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear,minimize
from scipy.sparse import coo_matrix,diags,eye,load_npz
from scipy.sparse.linalg import splu
from correct_oral_clearance import oral_faces
from fit_dense_multiview import protect_surface


def smoothstep(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)


def chart_basis(x,t,knots,derivative_x=0):
    b=BSpline.design_matrix(np.clip(t,knots[3],knots[-4]),knots,3).toarray()
    s=x/50.
    if derivative_x==0:p=np.array([np.ones_like(s),s,s*s]).T
    elif derivative_x==2:p=np.array([s*0,s*0,s*0+2]).T
    return (b[:,:,None]*p[:,None,:]).reshape(len(x),-1)


def native_exterior_uv(top,n):
    uv=top['render_uv'];f=top['render_triangles'];m=top['render_triangle_material'];o=oral_faces(uv,f,m)
    ids=np.unique(f[(m==0)&~o]);src=top['render_to_vertex'][ids]
    values=np.zeros((n,2));count=np.zeros(n)
    # A welded back seam has u=0 and u=1. Averaging those would incorrectly
    # locate it at front u=.5; choose an actual chart representative instead.
    values[src]=uv[ids];np.add.at(count,src,1)
    oral_ids=np.unique(top['render_to_vertex'][f[o]])
    return values,count>0,oral_ids


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['baseline','model','subdivision','out']:p.add_argument('--'+name,required=True)
    p.add_argument('--strength',type=float,default=1.)
    p.add_argument('--max-displacement-mm',type=float,default=5.)
    p.add_argument('--knot-spacing-mm',type=float,default=15.)
    p.add_argument('--lower-support-mm',type=float,default=145.)
    p.add_argument('--bound-mode',choices=['global','local'],default='global')
    a=p.parse_args();start=time.time();source=Path(a.baseline);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);sub=Path(a.subdivision)
    base=np.fromfile(source/'fitted-vertices.bin',np.float32).reshape(-1,3).astype(float);n=len(base)
    d=dict(np.load(a.model));fit=json.load(open(source/'fitted.json'));top0=dict(np.load(sub/'topology_l0.npz'))
    S2=load_npz(sub/'stencil_l2.npz');top2=dict(np.load(sub/'topology_l2.npz'));skin=d['component_id']==0
    uv,exterior,oral_ids=native_exterior_uv(top0,n)
    xyz=base*1000;xx=xyz[:,0];tt=(xyz[:,1]+xyz[:,2])/np.sqrt(2);hh=(xyz[:,2]-xyz[:,1])/np.sqrt(2)
    tri=top0['triangles'];face=np.cross(base[tri[:,1]]-base[tri[:,0]],base[tri[:,2]]-base[tri[:,0]])
    area=np.zeros(n);normal=np.zeros_like(base)
    for j in range(3):
        np.add.at(normal,tri[:,j],face);np.add.at(area,tri[:,j],np.linalg.norm(face,axis=1))
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-20)
    view=np.array([0,-1,1])/np.sqrt(2)
    selected=skin&exterior&(np.abs(xx)<60)&(xyz[:,1]>125)&(xyz[:,1]<227)&(xyz[:,2]>20)&(normal@view>.18)
    selected&=(uv[:,0]>.23)&(uv[:,0]<.77)&(uv[:,1]>.08)&(uv[:,1]<.46)
    ids=np.flatnonzero(selected)
    knots=np.r_[[120.]*4,np.arange(135.,256.,a.knot_spacing_mm),[270.]*4]
    B=chart_basis(xx[ids],tt[ids],knots);nc=B.shape[1];weights=area[ids]/np.median(area[ids])
    # Downweight the known defects, while keeping each whole cross-section.
    # This changes confidence, not a desired displacement hand-painted in 3D.
    defects=[[-9.29,201.42,77.77],[-2.22,202.79,79.78],[27.47,201.65,93.13],[0,200.58,118.43]]
    for q in defects:
        r=np.linalg.norm(xyz[ids]-q,axis=1);weights*=1-.50*np.exp(-.5*(r/5.)**2)
    gx,gt=np.meshgrid(np.linspace(-58,58,25),np.linspace(130,255,42));Dxx=chart_basis(gx.ravel(),gt.ravel(),knots,2)
    # Penalize longitudinal coefficient curvature and x/t mixed variation.
    nb=nc//3;D=np.diff(np.eye(nb),n=2,axis=0);R=np.kron(D,np.eye(3))
    # Nonnegative B-spline basis + nonpositive quadratic coefficients impose
    # transverse concavity everywhere, not merely at sparse grid samples.
    lower=np.full(nc,-np.inf);upper=np.full(nc,np.inf);upper[2::3]=0.
    matrix=np.vstack([B*np.sqrt(weights)[:,None],np.sqrt(.15)*R,np.eye(nc)*.001]);values=np.r_[hh[ids]*np.sqrt(weights),np.zeros(len(R)+nc)]
    res=lsq_linear(matrix,values,bounds=(lower,upper),tol=1e-11,max_iter=500)
    if not res.success:raise RuntimeError('Section reconstruction failed: '+res.message)
    coeff=res.x;target_h=chart_basis(xx,tt,knots)@coeff
    # The patch includes the formerly frozen chin platform, but ends before
    # the actual vermilion (v>=.457). Smooth joins avoid a new boundary fold.
    mask=smoothstep((uv[:,1]-.10)/.08)*smoothstep((.450-uv[:,1])/.045)
    mask*=smoothstep((uv[:,0]-.255)/.075)*smoothstep((.745-uv[:,0])/.075)
    mask*=smoothstep((xyz[:,1]-a.lower_support_mm)/35)*smoothstep((222.-xyz[:,1])/11.)
    mask*=smoothstep((xyz[:,2]-20.)/20.)
    mask*=skin&exterior;mask[oral_ids]=0
    # Precise actual lip/lining stencils, as opposed to whole semantic regions.
    of2=oral_faces(top2['render_uv'],top2['render_triangles'],top2['render_triangle_material'])
    lip_uv=(top2['render_uv'][:,0]>.425)&(top2['render_uv'][:,0]<.575)&(top2['render_uv'][:,1]>.449)&(top2['render_uv'][:,1]<.505)
    lip_surface=np.unique(top2['render_to_vertex'][np.flatnonzero(lip_uv)])
    oral_surface=np.unique(top2['render_to_vertex'][top2['render_triangles'][of2]])
    protected_surface=np.unique(np.r_[lip_surface,oral_surface])
    C=S2[protected_surface]
    # Variables are scalar motion along the chart normal; x and t are fixed.
    movable=np.flatnonzero(mask>1e-5);nv=len(movable);Cv=C[:,movable]
    target=a.strength*mask[movable]*(target_h[movable]-hh[movable])
    # A mild graph-gradient displacement join suppresses boundary kinks without
    # reintroducing the old mean-curvature objective into the reconstructed core.
    q=top0['quads'];q=q[np.all(skin[q],axis=1)]
    edges=np.unique(np.sort(np.concatenate([q[:,[0,1]],q[:,[1,2]],q[:,[2,3]],q[:,[3,0]]]),axis=1),axis=0)
    E=coo_matrix((np.r_[np.ones(len(edges)),-np.ones(len(edges))],(np.r_[np.arange(len(edges)),np.arange(len(edges))],np.r_[edges[:,0],edges[:,1]])),shape=(len(edges),n)).tocsr()[:,movable]
    K=eye(nv,format='csc')+.025*(E.T@E)+1e5*(Cv.T@Cv)
    scalar=splu(K.tocsc()).solve(target)
    raw_max=float(np.max(np.abs(scalar)))
    # Independent box constraints avoid shrinking the whole core because one
    # lateral or boundary control wants a larger correction. Diagonal scaling
    # keeps the precise lip equations well-conditioned in this convex QP.
    if a.bound_mode=='local':
        conditioning=np.sqrt(K.diagonal());initial=np.clip(scalar,-a.max_displacement_mm,a.max_displacement_mm)*conditioning
        def objective(z):
            s=z/conditioning;g=K@s-target
            return float(.5*s@(K@s)-target@s),g/conditioning
        boxed=minimize(objective,initial,jac=True,method='L-BFGS-B',bounds=list(zip(-a.max_displacement_mm*conditioning,a.max_displacement_mm*conditioning)),options={'ftol':1e-13,'gtol':1e-9,'maxiter':1500,'maxls':50})
        if not boxed.success:raise RuntimeError('Bounded reconstruction failed: '+boxed.message)
        scalar=boxed.x/conditioning
        bound_report={'mode':'local','iterations':boxed.nit,'message':boxed.message,'active_box_controls':int((np.abs(scalar)>a.max_displacement_mm-1e-5).sum())}
    else:
        fraction=min(1.,a.max_displacement_mm/max(raw_max,1e-20));scalar*=fraction
        bound_report={'mode':'global','fraction':fraction,'reason':'This conservative core is visually accepted; a separate C2 join and low-frequency profile compensation follow. The stronger local-box alternative was rejected because guard attenuation introduced folds.'}
    delta=np.zeros_like(base);delta[movable]=scalar[:,None]*view[None]*.001
    skin_tri=tri[np.all(skin[tri],axis=1)];guard_edges=np.unique(np.sort(np.concatenate([skin_tri[:,[0,1]],skin_tri[:,[1,2]],skin_tri[:,[2,0]]]),axis=1),axis=0)
    delta,guard=protect_surface(base,delta,d,guard_edges,a.subdivision)
    result=(base+delta).astype('<f4');old=np.fromfile(source/'fitted-displacement.bin',np.float32).reshape(-1,3).astype(float)
    displacement=(old+result.astype(float)-base).astype('<f4');result.tofile(out/'fitted-vertices.bin');displacement.tofile(out/'fitted-displacement.bin')
    (base-old).astype('<f4').tofile(out/'native-vertices.bin');(out/'fitted.json').write_text(json.dumps(fit,indent=2));(out/'observations.json').write_text((source/'texture-observations.json').read_text())
    np.savez_compressed(out/'texture_inputs.npz',vertices=result,cameras=np.array([c['R']for c in fit['cameras']]),scales=np.array([c['scale']for c in fit['cameras']]),translations=np.array([[c['tx'],c['ty']]for c in fit['cameras']]))
    np.savez_compressed(out/'reconstruction-support.npz',mask=mask,movable=movable,delta=result.astype(float)-base,lip_surface=lip_surface,oral_surface=oral_surface,coefficients=coeff,knots=knots,chart_direction=view,uv=uv)
    actual_delta=result.astype(float)-base;lp=np.linalg.norm(S2[lip_surface]@actual_delta,axis=1)*1000;op=np.linalg.norm(S2[oral_surface]@actual_delta,axis=1)*1000
    report={'baseline':'published-v5','baseline_commit':'ea14e4bc569e93206f75fc6aab5e7b1e09a9c17c','method':__doc__,'parameters':vars(a),'fit_points':len(ids),'model_coefficients':nc,'solver':{'success':res.success,'iterations':res.nit,'weighted_rms_mm':float(np.sqrt(np.average((B@coeff-hh[ids])**2,weights=weights))),'max_transverse_second_derivative':float(np.max(Dxx@coeff))},'movable_controls':nv,'raw_max_displacement_mm':raw_max,'bound':bound_report,'guard':guard,'displacement_mm':dict(zip(['median','p95','max'],map(float,np.percentile(np.linalg.norm(actual_delta,axis=1)*1000,[50,95,100])))),'actual_lip_surface_change_mm':{'count':len(lp),'max':float(lp.max()),'p95':float(np.percentile(lp,95))},'actual_oral_surface_change_mm':{'count':len(op),'max':float(op.max())},'duration_seconds':time.time()-start}
    (out/'chin-section-reconstruction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
