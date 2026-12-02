#!/usr/bin/env python3
"""Copy the selected negative-X final jaw surface through a face-centered plane.

This mirrors actual fitted positions, not residuals or a photo. The official
skin topology has a verified exact involution. The donor core is preserved
except for a narrow center join, and a frozen C2 region joins the recipient to
the protected lip, ear, upper face and lower neck. No asymmetric-photo refit.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.sparse import coo_matrix,diags,load_npz,eye
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from scipy.interpolate import LinearNDInterpolator,NearestNDInterpolator,RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from correct_oral_clearance import oral_faces
from refine_chin_sections_v6 import native_exterior_uv


def c2(x):
    x=np.clip(x,0,1);return x**3*(10+x*(-15+6*x))


def reflection(v,plane):
    out=v.copy();out[:,0]=2*plane-out[:,0];return out


def displacement_stats(delta,ids=None):
    """Report the full declared set and its changed subset, without selection bias."""
    value=np.asarray(delta if ids is None else delta[ids],float)
    distance=np.linalg.norm(value,axis=1)*1000
    changed=distance>1e-6
    def summary(d):
        return {'count':len(d),'rmse':float(np.sqrt(np.mean(d*d))) if len(d) else 0.,
                'median':float(np.median(d)) if len(d) else 0.,
                'p95':float(np.percentile(d,95)) if len(d) else 0.,
                'max':float(np.max(d)) if len(d) else 0.}
    return {'units':'mm','all':summary(distance),'changed_above_1nm':summary(distance[changed])}


def mirror_map(n):
    p=np.arange(n);p[:6128]+=6128;p[6128:12256]-=6128
    return p


def check_topology(d,p):
    records={}
    for key in ['triangles','quads']:
        f=d[key];f=f[np.all(d['component_id'][f]==0,axis=1)];lookup={tuple(sorted(map(int,t))):t for t in f}
        missing=0;orientation=0
        for face in p[f]:
            other=lookup.get(tuple(sorted(map(int,face))))
            if other is None:missing+=1;continue
            reverse=face[::-1]
            if not any(np.array_equal(np.roll(reverse,k),other)for k in range(len(face))):orientation+=1
        records[key]={'count':len(f),'missing_mirror_faces':missing,'incorrect_reversed_winding':orientation}
        if missing or orientation:raise ValueError('Official mirror topology verification failed')
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['baseline','model','subdivision','out']:parser.add_argument('--'+key,required=True)
    parser.add_argument('--center-band-mm',type=float,default=8.)
    parser.add_argument('--protected-transition-mm',type=float,default=10.)
    parser.add_argument('--center-fairing-band-mm',type=float,default=0.)
    parser.add_argument('--ear-transition-fairing',action='store_true')
    args=parser.parse_args();src=Path(args.baseline);sub=Path(args.subdivision);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    base=np.fromfile(src/'fitted-vertices.bin',np.float32).reshape(-1,3).astype(float);n=len(base);d=dict(np.load(args.model));skin=d['component_id']==0;p=mirror_map(n);topology_check=check_topology(d,p)
    top0=dict(np.load(sub/'topology_l0.npz'));uv,exterior,oral0=native_exterior_uv(top0,n);mid=np.arange(12256,12466)
    plane_ids=mid[(base[mid,1]>=.218)&(base[mid,1]<=.290)&(base[mid,2]>.090)&exterior[mid]&~np.isin(mid,oral0)]
    plane=float(np.median(base[plane_ids,0]));S2=load_npz(sub/'stencil_l2.npz');top2=dict(np.load(sub/'topology_l2.npz'));surf0=S2@base
    # Build protection from the actual subdivided mouth, not broad GNM regions.
    uv2=top2['render_uv'];lip_uv=(uv2[:,0]>.425)&(uv2[:,0]<.575)&(uv2[:,1]>.449)&(uv2[:,1]<.505)&(top2['component_id'][top2['render_to_vertex']]==0)
    lip2=np.unique(top2['render_to_vertex'][np.flatnonzero(lip_uv)])
    oral_mask=oral_faces(uv2,top2['render_triangles'],top2['render_triangle_material']);oral2=np.unique(top2['render_to_vertex'][top2['render_triangles'][oral_mask]])
    ear_region=((np.abs(surf0[:,0]-plane)>.064)&(surf0[:,1]>.228)&(surf0[:,2]<.028))
    # Include the thin root in front of the ear. Its folded native atlas patch
    # can reverse a tiny L2 face under a sub-millimeter cheek-blend movement.
    # This is a protected ear/temple connection, outside the mandibular core.
    ear_region|=(np.abs(surf0[:,0]-plane)>.055)&(surf0[:,1]>.242)&(surf0[:,2]<.060)
    ear2=np.flatnonzero((top2['component_id']==0)&ear_region)
    upper2=np.flatnonzero((top2['component_id']==0)&(surf0[:,1]>.260))
    mouth_controls=np.unique(np.r_[S2[lip2].indices,S2[oral2].indices])
    protected=np.unique(np.r_[mouth_controls,S2[ear2].indices,S2[upper2].indices]);protected=protected[protected<12466];protected=np.unique(np.r_[protected,p[protected]])
    # Symmetric edge lengths and paired distance masks make the support fixed
    # before editing, identical on donor and recipient, and independent of view.
    q=top0['quads'];q=q[np.all(skin[q],axis=1)];edges=np.unique(np.sort(np.concatenate([q[:,[0,1]],q[:,[1,2]],q[:,[2,3]],q[:,[3,0]]]),axis=1),axis=0)
    length=.5*(np.linalg.norm(base[edges[:,0]]-base[edges[:,1]],axis=1)+np.linalg.norm(base[p[edges[:,0]]]-base[p[edges[:,1]]],axis=1))
    graph=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(12466,12466)).tocsr()
    protection_distance=dijkstra(graph,directed=False,indices=protected,min_only=True)
    mouth_distance=dijkstra(graph,directed=False,indices=np.unique(np.r_[mouth_controls,p[mouth_controls]]),min_only=True)
    center_distance=dijkstra(graph,directed=False,indices=mid,min_only=True)
    ideal=base.copy();ideal[:6128]=reflection(base[p[:6128]],plane);ideal[mid,0]=plane
    xyz=ideal*1000;x=np.abs(xyz[:,0]-plane*1000);y=xyz[:,1];z=xyz[:,2]
    raw=c2((y-170)/35)*c2((260-y)/25)*c2((z+15)/30)*c2((78-x)/18)*skin*exterior
    raw[:6128]=raw[p[:6128]];raw[mid]=c2((y[mid]-170)/35)*c2((260-y[mid])/25)*c2((z[mid]+15)/30)
    region=raw.copy();region[:12466]*=c2(protection_distance/(args.protected_transition_mm*.001));region[protected]=0
    region[:6128]=region[p[:6128]]
    # Harmonic extension of the midline x correction into the donor center band.
    # Multiplying by the quintic band makes the outer join C2; the central
    # controls are projected onto the plane where the jaw mask is one.
    band=np.zeros(n);band[:12466]=c2((args.center_band_mm*.001-center_distance)/(args.center_band_mm*.001))
    donors=np.arange(6128,12256);unknown=donors[center_distance[donors]<args.center_band_mm*.001]
    w=1/np.maximum(length,1e-5);adj=coo_matrix((np.r_[w,w],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(12466,12466)).tocsr();L=diags(np.asarray(adj.sum(1)).ravel())-adj
    field=np.zeros(n);field[mid]=plane-base[mid,0]
    if len(unknown):field[unknown]=spsolve(L[unknown][:,unknown].tocsc(),-(L[unknown]@field[:12466]))
    donor_corrected=base.copy();donor_corrected[donors,0]+=region[donors]*band[donors]*field[donors]
    result=donor_corrected.copy();result[mid,0]+=region[mid]*(plane-base[mid,0]);target=reflection(donor_corrected[p[:6128]],plane)
    result[:6128]+=region[:6128,None]*(target-base[:6128])
    result[protected]=base[protected];result[~skin]=base[~skin]
    center_fairing=np.zeros_like(result);fair_band=np.zeros(n)
    if args.center_fairing_band_mm>0:
        # The old midline can be displaced7.5mm. Merely translating X inside a
        # narrow strip leaves a rapid Y/Z tangent change when that strip ends.
        # Fair the actual symmetric surface graph (not a displacement-only
        # Laplacian), then transfer the identical correction to its paired side.
        S1=load_npz(sub/'stencil_l1.npz');top1=dict(np.load(sub/'topology_l1.npz'));sv=S1@result;tri1=top1['triangles'];normal=np.zeros_like(sv);fn=np.cross(sv[tri1[:,1]]-sv[tri1[:,0]],sv[tri1[:,2]]-sv[tri1[:,0]])
        for k in range(3):np.add.at(normal,tri1[:,k],fn)
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-20);direction=np.array([0,-1,1])/np.sqrt(2)
        x1=(sv[:,0]-plane)*1000;t1=(sv[:,1]+sv[:,2])*1000/np.sqrt(2);h1=(sv[:,2]-sv[:,1])*1000/np.sqrt(2)
        sample=(top1['component_id']==0)&(x1<=0)&(x1>-45)&(sv[:,1]>.145)&(sv[:,1]<.242)&(sv[:,2]>.025)&(normal@direction>.15)
        xx=np.r_[x1[sample],-x1[sample]];tt=np.tile(t1[sample],2);hh=np.tile(h1[sample],2)
        gx=np.arange(-45,45.01,.5);gt=np.arange(120,275.01,.5);X,T=np.meshgrid(gx,gt);points=np.c_[xx,tt]
        H=LinearNDInterpolator(points,hh)(X,T);missing=~np.isfinite(H);H[missing]=NearestNDInterpolator(points,hh)(X[missing],T[missing]);smooth=gaussian_filter(H,sigma=[5/.5,3.5/.5],mode='nearest')
        xn=(result[:,0]-plane)*1000;tn=(result[:,1]+result[:,2])*1000/np.sqrt(2);hn=(result[:,2]-result[:,1])*1000/np.sqrt(2)
        target_h=RegularGridInterpolator((gt,gx),smooth,bounds_error=False,fill_value=None)(np.c_[tn,xn])
        width=args.center_fairing_band_mm*.001;fair_band[:12466]=c2((width-center_distance)/max(width-.008,.001))
        delta_h=region*fair_band*(target_h-hn);delta_h*=min(1.,2.0/max(np.max(np.abs(delta_h[np.r_[donors,mid]])),1e-20))
        center_fairing[donors]=delta_h[donors,None]*direction[None]*.001;center_fairing[mid]=delta_h[mid,None]*direction[None]*.001
        center_fairing[:6128]=center_fairing[p[:6128]];center_fairing[protected]=0;center_fairing[~skin]=0
        result+=center_fairing
    ear_fairing=np.zeros_like(result);ear_fairing_ids=np.array([],int)
    if args.ear_transition_fairing:
        # Fix the exact donor-copy core and actual ear surface. Only the outer
        # recipient cheek/ear join is free. Fair actual XYZ positions so a
        # smooth blend weight cannot hide a geometric shoulder at the boundary.
        bx=base[:,0]*1000;by=base[:,1]*1000;bz=base[:,2]*1000
        local=c2((bx-35)/10)*c2((by-210)/12)*c2((260-by)/10)*c2((90-bz)/20)*skin
        ear_fairing_ids=np.flatnonzero((np.arange(n)<6128)&(region>1e-6)&(region<1-1e-8)&(local>.01)&~np.isin(np.arange(n),protected))
        degree=np.asarray(adj.sum(1)).ravel();Ln=eye(12466,format='csr')-diags(1/np.maximum(degree,1e-20))@adj
        A=Ln[:,ear_fairing_ids];W=local[:12466]+.15
        screen=.05+2*((1-local[ear_fairing_ids])/np.maximum(local[ear_fairing_ids],.02))**2
        K=(A.T@diags(W)@A+diags(screen)).tocsc();rhs=-(A.T@(W[:,None]*(Ln@(result[:12466]*1000))))
        move=spsolve(K,rhs);move*=min(1.,1.5/max(np.linalg.norm(move,axis=1).max(),1e-20));ear_fairing[ear_fairing_ids]=move*.001
        result+=ear_fairing
    result=result.astype('<f4');delta=result.astype(float)-base
    old=np.fromfile(src/'fitted-displacement.bin',np.float32).reshape(-1,3).astype(float);(old+delta).astype('<f4').tofile(out/'fitted-displacement.bin');result.tofile(out/'fitted-vertices.bin');(base-old).astype('<f4').tofile(out/'native-vertices.bin')
    fit=json.load(open(src/'fitted.json'));(out/'fitted.json').write_text(json.dumps(fit,indent=2));(out/'observations.json').write_text((src/'texture-observations.json').read_text())
    np.savez_compressed(out/'texture_inputs.npz',vertices=result,cameras=np.array([c['R']for c in fit['cameras']]),scales=np.array([c['scale']for c in fit['cameras']]),translations=np.array([[c['tx'],c['ty']]for c in fit['cameras']]))
    mirror_weight=np.zeros(n);mirror_weight[:6128]=region[:6128];strict_core=(region>1-1e-8)&skin
    np.savez_compressed(out/'jaw-support.npz',native_pair=p,planeXMetres=plane,native_mirror_weight=mirror_weight,raw_region_weight=raw,region_weight=region,strict_core=strict_core,center_band=band,center_fairing_band=fair_band,center_fairing_delta=center_fairing,ear_fairing_delta=ear_fairing,ear_fairing_ids=ear_fairing_ids,center_distance_m=np.r_[center_distance,np.zeros(n-12466)],mouth_distance_m=np.r_[mouth_distance,np.zeros(n-12466)],protection_distance_m=np.r_[protection_distance,np.zeros(n-12466)],protected_native=protected,lip_surface_l2=lip2,oral_surface_l2=oral2,ear_surface_l2=ear2,upper_face_l2=upper2,plane_anchor_indices=plane_ids,delta=delta.astype(np.float32))
    geometry={}
    for level in [0,1,2]:
        S=eye(n,format='csr')if level==0 else load_npz(sub/f'stencil_l{level}.npz');top=top0 if level==0 else dict(np.load(sub/f'topology_l{level}.npz'));tri=top['triangles'];comp=d['component_id']if level==0 else top['component_id'];tri=tri[np.all(comp[tri]==0,axis=1)];b=S@base;v=S@result
        nb=np.cross(b[tri[:,1]]-b[tri[:,0]],b[tri[:,2]]-b[tri[:,0]]);nn=np.cross(v[tri[:,1]]-v[tri[:,0]],v[tri[:,2]]-v[tri[:,0]]);a0=np.linalg.norm(nb,axis=1);a1=np.linalg.norm(nn,axis=1)
        geometry[str(level)]={'skin_triangles':len(tri),'flipped_vs_published_v6':int((np.einsum('ij,ij->i',nb,nn)<=0).sum()),'degenerate':int((a1<1e-12).sum()),'minimum_area_ratio':float((a1/a0).min())}
    dv=S2@delta;preservation={name:float(np.linalg.norm(dv[ids],axis=1).max()*1000)for name,ids in [('lip_surface_max_change_mm',lip2),('oral_surface_max_change_mm',oral2),('ear_surface_max_change_mm',ear2),('upper_face_max_change_mm',upper2)]}
    donors_core=donors[strict_core[donors]&(band[donors]==0)&(fair_band[donors]==0)];recipient_core=np.arange(6128)[strict_core[:6128]];mirror_error=np.linalg.norm(result[recipient_core]-reflection(result[p[recipient_core]],plane),axis=1)*1000
    report={'baseline':'published-v6','baseline_commit':'a7189ca3f255c7e300ef58e2c1b595651d2e1d36','method':__doc__,'parameters':vars(args),'donor':'negative canonical X, native6128..12255','recipient':'positive canonical X, native0..6127','planeXMetres':plane,'plane_definition':'Median X of49 exterior midline controls at Y218..290mm and Z>90mm, excluding oral lining. Fixed canonical x normal; the bent chin/neck midline is not used.','plane_anchor_count':len(plane_ids),'topology':topology_check,'geometry':geometry,'preservation':preservation,'donor_core_outside_center_count':len(donors_core),'donor_core_outside_center_max_change_mm':float(np.linalg.norm(delta[donors_core],axis=1).max()*1000),'recipient_strict_core_count':len(recipient_core),'strict_core_mirror_error_mm':{'max':float(mirror_error.max()),'rmse':float(np.sqrt(np.mean(mirror_error**2)))},'center_band_m':args.center_band_mm*.001,'mouth_transition_m':args.protected_transition_mm*.001,'incremental_displacement_mm':dict(zip(['median','p95','max'],map(float,np.percentile(np.linalg.norm(delta,axis=1)*1000,[50,95,100])))),'vertices_sha256':hashlib.sha256((out/'fitted-vertices.bin').read_bytes()).hexdigest(),'source_photo_error_policy':'Photo landmark/profile cameras retained for documentation only; asymmetric source silhouettes are not refitted or presented as symmetry constraints.'}
    report['baseline_vertices_sha256']=hashlib.sha256((src/'fitted-vertices.bin').read_bytes()).hexdigest()
    report['displacement_sha256']=hashlib.sha256((out/'fitted-displacement.bin').read_bytes()).hexdigest()
    report['native_control_change']={
        'all':displacement_stats(delta),
        'full_donor_half':displacement_stats(delta,donors),
        'full_recipient_half':displacement_stats(delta,np.arange(6128)),
        'full_topological_midline':displacement_stats(delta,mid),
        'all_non_skin_components':displacement_stats(delta,np.flatnonzero(~skin))}
    report['cumulative_bind_displacement']=displacement_stats((old+delta).astype(np.float32))
    report['center_yz_fairing']={
        'method':'Even reflection of the actual donor L1 graph in a diagonal underchin chart; Gaussian graph fairing; same Y/Z correction transferred to the paired recipient.',
        'coordinate_x_preserved_by_this_stage':True,
        'geodesic_full_weight_width_m':.008,
        'geodesic_zero_weight_width_m':args.center_fairing_band_mm*.001,
        'transverse_gaussian_sigma_m':.0035,'longitudinal_gaussian_sigma_m':.005,
        'stage_displacement':displacement_stats(center_fairing)}
    report['ear_outer_join_fairing']={
        'enabled':bool(args.ear_transition_fairing),
        'method':'Screened graph fairness of actual XYZ coordinates, only in the recipient transition outside the protected ear. Protected ear and exact mirror core are fixed.',
        'free_native_count':len(ear_fairing_ids),
        'per_stage_maximum_limit_m':.0015,
        'stage_displacement':displacement_stats(ear_fairing,ear_fairing_ids)}
    report['support_contract']={
        'file':'jaw-support.npz',
        'vertex_units':'metres',
        'native_mirror_weight':'17821 weights; canonical positive-X recipient only. Donor and non-skin zero. This is the actual copy weight before center/ear fairing.',
        'center_distance_m':'Shortest native quad-edge distance from the full 210-node topological seam, using symmetrized baseline edge lengths, not distance to a plane.',
        'C2_definition':'All blend envelopes use clipped quintic s^3(10-15s+6s^2); this describes the weight envelope, not a claim of C2 regularity at Catmull-Clark extraordinary vertices.',
        'actual_L2_protected_counts':{'lip':len(lip2),'oral':len(oral2),'ear':len(ear2),'upper_face':len(upper2)},
        'protected_native_control_count':len(protected),
        'complete_delta':'delta is final-v6 in native metre coordinates, including copy and both fairing stages.'}
    report['fixed_state']={'identity_expression_coefficients':'unchanged','all_six_cameras':'unchanged','topology_UV_and_animation':'unchanged','skin_texture':'unchanged published-v6 atlas','candidate_fitted_json':'Contains unchanged parameter/camera input; historical v6 validation fields must be replaced by the integrator with current v7 validation metadata.'}
    (out/'jaw-mirror-report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
