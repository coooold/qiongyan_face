#!/usr/bin/env python3
"""Preserve the accepted eyelid closure trajectory after whole-globe calibration.

The production 1.3 mm closure field is centred on the iris. Moving the globe can
move that centre across a lid control and reverse Math.sign's upper/lower label.
This corrective cancels only the field change relative to the frozen v17 lids;
it does not move neutral skin or inflate it by a camera-space depth-gap estimate.
Actual production geometry is exported separately and independently audited.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import shutil

import numpy as np
from scipy.sparse import coo_matrix, diags, eye, vstack
from scipy.optimize import lsq_linear

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'scripts/data/v18/baseline-v17'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def mesh(path): return np.fromfile(path,'<f4').reshape(-1,3).astype(float)


def closure_field(rest, model):
    centers = np.array([rest[(model['component_id']==cid)&(model['material_id']==6)].mean(axis=0) for cid in (1,2)])
    center = centers[np.where(rest[:,0]>0,0,1)]
    mask = (model['component_id']==0)&np.isin(model['region_id'],[6,7])
    local = np.exp(-((rest[:,0]-center[:,0])/.013)**2)*np.exp(-((rest[:,1]-center[:,1])/.009)**2)
    field = np.zeros(len(rest))
    field[mask] = -np.sign(rest[mask,1]-center[mask,1])*.0013*local[mask]
    return field, centers, mask, np.sign(rest[:,1]-center[:,1])


def close_medial_gap(rest, model, path):
    """Close a measured narrow medial seam with a smooth upper-lid Y field.

    Lower ray hits are the deep wet return surface, not the opposing dry rim.
    Only the forward upper rim closes; no ray-depth value becomes a Z shift.
    """
    source=read(path)
    rows=[r for r in source['constraints'] if r['edge']=='upper' and r['component']==1]
    seeds=np.unique(np.concatenate([r['native_ids'] for r in rows]))
    q=model['quads'].astype(int)
    edges=np.unique(np.sort(np.concatenate([q[:,[0,1]],q[:,[1,2]],q[:,[2,3]],q[:,[3,0]]]),axis=1),axis=0)
    adjacency=[set() for _ in rest]
    for a,b in edges: adjacency[a].add(b);adjacency[b].add(a)
    allowed=(np.arange(len(rest))<6128)&(model['component_id']==0)&(rest[:,0]>.014)&(rest[:,0]<.030)&(rest[:,1]>.291)&(rest[:,1]<.307)&(rest[:,2]>.103)
    ids=set(seeds.tolist());front=set(ids)
    for _ in range(2):
        front={j for i in front for j in adjacency[i] if allowed[j]}-ids
        ids|=front
    ids=np.array(sorted(ids));lookup={int(v):i for i,v in enumerate(ids)}
    ar,ac,av=[],[],[]
    for i,row in enumerate(rows):
        for j,w in zip(row['native_ids'],row['native_weights']):
            ar.append(i);ac.append(lookup[int(j)]);av.append(w)
    A=coo_matrix((av,(ar,ac)),shape=(len(rows),len(ids))).tocsr()
    # Twice the measured half-gap closes from the forward upper surface; a
    # 0.05 mm overlap allowance avoids a raster-only exact-touch solution.
    target=np.array([r['coaptation_world_y_mm']*2-.05 for r in rows])
    lr,lc,lv=[],[],[]
    # Include neighboring fixed rows so the displacement fades to zero on the
    # actual quad adjacency instead of ending in a hard support boundary.
    collar=sorted(set(ids.tolist())|{j for i in ids for j in adjacency[i]})
    for row,i in enumerate(collar):
        if i in lookup:lr.append(row);lc.append(lookup[i]);lv.append(1.)
        neighbors=sorted(adjacency[i]);length=np.linalg.norm(rest[neighbors]-rest[i],axis=1)
        weights=1/np.maximum(length,.00025);weights/=weights.sum()
        for j,w in zip(neighbors,weights):
            if j in lookup:lr.append(row);lc.append(lookup[j]);lv.append(-w)
    L=coo_matrix((lv,(lr,lc)),shape=(len(collar),len(ids))).tocsr()
    design=vstack([A*3,L*.45,eye(len(ids))*.04]).tocsr()
    rhs=np.r_[target*3,np.zeros(len(collar)+len(ids))]
    solution=lsq_linear(design,rhs,bounds=(-.9,0),tol=1e-10,lsmr_tol=1e-11,max_iter=300)
    assert solution.success, solution.message
    delta=np.zeros_like(rest);delta[ids,1]=solution.x/1000
    delta[ids+6128]=delta[ids]*[-1,1,1]
    return delta,{'constraint_file_sha256':sha(path),'constraint_rows':len(rows),'native_donor_controls':len(ids),
        'target_y_mm_range':[float(target.min()),float(target.max())],
        'constraint_rmse_mm':float(np.sqrt(np.mean((A@solution.x-target)**2))),
        'maximum_added_y_mm':float(np.abs(solution.x).max()),'forward_z_shift_mm':0.,
        'method':'Bounded least squares on measured upper-rim S2 barycentric rows, quad-adjacency smoothing and fixed-collar fading; exact mirrored Y displacement.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--restore-closed-lid',action='store_true',help='Retarget the local neutral lid refinement to the previously validated closed lid at blink=1.')
    parser.add_argument('--canthus-geometry',type=Path,default=ROOT/'scripts/data/v18/canthus/final/fitted-vertices.bin')
    parser.add_argument('--gap-constraints',type=Path)
    args=parser.parse_args(); out=args.out.resolve(); candidate=args.candidate.resolve()
    out.mkdir(parents=True,exist_ok=True)
    fit=read(BASE/'fitted.json'); model=dict(np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz'))
    before=mesh(BASE/fit['verticesFile']); after=mesh(candidate/'fitted-vertices.bin')
    old=mesh(BASE/fit['blinkCorrectiveFile'])
    field_before,centers_before,region,sign_before=closure_field(before,model)
    field_after,centers_after,_,sign_after=closure_field(after,model)
    addition=np.zeros_like(old); addition[:,1]=field_before-field_after
    closed_shape_delta=np.zeros_like(old)
    endpoint_support=np.zeros(len(old),bool)
    if args.restore_closed_lid:
        # The same local neutral wet-surface fairing cannot simply translate
        # the already closed thin sheets. Fade it out with blink, retargeting
        # their closed endpoint instead of opening a slit between those sheets.
        canthus=mesh(args.canthus_geometry)
        endpoint_support=np.any(canthus!=before,axis=1)
        assert np.all(model['component_id'][endpoint_support]==0)
        assert np.max(np.abs(after[endpoint_support]-canthus[endpoint_support]))<1e-7
        closed_shape_delta[endpoint_support]=before[endpoint_support]-canthus[endpoint_support]
        addition+=closed_shape_delta
    # Production skin symmetry is donor driven. The identical reflected field
    # is written explicitly, so changing future symmetry weights cannot create
    # asymmetric upper/lower classifications.
    addition[6128:12256]=addition[:6128]*[-1,1,1]
    addition[~(region|endpoint_support)]=0
    gap_report=None
    if args.gap_constraints:
        gap_delta,gap_report=close_medial_gap(after,model,args.gap_constraints)
        addition+=gap_delta
    corrected=(old+addition).astype('<f4')
    destination=out/'blink-clearance-corrective-v18.bin'; corrected.tofile(destination)
    addition.astype('<f4').tofile(out/'blink-field-compensation-v18.bin')
    changed=np.any(corrected!=old,axis=1)
    report={'version':18,'status':'candidate, production closure and clearance review pending',
        'method':'Cancel the iris-centred analytic closure-field change after whole-globe registration; retain the accepted v17 upper/lower lid classification and trajectory. Optionally retarget the bounded neutral lid refinement to the accepted closed surface.',
        'file':destination.name,'dtype':'little-endian float32 xyz','native_vertex_count':len(after),
        'corrective_sha256':sha(destination),'baseline_corrective_sha256':sha(BASE/fit['blinkCorrectiveFile']),
        'baseline_native_sha256':sha(BASE/fit['verticesFile']),'candidate_native_sha256':sha(candidate/'fitted-vertices.bin'),
        'candidate_bind_sha256':sha(candidate/'fitted-displacement.bin'),
        'baseline_iris_centers_m':centers_before.tolist(),'current_iris_centers_m':centers_after.tolist(),
        'classification_changed_controls':np.flatnonzero(region&(sign_before!=sign_after)).tolist(),
        'changed_corrective_controls':int(changed.sum()),'maximum_added_corrective_mm':float(np.linalg.norm(addition,axis=1).max()*1000),
        'neutral_unchanged':True,'whole_globe_and_non_skin_corrective_unchanged':bool(np.array_equal(corrected[model['component_id']!=0],old[model['component_id']!=0])),
        'closed_lid_endpoint_retargeted':bool(args.restore_closed_lid),
        'canthus_geometry_sha256':sha(args.canthus_geometry) if args.restore_closed_lid else None,
        'closed_lid_endpoint_changed_controls':int(np.any(closed_shape_delta!=0,axis=1).sum()),
        'maximum_closed_lid_endpoint_retargeting_mm':float(np.linalg.norm(closed_shape_delta,axis=1).max()*1000),
        'no_clearance_inflation':True,
        'medial_gap_coaptation':gap_report,
        'support':'Analytic field compensation uses native skin lid regions 6 and 7. Closed-endpoint retargeting uses the exact bounded canthus proposal, including its unlabeled wet return controls. Exact paired reflection; multiplied by blink in the existing app sculpt path.',
        'trajectory_scope':'Corrects the discontinuous closure-anchor dependency, not the eye placement. Further surface clearance is assessed using actual S2 and eyelash geometry.',
        'production_app_sha256':sha(ROOT/'dist/app.js')}
    destination.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    for name in ('fitted-vertices.bin','fitted-displacement.bin'): shutil.copyfile(candidate/name,out/name)
    preview=copy.deepcopy(fit);preview.update(modelRevision='2026-12-02-eye-closure-candidate-v18',blinkCorrectiveFile=destination.name,blinkCorrectiveMetadataFile=destination.with_suffix('.json').name)
    (out/'fitted.json').write_text(json.dumps(preview,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
