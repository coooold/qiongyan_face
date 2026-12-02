#!/usr/bin/env python3
"""Add bounded medial upper-lid coaptation to the frozen closure05 corrective.

The only added field is mirrored native Y displacement, multiplied by blink in
the existing app. Neutral head/globes, iris atlas, and the lower return wall stay
unchanged. Actual runtime export and independent contact audit remain required.
"""
from pathlib import Path
import argparse
import gzip
import json
import shutil
import struct

import numpy as np
from scipy.sparse import coo_matrix, eye, vstack, load_npz
from scipy.optimize import lsq_linear, minimize, LinearConstraint
from PIL import Image,ImageDraw

from refine_inner_canthus_v18 import ROOT,BASE,SUB,sha,contact_sheet
from audit_face_details_v18 import views,eye_visibility,project
from raster_backend import RasterBackend

SOURCE=ROOT/'.work/v18/closure/candidate05'
SOURCE_RUNTIME=ROOT/'.work/v18/closure/runtime05'
CONSTRAINTS=ROOT/'.work/v18/validation/closure-depth3p5/runtime05-medial-gap-constraints.json'
EXPECTED='a31d4aa1d7fef617048d789b75bf0613fa38adf5f530262df42126f4be0a8840'
INNER_RETURN_PINS=np.array([555,558,560,561,562,564,565,5870,5871,5872,5873,6014,6015,6016,6017,6094,6095,6096,6097])


def mesh(p):return np.fromfile(p,'<f4').reshape(-1,3).astype(float)


def shipped_model():
    packed=gzip.decompress((ROOT/'dist/assets/gnm_head_web.bin.gz').read_bytes())
    assert packed[:4]==b'GNMW'
    version,size=struct.unpack_from('<II',packed,4);assert version==1
    header=json.loads(packed[12:12+size]);result={}
    for section in header['sections']:
        if section['name']not in ['quads','component_id']:continue
        dtype=np.dtype(section['dtype']);result[section['name']]=np.frombuffer(packed,dtype=dtype,
            count=section['byteLength']//dtype.itemsize,offset=12+size+section['offset']).reshape(section['shape']).copy()
    return result


def solve(out,fraction=.5,limit_mm=.6,source_dir=SOURCE,runtime_dir=SOURCE_RUNTIME,constraints_path=CONSTRAINTS,quick=True,pin_inner_return=False,nonpenetration_path=None):
    out.mkdir(parents=True,exist_ok=True)
    assert sha(source_dir/'blink-clearance-corrective-v18.bin')==EXPECTED
    runtime_manifest=json.loads((runtime_dir/'manifest.json').read_text())
    for key,name in [('native','fitted-vertices.bin'),('bind','fitted-displacement.bin'),
                     ('blinkCorrective','blink-clearance-corrective-v18.bin')]:
        assert runtime_manifest['inputs'][key]['sha256']==sha(source_dir/name),'Stale source05 runtime input: '+key
    source=json.loads(constraints_path.read_text())
    rows=[r for r in source['constraints']if r['edge']=='upper'and r['component']==1]
    lower=[r for r in source['constraints']if r['edge']=='lower'and r['component']==1]
    lower_ids=np.unique(np.concatenate([r['native_ids']for r in lower]))
    seeds=np.unique(np.concatenate([r['native_ids']for r in rows]))
    assert not np.intersect1d(seeds,lower_ids).size
    model=shipped_model()
    rest=mesh(source_dir/'fitted-vertices.bin');closed=mesh(runtime_dir/'blinkFull-native-ungazed.bin')
    q=model['quads'].astype(int)
    edges=np.unique(np.sort(np.concatenate([q[:,[0,1]],q[:,[1,2]],q[:,[2,3]],q[:,[3,0]]]),axis=1),axis=0)
    adjacency=[set()for _ in rest]
    for a,b in edges:adjacency[a].add(b);adjacency[b].add(a)
    allowed=(np.arange(len(rest))<6128)&(model['component_id']==0)&(rest[:,0]>.014)&(rest[:,0]<.029)&(rest[:,1]>.2905)&(rest[:,1]<.307)&(closed[:,2]>.1100)
    allowed[lower_ids]=False
    domain=set(seeds.tolist());front=set(domain)
    for _ in range(2):
        front={j for i in front for j in adjacency[i]if allowed[j]}-domain
        domain|=front
    pinned=INNER_RETURN_PINS if pin_inner_return else np.empty(0,int)
    domain-=set(pinned.tolist())
    ids=np.array(sorted(domain));lookup={int(v):i for i,v in enumerate(ids)}
    ar,ac,av=[],[],[]
    for i,r in enumerate(rows):
        for j,w in zip(r['native_ids'],r['native_weights']):
            if j in lookup:ar.append(i);ac.append(lookup[j]);av.append(w)
    A=coo_matrix((av,(ar,ac)),shape=(len(rows),len(ids))).tocsr()
    target=np.array([r['coaptation_world_y_mm']for r in rows])*fraction
    collar=sorted(domain|{j for i in domain for j in adjacency[i]})
    lr,lc,lv=[],[],[]
    for row,i in enumerate(collar):
        if i in lookup:lr.append(row);lc.append(lookup[i]);lv.append(1.)
        neighbors=sorted(adjacency[i]);length=np.linalg.norm(rest[neighbors]-rest[i],axis=1)
        w=1/np.maximum(length,.00025);w/=w.sum()
        for j,weight in zip(neighbors,w):
            if j in lookup:lr.append(row);lc.append(lookup[j]);lv.append(-weight)
    L=coo_matrix((lv,(lr,lc)),shape=(len(collar),len(ids))).tocsr()
    design=vstack([A*3.,L*.75,eye(len(ids))*.08]).tocsr()
    solution=lsq_linear(design,np.r_[target*3,np.zeros(len(collar)+len(ids))],bounds=(-limit_mm,0),tol=1e-10,lsmr_tol=1e-11,max_iter=300)
    assert solution.success,solution.message
    nonpenetration_report=None
    if nonpenetration_path:
        constraints=json.loads(nonpenetration_path.read_text())
        assert constraints['source_corrective_sha256']==EXPECTED
        nr,nc,nv=[],[],[];lower_bounds=[]
        for row,r in enumerate(constraints['constraints']):
            for j,w in zip(r['native_ids'],r['native_weights']):
                if j in lookup:nr.append(row);nc.append(lookup[j]);nv.append(w)
            lower_bounds.append(r['minimum_gap_mm']-r['source_gap_mm'])
        C=coo_matrix((nv,(nr,nc)),shape=(len(lower_bounds),len(ids))).toarray();lb=np.asarray(lower_bounds)
        H=(design.T@design).toarray();g=design.T@np.r_[target*3,np.zeros(len(collar)+len(ids))]
        qp=minimize(lambda x:.5*x@H@x-g@x,np.zeros(len(ids)),jac=lambda x:H@x-g,
            bounds=[(-limit_mm,0.)]*len(ids),constraints=LinearConstraint(C,lb,np.inf),method='SLSQP',
            options={'ftol':1e-12,'maxiter':500})
        assert qp.success,qp.message
        assert np.min(C@qp.x-lb)>-1e-7
        solution.x=qp.x
        nonpenetration_report={'constraint_sha256':sha(nonpenetration_path),'rows':len(lb),
            'minimum_bound_margin_mm':float(np.min(C@qp.x-lb)),
            'method':'Preserve the frozen05 Y ordering of actual opposing wet-rim triangles over their common XZ footprint. Only the existing forward upper-lid unknowns move.'}
    addition=np.zeros_like(rest);addition[ids,1]=solution.x/1000;addition[ids+6128,1]=addition[ids,1]
    old=mesh(source_dir/'blink-clearance-corrective-v18.bin');corrected=(old+addition).astype('<f4')
    corrected.tofile(out/'blink-clearance-corrective-v18.bin');addition.astype('<f4').tofile(out/'medial-addition-v18.bin')
    (corrected.astype(float)-mesh(BASE/'blink-clearance-corrective.bin')).astype('<f4').tofile(out/'blink-field-compensation-v18.bin')
    np.savez_compressed(out/'medial-coaptation-support-v18.npz',donor_ids=ids,recipient_ids=ids+6128,added_native_delta_m=addition,
                        fixed_lower_wall_ids=lower_ids,pinned_inner_return_ids=pinned,constraint_native_matrix=A.toarray(),constraint_target_y_mm=target)
    for name in ['fitted-vertices.bin','fitted-displacement.bin']:shutil.copyfile(source_dir/name,out/name)
    fit=json.loads((source_dir/'fitted.json').read_text());fit['modelRevision']='2026-12-02-medial-blink-candidate-v18';(out/'fitted.json').write_text(json.dumps(fit,indent=2)+'\n')
    report=json.loads((source_dir/'blink-clearance-corrective-v18.json').read_text())
    report['status']='candidate, added oblique-medial upper-lid coaptation pending production runtime audit'
    report['corrective_sha256']=sha(out/'blink-clearance-corrective-v18.bin')
    report['medial_oblique_coaptation']={'parent_corrective_sha256':EXPECTED,'constraint_sha256':sha(constraints_path),
       'source_runtime_manifest_sha256':sha(runtime_dir/'manifest.json'),'fraction_of_measured_half_gap':fraction,'limit_mm':limit_mm,
       'upper_constraint_rows':len(rows),'donor_native_controls':len(ids),'maximum_added_y_mm':float(np.max(abs(solution.x))),
       'constraint_rmse_mm':float(np.sqrt(np.mean((A@solution.x-target)**2))),'xz_added_mm':0.,'fixed_lower_wall_max_added_mm':float(np.max(abs(addition[lower_ids]))*1000),
       'pinned_inner_return_ids':pinned.tolist(),'nonpenetration':nonpenetration_report,
       'neutral_and_globes_unchanged':True,'method':'Additional bounded least squares on actual forward upper-edge barycentric rows only, inverse-edge-length quad fairing plus fixed collar. Exact reflected Y field. This is added to frozen05, not substituted for its total corrective.'}
    (out/'blink-clearance-corrective-v18.json').write_text(json.dumps(report,indent=2)+'\n')
    if quick:quick_review(out,addition,report,runtime_dir)
    print(json.dumps(report['medial_oblique_coaptation'],indent=2))


def quick_review(out,addition,report,runtime_dir=SOURCE_RUNTIME):
    top=dict(np.load(SUB/'topology_l2.npz'));S=load_npz(SUB/'stencil_l2.npz');rb=RasterBackend()
    tri=top['render_to_vertex'][top['render_triangles']]
    sd=S@addition;dd=sd[top['render_to_vertex']]
    rt=ROOT/'.work/v18/runtime/baseline';fit=json.loads((BASE/'fitted.json').read_text())
    cameras=[r for r in views(fit)if r[0].startswith('canthus')]
    skin=np.asarray(Image.open(BASE/'skin-reference-v16.png').convert('RGB'));eye_tex=np.asarray(Image.open(BASE/'eye-reference-v16.png').convert('RGB'))
    records=[];panels=[]
    for state,amount in [('blinkHalf',.5),('blinkFull',1.)]:
        old=mesh(runtime_dir/f'{state}-head-position.bin');after=old+amount*dd
        baseline=mesh(rt/f'{state}-head-position.bin')
        for name,c,_,_ in cameras:
            images=[];count={};masks={}
            for label,v in [('v17',baseline),('05',old),('proposal',after)]:
                # Use the same independent diagnostic projection convention.
                pp=project(v,c);_,fid,_=rb.hits(pp,top['render_triangles'],512)
                valid=fid>=0;mat=np.full(fid.shape,255,np.uint8);mat[valid]=top['render_triangle_material'][fid[valid]]
                mask=(mat>=4)&(mat<=6);count[label]=int(mask.sum());masks[label]=mask
                if state=='blinkFull'and name in ['canthus-front','canthus-medial','canthus-under']:
                    pix,_,_=rb.render(pp-np.array([.5,.5,0]),top['render_triangles'],top['render_uv'],top['render_triangles'],top['render_triangle_material'],skin,eye_tex,512)
                    im=Image.fromarray(pix);im.save(out/f'{state}-{name}-{label}.png');images.append(im)
            records.append({'state':state,'view':name,'eye_pixels':count,'new_eye_pixels_vs_v17':int((masks['proposal']&~masks['v17']).sum())})
            if images:panels.append((name,images))
    contact_sheet(panels,['baseline v17','frozen05','added medial proposal'],out/'quick-fullblink-comparison.jpg',400)
    (out/'quick-visibility.json').write_text(json.dumps({'note':'Preflight linear corrective evaluation on exact exported05 render buffers. Final acceptance requires newly exported production buffers and independent geometric audit.','measurements':records},indent=2)+'\n')
    print(json.dumps({'quick':records},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--fraction',type=float,default=.5);p.add_argument('--limit-mm',type=float,default=.6)
    p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--source-runtime',type=Path,default=SOURCE_RUNTIME)
    p.add_argument('--constraints',type=Path,default=CONSTRAINTS);p.add_argument('--skip-quick',action='store_true')
    p.add_argument('--pin-inner-return',action='store_true');p.add_argument('--nonpenetration',type=Path)
    a=p.parse_args();solve(a.out,a.fraction,a.limit_mm,a.source,a.source_runtime,a.constraints,not a.skip_quick,a.pin_inner_return,a.nonpenetration)
