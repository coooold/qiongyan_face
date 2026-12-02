#!/usr/bin/env python3
"""Bind deterministic lash roots to the actual GNM L2 eyelid skin surface.

GNM68 eye landmarks define the two lid arcs. Rays from the front hit the skin
on the dry side of each rim; the root and a skinward frame anchor are stored as
exact triangle barycentrics composed with the browser's Catmull-Clark stencil.
The runtime needs only these small sparse rows, not another subdivided mesh.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import struct
import subprocess
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import load_npz


def shipped_arrays(path):
    raw=gzip.decompress(path.read_bytes())
    assert raw[:4]==b'GNMW'
    version,length=struct.unpack_from('<II',raw,4)
    assert version==1
    header=json.loads(raw[12:12+length])
    needed={'landmark_indices','landmark_weights','component_id','region_id'}
    result={}
    for section in header['sections']:
        if section['name'] not in needed:continue
        dtype=np.dtype(section['dtype'])
        result[section['name']]=np.frombuffer(raw,dtype=dtype,count=section['byteLength']//dtype.itemsize,
            offset=12+length+section['offset']).reshape(section['shape']).copy()
    return result


class FrontHits:
    def __init__(self,positions,triangles):
        self.positions=positions
        self.triangles=triangles
        self.v=positions[triangles]
        a,b,c=np.moveaxis(self.v,1,0)
        self.den=(b[:,1]-c[:,1])*(a[:,0]-c[:,0])+(c[:,0]-b[:,0])*(a[:,1]-c[:,1])
        self.valid=np.abs(self.den)>1e-17
        self.bounds=(self.v[:,:,:2].min(1),self.v[:,:,:2].max(1))

    def at(self,xy):
        lo,hi=self.bounds
        hit=np.flatnonzero(self.valid&(lo[:,0]<=xy[0])&(hi[:,0]>=xy[0])&(lo[:,1]<=xy[1])&(hi[:,1]>=xy[1]))
        if not len(hit):return None
        a,b,c=np.moveaxis(self.v[hit],1,0);den=self.den[hit]
        u=((b[:,1]-c[:,1])*(xy[0]-c[:,0])+(c[:,0]-b[:,0])*(xy[1]-c[:,1]))/den
        v=((c[:,1]-a[:,1])*(xy[0]-c[:,0])+(a[:,0]-c[:,0])*(xy[1]-c[:,1]))/den
        w=1-u-v;ok=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)
        if not ok.any():return None
        hit=hit[ok];weights=np.c_[u[ok],v[ok],w[ok]]
        z=np.einsum('ij,ij->i',self.v[hit,:,2],weights);i=z.argmax()
        return self.triangles[hit[i]],weights[i],float(z[i])


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subdivision',type=Path,default=root/'.work/refine-v2/subdivision')
    parser.add_argument('--output',type=Path,default=root/'dist/vendor/EyelashBindings.js')
    args=parser.parse_args()
    source=root/'dist/assets/fitted-vertices.bin'
    controls=np.fromfile(source,'<f4').reshape(-1,3).astype(float)
    native=shipped_arrays(root/'dist/assets/gnm_head_web.bin.gz')
    stencil=load_npz(args.subdivision/'stencil_l2.npz')
    topology=np.load(args.subdivision/'topology_l2.npz')
    positions=stencil@controls
    # Reuse the exact browser exporter, then add the accepted corrective.
    blink_dir=root/'.work/refine-v4/lashes/binding-controls'
    subprocess.run(['node',str(root/'scripts/export_blink_controls.mjs'),str(blink_dir)],check=True)
    closed=np.fromfile(blink_dir/'closed_coarse.bin','<f4').reshape(-1,3).astype(float)
    fit=json.loads((root/'dist/assets/fitted.json').read_text())
    closed+=np.fromfile(root/'dist/assets'/fit['blinkCorrectiveFile'],'<f4').reshape(-1,3)
    closed_surface=stencil@closed
    triangles=topology['triangles']
    component=topology['component_id']
    landmarks=(controls[native['landmark_indices']]*native['landmark_weights'][...,None]).sum(1)
    settings=[('negative_upper',2,-1,True,[39,38,37,36]),('negative_lower',2,-1,False,[39,40,41,36]),
              ('positive_upper',1,1,True,[42,43,44,45]),('positive_lower',1,1,False,[42,47,46,45])]
    bindings=[];diagnostics=[]
    for name,eye,side,upper,lmids in settings:
        lid=landmarks[lmids]
        curve=PchipInterpolator(lid[:,0]*side,lid[:,1])
        skin_triangles=triangles[(component[triangles[:,0]]==0)&(np.sign(positions[triangles,0]).mean(1)*side>.5)]
        skin_triangles=skin_triangles[np.all((positions[skin_triangles,1]>.265)&(positions[skin_triangles,1]<.325),axis=1)]
        skin=FrontHits(positions,skin_triangles)
        eye_triangles=triangles[component[triangles[:,0]]==eye]
        fractions=np.linspace(0,1,9)
        globes=[FrontHits(positions*(1-f)+closed_surface*f,eye_triangles) for f in fractions]
        globe=globes[0]
        samples=[];offsets=[];clearances=[]
        for t in np.linspace(.10,.985,81):
            x=(lid[0,0]*side)*(1-t)+(lid[-1,0]*side)*t
            y=float(curve(x));dy=float(curve.derivative()(x))
            direction=np.array([-side*dy,1.])*(1 if upper else -1)
            direction/=np.linalg.norm(direction)
            origin=np.array([side*x,y]);found=None
            # The official GNM68 row can be on the wet/inner rim. Move only
            # onto the adjacent visible skin surface, never onto the globe.
            for offset in np.arange(.00035 if upper else .00028,.00401,.00006):
                xy=origin+direction*offset
                hit=skin.at(xy);eye_hit=globe.at(xy)
                if hit is None or (eye_hit is not None and hit[2]-eye_hit[2]<=.00012):continue
                closed_point=hit[1]@closed_surface[hit[0]]
                point=np.r_[xy,hit[2]];trajectory_clearances=[]
                for fraction,eye_surface in zip(fractions,globes):
                    moving=point*(1-fraction)+closed_point*fraction;front=eye_surface.at(moving[:2])
                    if front is not None:trajectory_clearances.append(moving[2]-front[2])
                if not trajectory_clearances or min(trajectory_clearances)>.00012:
                    found=(xy,hit,eye_hit,offset);break
            if found is None:raise RuntimeError(f'No visible dry eyelid root: {name} t={t}')
            xy,hit,eye_hit,offset=found
            anchor=skin.at(xy+direction*.0015)
            if anchor is None:raise RuntimeError(f'No skinward anchor: {name} t={t}')
            def row(data):
                ids,w,_=data;r=np.asarray(w)@stencil[ids].toarray();nz=np.flatnonzero(abs(r)>1e-12);weights=r[nz];weights/=weights.sum()
                return {'indices':nz.tolist(),'weights':[float(f'{v:.11g}') for v in weights]}
            samples.append({'t':round(float(t),9),'root':row(hit),'skinward':row(anchor)})
            offsets.append(offset*1000)
            if eye_hit is not None:clearances.append((hit[2]-eye_hit[2])*1000)
        eye_ids=np.flatnonzero(native['component_id']==eye)
        center_ids=[int(eye_ids[np.argmin(controls[eye_ids,0])]),int(eye_ids[np.argmax(controls[eye_ids,0])])]
        bindings.append({'name':name,'eyeComponent':eye,'side':side,'upper':upper,'landmarks':lmids,'eyeCenter':{'indices':center_ids,'weights':[.5,.5]},'samples':samples})
        diagnostics.append({'name':name,'samples':len(samples),'skinward_offset_mm_minmax':[min(offsets),max(offsets)],
            'min_root_front_globe_clearance_mm':min(clearances) if clearances else None})
    packed=json.dumps(bindings,separators=(',',':'))
    version='gnm3-lid-surface-v1'
    meta={'version':version,'bindingSha256':hashlib.sha256(packed.encode()).hexdigest(),'nativeVertices':len(controls),
        'sourceFitRevision':json.loads((root/'dist/assets/fitted.json').read_text()).get('modelRevision'),
        'sourceVerticesSha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'surfaceLevel':2,'source':'Official GNM68 eye rim landmarks; adjacent visible dry skin triangles; exact L2 barycentric-to-native Catmull-Clark stencils. Roots clear the actual globe over nine samples of the fixed blink trajectory.',
        'generator':'scripts/build_eyelash_bindings.py','diagnostics':diagnostics}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text('/** Generated surface bindings. See scripts/EYELASHES.md. */\n'
        +'export const EYELASH_BINDING_META = '+json.dumps(meta,separators=(',',':'))+';\n'
        +'export const EYELASH_BINDINGS = '+packed+';\n')
    report=root/'scripts/data/v4/eyelash-bindings.json';report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))


if __name__=='__main__':main()
