#!/usr/bin/env python3
"""Freeze the same subdivided GNM surface used by the browser for UV baking.

The final workflow preserves the native fitted eyeballs (iris enlargement0).
The legacy deformation argument exists only to reproduce earlier audit runs.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.sparse import load_npz


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fit',required=True)
    ap.add_argument('--native-model',required=True)
    ap.add_argument('--stencil',required=True)
    ap.add_argument('--topology',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--iris-enlargement',type=float,default=0.0,help='Legacy audit parameter; the final model uses0 and preserves native eyeball geometry.')
    args=ap.parse_args()
    fit=dict(np.load(args.fit));native=dict(np.load(args.native_model));top=dict(np.load(args.topology))
    vertices=fit['vertices'].astype(np.float32).copy()
    iris_diameters=[]
    for comp in [1,2]:
        pupil=(native['component_id']==comp)&(native['material_id']==6)
        mask=native['component_id']==comp
        center=vertices[pupil].mean(axis=0)
        radius=np.linalg.norm(vertices[:,:2]-center[:2],axis=1)
        fade=np.clip((radius-.0053)/(.0115-.0053),0,1)
        amount=args.iris_enlargement*(1-fade*fade*(3-2*fade))
        vertices[mask,:2]+=(vertices[mask,:2]-center[:2])*amount[mask,None]
        iris=(native['component_id']==comp)&(native['material_id']==5)
        q=vertices[iris]@fit['cameras'][0].T
        iris_diameters.append(float(np.ptp(q[:,0])*fit['scales'][0]))
    s=load_npz(args.stencil)
    subdiv=np.asarray(s@vertices,dtype=np.float32)
    uv_source=top['render_to_vertex'].astype(np.uint32)
    uvtri=top['render_triangles'].astype(np.uint32)
    faces=uv_source[uvtri]
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'texture_inputs.npz',vertices=subdiv,control_vertices=vertices,cameras=fit['cameras'],scales=fit['scales'],translations=fit['translations'])
    np.savez_compressed(out/'model.npz',triangles=faces,triangle_material=top['render_triangle_material'].astype(np.uint8),component_id=top['component_id'])
    np.savez_compressed(out/'uv.npz',vertex_uvs=top['render_uv'].astype(np.float32),uv_source=uv_source,uv_triangles=uvtri)
    meta={'native_vertex_count':int(len(vertices)),'subdivided_vertex_count':int(len(subdiv)),'triangles':int(len(faces)),'render_vertex_count':int(len(uv_source)),'iris_enlargement':args.iris_enlargement,'material5_projected_region_diameters_px':iris_diameters,'iris_measurement_note':'This measures the physical material5 vertex region, not the visible iris texture footprint across materials4/5/6.','fit_sha256':hashlib.sha256(Path(args.fit).read_bytes()).hexdigest(),'stencil':Path(args.stencil).name,'topology':Path(args.topology).name,'sampling':'Geometry and UV topology are identical to the corresponding browser subdivision level.'}
    (out/'surface.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)


if __name__=='__main__':main()
