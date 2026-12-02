#!/usr/bin/env python3
"""Fit symmetric whole-globe placement from fixed original-photo iris centres.

Both native eye layers move together; lids, skin, cameras and UVs are untouched.
Rebase the existing common iris atlas onto its anatomical UV axis before fitting
geometry, so a baked sideways atlas offset is not mistaken for gaze rotation.
"""
from pathlib import Path
import json, hashlib
import numpy as np
from scipy.sparse import load_npz
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from PIL import Image, ImageDraw
from raster_backend import RasterBackend
from fit_profile_lips import project

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'scripts/data/v14/baseline-v13'
OUT=ROOT/'scripts/data/v14/eyes'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def uv_point(vertices,top,component,xy):
    faces=top['render_triangles']; u=top['render_uv'][faces]
    ids=top['render_to_vertex'][faces]
    keep=np.all(top['component_id'][ids]==component,axis=1)
    u=u[keep];ids=ids[keep]
    a=u[:,1]-u[:,0];b=u[:,2]-u[:,0];q=np.array(xy)-u[:,0]
    det=a[:,0]*b[:,1]-a[:,1]*b[:,0];good=np.abs(det)>1e-12
    w1=np.zeros(len(det));w2=w1.copy()
    w1[good]=(q[good,0]*b[good,1]-q[good,1]*b[good,0])/det[good]
    w2[good]=(a[good,0]*q[good,1]-a[good,1]*q[good,0])/det[good]
    hit=good&(w1>=-1e-7)&(w2>=-1e-7)&(w1+w2<=1+1e-7)
    points=((1-w1[hit]-w2[hit])[:,None]*vertices[ids[hit,0]]+w1[hit,None]*vertices[ids[hit,1]]+w2[hit,None]*vertices[ids[hit,2]])
    return points[np.argmax(points[:,2])]

def sphere_center(points):
    # Scleral samples only, excluding the corneal cap. Solve one shared sphere.
    A=np.c_[2*points,np.ones(len(points))]
    x=np.linalg.lstsq(A,np.sum(points*points,axis=1),rcond=None)[0]
    return x[:3],float(np.sqrt(x[3]+np.sum(x[:3]*x[:3])))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    base=np.fromfile(BASE/'fitted-vertices.bin','<f4').reshape(-1,3).astype(float)
    bind=np.fromfile(BASE/'fitted-displacement.bin','<f4').reshape(-1,3).astype(float)
    fit=json.loads((BASE/'fitted.json').read_text());meta=json.loads((BASE/'eye-appearance-v12.json').read_text())
    model=dict(np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz'))
    pair=np.load(BASE/'eye-mirror-pairs-v13.npz');plane=float(pair['plane_x_m'])
    S=load_npz(ROOT/'.work/refine-v2/subdivision/stencil_l2.npz');top=dict(np.load(ROOT/'.work/refine-v2/subdivision/topology_l2.npz'))
    vb=S@base; centres=np.array([uv_point(vb,top,i,[.5,.5]) for i in [1,2]])
    oldcentres=np.array([uv_point(vb,top,i,meta['uv_center']) for i in [1,2]])
    # Front: observed photographic pupil, not detector's occluded-ring centre.
    # Quarter and profile: detector centres reviewed against original image.
    observations=[(0,0,[324.,227.5],1.),(0,1,[228.5,227.7],1.),
                  (1,0,[225.2863,229.5654],.8),(1,1,[138.5064,228.7328],.7),
                  (2,0,[121.19894,226.87408],.5)]
    def shifted(p):
        return centres+np.array([[p[0],p[1],p[2]],[-p[0],p[1],p[2]]])/1000
    def residual(p):
        c=shifted(p);r=[]
        for view,eye,target,weight in observations:r.extend((project(c,fit['cameras'][view])[eye,:2]-target)*np.sqrt(weight))
        return np.r_[r,np.array(p)*.12]
    sol=least_squares(residual,[-2,1.5,-4],bounds=([-3.5,-1.,-5.5],[0.,3.5,0.]),loss='soft_l1',f_scale=2.)
    delta=np.zeros_like(base)
    delta[model['component_id']==1]=sol.x/1000
    delta[model['component_id']==2]=sol.x*np.array([-1,1,1])/1000
    after=(base+delta).astype('<f4');after.tofile(OUT/'fitted-vertices.bin')
    (bind+delta).astype('<f4').tofile(OUT/'fitted-displacement.bin');delta.astype('<f4').tofile(OUT/'native-delta.bin')
    np.savez_compressed(OUT/'eye-support-v14.npz',ids=np.flatnonzero(model['component_id']>0)[np.isin(model['component_id'][model['component_id']>0],[1,2])])
    # Atlas coordinates now describe the neutral anatomical axis. This affine
    # reindexing retains the observed iris/catchlight, without photo warping.
    radius=.161;images={}
    for mode in ['reference','studio']:
        old=np.asarray(Image.open(BASE/f'eye-{mode}-v12.png').convert('RGB'))
        n=old.shape[0];yy,xx=np.indices((n,n));u=xx/(n-1);v=1-yy/(n-1)
        sx=(meta['uv_center'][0]+(u-.5)*meta['uv_iris_radius']/radius)*(n-1)
        sy=(1-meta['uv_center'][1]-(v-.5)*meta['uv_iris_radius']/radius)*(n-1)
        im=np.stack([map_coordinates(old[:,:,k].astype(float),[sy,sx],order=1,mode='nearest') for k in range(3)],-1)
        im=np.clip(np.rint(im),0,255).astype('uint8');images[mode]=im
        Image.fromarray(im).save(OUT/f'eye-{mode}-v14.png')
    metadata={**meta,'version':14,'uv_center':[.5,.5],'uv_iris_radius':radius,
        'reference_texture':'eye-reference-v14.png','studio_texture':'eye-studio-v14.png',
        'geometry_policy':'Paired rigid translation of both complete eye layers, fixed eyelids and cameras. Gaze subsequently rotates whole eyes about fitted scleral centres.',
        'method':'Anatomical-axis atlas rebasing followed by symmetric whole-globe geometric registration to five reviewed original-photo iris centres.',
        'shared_gaze_shift_uv':[0,0],'native_sha256':sha(OUT/'fitted-vertices.bin'),
        'previous_atlas_source_sha256':sha(BASE/'eye-reference-v12.png'),'iris_radius_scale_from_v4':1.,
        'limitations':['The source irises are approximately 20 px wide; atlas resolution adds no observed iris detail.',
                       'Photographic catchlights and sclera colors are source illumination, not calibrated physical albedo.',
                       'The common atlas is centered on the anatomical iris axis. Whole-globe translation and rotation provide placement and gaze; no camera or skin/lid warp is used.']}
    (OUT/'eye-appearance-v14.json').write_text(json.dumps(metadata,indent=2)+'\n')
    skin=np.asarray(Image.open(BASE/'skin-reference-v13.png').convert('RGB'));oldtex=np.asarray(Image.open(BASE/'eye-reference-v12.png').convert('RGB'))
    source=Image.open(ROOT/'dist/assets/reference.png').convert('RGB');backend=RasterBackend();newv=S@after
    boxes=[(190,202,362,253),(112,203,260,257),(92,203,151,251)]
    sheet=Image.new('RGB',(1080,660),'#eeeae7');draw=ImageDraw.Draw(sheet)
    for view,box in enumerate(boxes):
        photo=source.crop((view*512,0,(view+1)*512,512))
        ims=[photo]
        for name,vertices,tex in [('before',vb,oldtex),('after',newv,images['reference'])]:
            pixels,_,mat=backend.render(project(vertices,fit['cameras'][view]),top['render_to_vertex'][top['render_triangles']],top['render_uv'],top['render_triangles'],top['render_triangle_material'],skin,tex)
            im=Image.fromarray(pixels);im.save(OUT/f'{name}-view{view}.png');ims.append(im)
        for col,im in enumerate(ims):
            crop=im.crop(box);crop.thumbnail((354,190));scale=min(354/crop.width,190/crop.height)
            crop=crop.resize((int(crop.width*scale),int(crop.height*scale)),Image.Resampling.LANCZOS)
            draw.text((col*360+5,view*220+4),['Original photo','v13','v14 geometry + axial atlas'][col],fill='black')
            sheet.paste(crop,(col*360+(360-crop.width)//2,view*220+25))
    sheet.save(OUT/'eye-placement-comparison-v14.jpg',quality=94)
    rows=[]
    for view,eye,target,weight in observations:
        b=project(oldcentres,fit['cameras'][view])[eye,:2];a=project(shifted(sol.x),fit['cameras'][view])[eye,:2]
        rows.append({'view':view,'component':eye+1,'target_px':target,'weight':weight,'before_px':b.tolist(),'after_px':a.tolist(),'before_error_px':float(np.linalg.norm(b-target)),'after_error_px':float(np.linalg.norm(a-target))})
    pivots=[]
    for cid in [1,2]:
        p=after[(model['component_id']==cid)&(model['material_id']==4)]
        p=p[p[:,2]<np.quantile(p[:,2],.70)];c,r=sphere_center(p);pivots.append({'component':cid,'center_m':c.tolist(),'radius_m':r})
    report={'version':14,'status':'candidate','baseline_native_sha256':sha(BASE/'fitted-vertices.bin'),'native_sha256':sha(OUT/'fitted-vertices.bin'),
        'positive_eye_translation_mm':sol.x.tolist(),'eye_layer_policy':'All 771 controls of each eye, both disconnected layers, receive the same rigid translation. Eye shape and volume are unchanged.',
        'pivots':pivots,'observations':rows,'iris_centre_rmse_px':{'before':float(np.sqrt(np.mean([r['before_error_px']**2 for r in rows]))),'after':float(np.sqrt(np.mean([r['after_error_px']**2 for r in rows])))},
        'symmetry_max_mm':float(np.linalg.norm(after[pair['donors']]*[-1,1,1]+[2*plane,0,0]-after[pair['recipients']],axis=1).max()*1000),
        'limits':['Five reviewed centres are fitting samples, not held-out validation. Profile iris centre has lower weight because of occlusion.', 'Reference photos do not determine a unique full 3D eye. No whole-image pixel identity is claimed.']}
    (OUT/'eye-position-v14.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
