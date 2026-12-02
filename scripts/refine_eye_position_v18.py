#!/usr/bin/env python3
"""Calibrate complete mirrored globes from original profile iris boundaries.

The v14 detector centre lies in profile sclera. Here the photographed visible
iris edges and eyelid occlusion are measured directly, keeping the complete
two-layer globes rigid and guarding the already aligned front view.
"""
from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import load_npz

from raster_backend import RasterBackend
from refine_inner_canthus_v18 import (ROOT, BASE, SUB, PLANE, load_assets,
    project, crop_camera, contact_sheet, sha)
from refine_eye_position_v14 import uv_point, sphere_center
from diagnose_ears_v8 import render as render_clay

WORK=ROOT/'.work/v18/eye-position'
CANTHUS=ROOT/'scripts/data/v18/canthus/final'
PROFILE_ROWS=np.array([
    [223.,114.8,119.8], [225.,115.1,119.7], [227.,115.2,119.7],
    [229.,115.4,119.7], [231.,115.8,119.6], [233.,116.1,119.1],
])
SOURCE_OBSERVATIONS={
    'reference_file':'dist/assets/reference.png',
    'reference_sha256':sha(ROOT/'dist/assets/reference.png'),
    'source_view_policy':'Original front=0, left-front=1, left-profile=2; no mirrored or synthetic image used as independent evidence.',
    'profile_iris_rows_y_front_edge_back_edge_px':PROFILE_ROWS.tolist(),
    'profile_edge_uncertainty_px':.8,
    'profile_visible_iris_top_bottom_y_px':[221.5,234.0],
    'profile_visible_iris_vertical_uncertainty_px':1.,
    'profile_cornea_or_limbus_front_edge_midrows_x_px':[114.5,115.5],
    'front_original_pupil_centres_px':[[324.,227.5],[228.5,227.7]],
    'front_guard_policy':'Keep the accepted front-projected anatomical iris axes within 1 original source pixel; report measured photo error separately.',
    'left_front_original_visible_iris_centre_px':[223.6,229.5],
    'left_front_centre_uncertainty_px':1.2,
    'left_front_guard_policy':'Report visible iris and ocular exposure, including any residual cross-view inconsistency. Do not move camera or use an atlas shift.',
    'old_v14_profile_detector_target_px':[121.19894,226.87408],
    'old_v14_positive_globe_translation_mm':[-2.0848979415802193,.6700556088107815,-5.5],
    'old_target_diagnosis':'At the original profile mid-iris rows, x=121.20 lies behind the brown iris band, in the pale scleral region. The v14 fit hit its -5.5 mm depth bound.',
    'annotation_method':'Manual review of unmodified original source pixel crops with coordinate grid. Edges have finite pixel uncertainty; these are fitting observations, not held-out validation.',
}


class VisibleEye:
    def __init__(self,top,vertices,camera,box,component=1,size=512):
        self.top=top;self.camera=crop_camera(camera,box);self.box=box;self.size=size
        self.scale=size/(box[2]-box[0]);self.camera['scale']*=size/512
        self.camera['tx']*=size/512;self.camera['ty']*=size/512
        self.rb=RasterBackend()
        tri=top['render_to_vertex'][top['render_triangles']]
        p=project(vertices,self.camera);q=p[tri][:,:,:2]
        pad=130
        keep=(q[:,:,0].max(axis=1)>-pad)&(q[:,:,0].min(axis=1)<size+pad)&(q[:,:,1].max(axis=1)>-pad)&(q[:,:,1].min(axis=1)<size+pad)
        self.faces=tri[keep];self.uvfaces=top['render_triangles'][keep]
        self.comp=top['component_id'][self.faces[:,0]];self.component=component

    def evaluate(self,v):
        p=project(v,self.camera);p[:,:2]+=.5
        depth,fid,bary=self.rb.hits(p,self.faces,self.size)
        valid=fid>=0;owner=np.zeros(fid.shape,dtype=np.uint8)
        owner[valid]=self.comp[fid[valid]]
        eyes=valid&(owner==self.component)
        uv=np.zeros((*fid.shape,2),float)
        uv[eyes]=np.sum(self.top['render_uv'][self.uvfaces[fid[eyes]]]*bary[eyes,:,None],axis=1)
        radius=np.linalg.norm((uv-[.5,.5])/.161,axis=2)
        iris=eyes&(radius<=1.03)
        yy,xx=np.nonzero(iris)
        if not len(xx):raise RuntimeError('The selected iris is completely occluded')
        sx=self.box[0]+xx/self.scale;sy=self.box[1]+yy/self.scale
        rowdata=[]
        for source_y,_,_ in PROFILE_ROWS:
            iy=int(round((source_y-self.box[1])*self.scale))
            xs=np.flatnonzero(iris[max(0,iy-1):min(self.size,iy+2)].any(axis=0))
            if len(xs):rowdata.append([source_y,self.box[0]+float(xs.min())/self.scale,self.box[0]+float(xs.max())/self.scale])
            else:rowdata.append([source_y,None,None])
        return {'visible_iris_bounds_xyxy_px':[float(sx.min()),float(sy.min()),float(sx.max()),float(sy.max())],
                'visible_iris_centroid_px':[float(sx.mean()),float(sy.mean())],
                'visible_iris_area_source_px2':float(iris.sum()/self.scale**2),
                'visible_sclera_area_source_px2':float((eyes&~iris).sum()/self.scale**2),
                'visible_globe_area_source_px2':float(eyes.sum()/self.scale**2),
                'iris_rows_y_front_back_px':rowdata},iris,eyes


def translation_for_depth(depth_mm,front_y_shift_px=0.,front_x_shift_px=0.):
    _,_,_,fit=load_assets();c=fit['cameras'][0];R=np.asarray(c['R'])
    # Exactly lock the front projection unless an explicit bounded shift is
    # requested. The opposite globe receives the reflected full translation.
    z=depth_mm/1000
    rhs=np.array([front_x_shift_px,-front_y_shift_px])/c['scale']-R[:2,2]*z
    xy=np.linalg.solve(R[:2,:2],rhs)
    return np.r_[xy,z]


def source_sheet(out):
    original=Image.open(ROOT/'dist/assets/reference.png').convert('RGB')
    box=[105,212,140,248];crop=original.crop((1024+box[0],box[1],1024+box[2],box[3]))
    scale=18;im=crop.resize((crop.width*scale,crop.height*scale),Image.Resampling.NEAREST);d=ImageDraw.Draw(im)
    for y,left,right in PROFILE_ROWS:
        for x in [left,right]:
            px=(x-box[0])*scale;py=(y-box[1])*scale
            d.ellipse([px-3,py-3,px+3,py+3],fill='#24e6ff')
    old=SOURCE_OBSERVATIONS['old_v14_profile_detector_target_px'];p=((old[0]-box[0])*scale,(old[1]-box[1])*scale)
    d.line([p[0]-8,p[1],p[0]+8,p[1]],fill='#ff7b28',width=3);d.line([p[0],p[1]-8,p[0],p[1]+8],fill='#ff7b28',width=3)
    d.text((5,5),'Cyan: reviewed iris edges; orange: old detector centre',fill='white')
    im.save(out/'original-profile-iris-observations.png')
    (out/'source-observations-v18.json').write_text(json.dumps(SOURCE_OBSERVATIONS,indent=2)+'\n')


def sweep(out,depths,front_y_shift_px=0.,front_x_shift_px=0.,canthus_dir=CANTHUS):
    out.mkdir(parents=True,exist_ok=True);source_sheet(out)
    native,bind,model,fit=load_assets();S=load_npz(SUB/'stencil_l2.npz');top=dict(np.load(SUB/'topology_l2.npz'))
    canthus_native=np.fromfile(canthus_dir/'fitted-vertices.bin','<f4').reshape(-1,3).astype(float)
    base=S@canthus_native
    axis=np.array([uv_point(base,top,i,[.5,.5]) for i in [1,2]])
    specs=[(0,[296,211,350,265]),(1,[198,209,252,263]),(2,[100,207,146,253])]
    probes=[VisibleEye(top,base,fit['cameras'][view],box) for view,box in specs]
    skin=np.asarray(Image.open(BASE/'skin-reference-v16.png').convert('RGB'));eye=np.asarray(Image.open(BASE/'eye-reference-v16.png').convert('RGB'))
    rb=RasterBackend();tri=top['render_to_vertex'][top['render_triangles']]
    stats=[];sheets={view:[]for view,_ in specs}
    for depth in depths:
        translation=translation_for_depth(depth,front_y_shift_px,front_x_shift_px)
        d=np.zeros_like(native);d[model['component_id']==1]=translation;d[model['component_id']==2]=translation*[-1,1,1]
        candidate=(native+d).astype('<f4');v=base+S@d
        name='baseline'if depth==0 and not front_y_shift_px and not front_x_shift_px else 'depth-'+str(depth).replace('.','p')
        folder=out/name;folder.mkdir(parents=True,exist_ok=True)
        candidate.tofile(folder/'fitted-vertices.bin');(bind+d).astype('<f4').tofile(folder/'fitted-displacement.bin');d.astype('<f4').tofile(folder/'native-delta.bin')
        row={'candidate':name,'positive_eye_translation_mm':(translation*1000).tolist(),'native_sha256':sha(folder/'fitted-vertices.bin'),'bind_sha256':sha(folder/'fitted-displacement.bin'),'views':{}}
        for (view,box),probe in zip(specs,probes):
            metric,iris,eyes=probe.evaluate(v);row['views'][str(view)]=metric
            c=crop_camera(fit['cameras'][view],box)
            pix,_,_=rb.render(project(v,c),tri,top['render_uv'],top['render_triangles'],top['render_triangle_material'],skin,eye,512)
            texture=Image.fromarray(pix);texture.save(folder/f'view{view}-texture.png')
            clay,_,_,_=render_clay(v,top,c,rb);clay.save(folder/f'view{view}-clay.png')
            ownership=np.full((512,512,3),244,np.uint8);ownership[eyes]=[90,200,225];ownership[iris]=[180,135,65]
            Image.fromarray(ownership).save(folder/f'view{view}-visible-eye.png')
            sheets[view].append((name,[texture,clay,Image.fromarray(ownership)]))
        shift=np.array([translation,translation*[-1,1,1]])
        row['front_anatomical_axis_delta_px']=(project(axis+shift,fit['cameras'][0])-project(axis,fit['cameras'][0]))[:,:2].tolist()
        measured=np.array(row['views']['2']['iris_rows_y_front_back_px'],float)
        valid=np.isfinite(measured[:,1:]).all(axis=1)
        row['profile_iris_edge_rmse_px']=float(np.sqrt(np.mean((measured[valid,1:]-PROFILE_ROWS[valid,1:])**2)))
        row['profile_iris_edge_valid_rows']=int(valid.sum())
        (folder/'eye-position-candidate.json').write_text(json.dumps(row,indent=2)+'\n');stats.append(row)
        print(json.dumps({'candidate':name,'translation_mm':row['positive_eye_translation_mm'],'profile_rmse_px':row['profile_iris_edge_rmse_px'],'profile_rows':row['views']['2']['iris_rows_y_front_back_px'],'front_axis_delta_px':row['front_anatomical_axis_delta_px']}),flush=True)
    for view,_ in specs:
        contact_sheet(sheets[view],['actual texture','actual clay','visible globe and iris'],out/f'view{view}-depth-sweep.jpg',320)
    (out/'depth-sweep-report.json').write_text(json.dumps({'source_observations':SOURCE_OBSERVATIONS,'baseline_native_sha256':sha(BASE/'fitted-vertices.bin'),'canthus_native_sha256':sha(canthus_dir/'fitted-vertices.bin'),'geometry_policy':'Only components 1 and 2; complete 771-control two-layer globes receive reflected rigid translations. Shape, scale, atlas, gaze settings and eyelids unchanged.','candidates':stats},indent=2)+'\n')
    if len(stats)>1:
        source=Image.open(ROOT/'dist/assets/reference.png').convert('RGB');rows=[]
        for view,box in specs:
            x0,y0,x1,y1=box;photo=source.crop((view*512+x0,y0,view*512+x1,y1)).resize((512,512),Image.Resampling.LANCZOS)
            before=Image.open(out/stats[0]['candidate']/f'view{view}-texture.png')
            after=Image.open(out/stats[-1]['candidate']/f'view{view}-texture.png')
            rows.append((['front','left-front','left-profile'][view],[photo,before,after]))
        contact_sheet(rows,['original photograph','accepted baseline depth','complete-globe correction'],out/'source-before-after.jpg',450)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=WORK/'sweep-01')
    p.add_argument('--depths',type=float,nargs='+',default=[0.,1.,1.5,2.,2.5,3.])
    p.add_argument('--front-y-shift-px',type=float,default=0.)
    p.add_argument('--front-x-shift-px',type=float,default=0.)
    p.add_argument('--canthus',type=Path,default=CANTHUS)
    a=p.parse_args();sweep(a.out,a.depths,a.front_y_shift_px,a.front_x_shift_px,a.canthus)
