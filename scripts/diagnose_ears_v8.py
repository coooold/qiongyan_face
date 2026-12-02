#!/usr/bin/env python3
"""Actual L2 ear closeups and geometry probes, with fixed published-v7 cameras."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.sparse import load_npz
from PIL import Image,ImageDraw,ImageFont
from raster_backend import RasterBackend


def camera(direction,target,scale=6700.):
    z=np.array(direction,float);z/=np.linalg.norm(z)
    x=np.cross([0,1,0],z);x/=np.linalg.norm(x);y=np.cross(z,x);R=np.stack([x,y,z]);q=R@target
    return {'R':R.tolist(),'scale':scale,'tx':256-q[0]*scale,'ty':256+q[1]*scale}


def normals(v,tri):
    n=np.zeros_like(v);f=np.cross(v[tri[:,1]]-v[tri[:,0]],v[tri[:,2]]-v[tri[:,0]])
    for k in range(3):np.add.at(n,tri[:,k],f)
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-20)


def render(v,top,c,backend):
    tri=top['triangles'];R=np.array(c['R']);q=v@R.T
    p=np.c_[q[:,0]*c['scale']+c['tx']+.5,-q[:,1]*c['scale']+c['ty']+.5,q[:,2]]
    _,ids,bary=backend.hits(p,tri,512);valid=ids>=0;f=tri[ids[valid]];n=normals(v,tri)
    nn=np.sum(n[f]*bary[valid,:,None],axis=1)@R.T;nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-20);nn[nn[:,2]<0]*=-1
    light=np.array([-.28,.38,.88]);light/=np.linalg.norm(light)
    rgb=np.full((512,512,3),244,np.uint8);intensity=.30+.70*np.maximum(nn@light,0)
    rgb[valid]=np.clip(230*intensity[:,None],0,255)
    normal=np.full((512,512,3),244,np.uint8);normal[valid]=np.clip((nn*.5+.5)*255,0,255)
    return Image.fromarray(rgb),Image.fromarray(normal),ids,bary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['baseline','model','subdivision','refs','out']:p.add_argument('--'+k,required=True)
    p.add_argument('--vertices');p.add_argument('--views',choices=['profiles','threequarters'],default='profiles');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    src=Path(a.baseline);fit=json.load(open(src/'fitted.json'));b=np.fromfile(src/'fitted-vertices.bin',np.float32).reshape(-1,3).astype(float);v=b if not a.vertices else np.fromfile(a.vertices,np.float32).reshape(-1,3).astype(float)
    d=np.load(a.model);sub=Path(a.subdivision);S=load_npz(sub/'stencil_l2.npz');top=dict(np.load(sub/'topology_l2.npz'));sv=S@v;backend=RasterBackend()
    specs=[('positive',2,'left_profile.png',[220,190,320,310],[1,0,.35],[.070,.274,.025]),('negative',4,'right_profile.png',[165,185,265,305],[-1,0,.35],[-.070,.275,.025])]
    if a.views=='threequarters':
        specs=[('positive',1,'left_3q.png',[300,190,385,305],[1,0,.35],[.070,.274,.025]),('negative',5,'right_3q.png',[95,185,185,305],[-1,0,.35],[-.070,.275,.025])]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18);sheet=Image.new('RGB',(512*4,548*2),'#eeeae5');draw=ImageDraw.Draw(sheet);manifest=[]
    for row,(name,view,image_file,box,direction,target)in enumerate(specs):
        # A square crop keeps camera pixels isotropic. Coordinates remain
        # integer source-image centers, exactly as the source-view fitting.
        x0,y0,x1,y1=box;side=max(x1-x0,y1-y0);cx=(x0+x1)/2;cy=(y0+y1)/2;crop=[cx-side/2,cy-side/2,cx+side/2,cy+side/2];factor=512/side
        c=dict(fit['cameras'][view]);c['scale']*=factor;c['tx']=(c['tx']-crop[0])*factor;c['ty']=(c['ty']-crop[1])*factor
        source=Image.open(Path(a.refs)/image_file).convert('RGB').crop(tuple(crop)).resize((512,512),Image.Resampling.LANCZOS)
        clay,normal,ids,bary=render(sv,top,c,backend);oblique,_,_,_=render(sv,top,camera(direction,target),backend)
        images=[source,clay,normal,oblique]
        for col,(title,im)in enumerate(zip(['source','actual L2 clay','actual L2 normal','oblique clay'],images)):
            draw.text((col*512+8,row*548+8),name+' | '+title,font=font,fill='#252b30');sheet.paste(im,(col*512,row*548+36));im.save(out/f'{name}-{title.replace(" ","-")}.png')
        np.savez_compressed(out/(name+'-hits.npz'),face_id=ids,bary=bary,camera_R=c['R'],scale=c['scale'],translation=[c['tx'],c['ty']])
        manifest.append({'name':name,'view':view,'source_crop':crop,'camera':c,'oblique_camera':camera(direction,target)})
    sheet.save(out/'ear-closeups.png')
    (out/'ear-cameras.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'output':str(out),'sha256':hashlib.sha256(v.astype('<f4').tobytes()).hexdigest()}))


if __name__=='__main__':main()
