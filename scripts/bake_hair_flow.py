"""Trace the outer hair flow over a bound 3D guide surface using four reference views."""
import argparse,json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates

from bake_center_part import ASSETS, hair_mask, project


def line_tensor(photo):
    # A bandpass attenuates shading gradients wider than a small lock.
    luminance=cv2.cvtColor(photo,cv2.COLOR_RGB2GRAY).astype(float)
    signal=np.log1p(luminance)
    detail=gaussian_filter(signal,.70)-gaussian_filter(signal,4.0)
    gy,gx=np.gradient(detail)
    xx,xy,yy=[gaussian_filter(v,2.2) for v in (gx*gx,gx*gy,gy*gy)]
    energy=xx+yy
    coherence=np.hypot(xx-yy,2*xy)/(energy+1.e-8)
    direction=.5*np.arctan2(2*xy,xx-yy)
    return np.cos(direction),np.sin(direction),coherence**2*energy/(energy+.0009)


def trace(surface,photos,cameras,midline):
    axes=np.linspace(0,1,65)
    uv=np.stack(np.meshgrid(axes,axes,indexing='ij'),axis=-1)
    tensors=[line_tensor(image) for image in photos]
    masks=[hair_mask(image) for image in photos]
    traced=[]
    for side,bank in enumerate(surface):
        dense=RegularGridInterpolator((np.linspace(0,1,37),np.linspace(0,1,33)),bank)(uv)
        lhs=np.zeros(uv.shape[:2]);rhs=np.zeros_like(lhs)
        for view,(camera,tensor,mask) in enumerate(zip(cameras,tensors,masks)):
            points=dense.copy()
            if not side and view in (1,2):
                points[...,0]=2*midline-points[...,0]
            normal=np.cross(np.gradient(points,axis=0),np.gradient(points,axis=1))
            normal/=np.maximum(1.e-9,np.linalg.norm(normal,axis=-1,keepdims=True))
            radial=points-[midline,.309,.031]
            radial[...,1]=np.maximum(radial[...,1],0)
            normal*=np.sign(np.sum(normal*radial,axis=-1,keepdims=True))
            facing=np.maximum(0,normal@np.asarray(camera['R'])[2])
            xy=project(points,camera)
            pixels=xy[...,::-1].transpose(2,0,1)
            gx,gy,reliability=[map_coordinates(a,pixels,order=1) for a in tensor]
            weight=reliability*facing**2*map_coordinates(mask.astype(float),pixels,order=1)
            du,dt=np.gradient(xy,1/64,axis=(0,1))
            width=np.hypot(du[...,0],du[...,1])
            gu=gx*du[...,0]+gy*du[...,1]
            gt=gx*dt[...,0]+gy*dt[...,1]
            # Reliability falls as the cross-guide axis foreshortens.
            weight/=width**2+100
            lhs+=weight*gu*gu
            rhs-=weight*gu*gt
        rate=gaussian_filter(rhs,1.35)/(gaussian_filter(lhs,1.35)+.085)
        rate=np.clip(rate,-2.5,2.5)
        paths=np.zeros_like(rate);pos=axes.copy()
        for step in range(1,65):
            speed=np.interp(pos,axes,.5*(rate[:,step-1]+rate[:,step]))
            ease=np.clip(18*pos,0,1)*np.clip(18*(1-pos),0,1)
            # Integrate an order-preserving family between the hairline and
            # the rear seam, with a weak pull towards the parent bundle.
            next_pos=pos+(ease*speed-3.5*(pos-axes))/64
            pos=np.clip(next_pos,axes-.15,axes+.15)
            paths[:,step]=pos-axes
        traced.append(paths)
    return np.round(np.asarray(traced)*32768).astype('<i2')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo',type=Path)
    parser.add_argument('--surface',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    sheet=np.asarray(Image.open(args.photo).convert('RGB'))
    if sheet.shape!=(1024,1536,3):raise ValueError('Expected six 512 px camera tiles')
    photos=[sheet[(i//3)*512:(i//3+1)*512,(i%3)*512:(i%3+1)*512] for i in range(4)]
    fit=json.loads((ASSETS/'fitted.json').read_bytes())
    midline=json.loads((ASSETS/fit['faceSymmetryFile']).read_bytes())['planeXMetres']
    surface=np.array(json.loads(args.surface.read_bytes())).reshape(2,37,33,3)
    output=trace(surface,photos,fit['cameras'][:4],midline)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    output.tofile(args.out)


if __name__=='__main__':main()
