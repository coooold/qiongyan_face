"""Fit the optional groom and bake hair-only color from four 512px reference tiles.

Usage: python scripts/bake_center_part.py sheet.png --guides neutral-guides.json
The guide grid is emitted by scripts/export_hair_guides.mjs. All projections
use the fitted head's existing cameras. Only hair assets are written.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates


ASSETS = Path(__file__).resolve().parents[1] / 'dist/assets'
MID = -.0003175994788762182


def project(points, camera):
    local = points @ np.asarray(camera['R']).T
    return local[..., :2]*[camera['scale'], -camera['scale']]+[camera['tx'], camera['ty']]


def hair_mask(rgb):
    # Retain the connected dark hair mass. Isolated eyes, brows, clothing,
    # skin and the page background never enter the texture sampling domain.
    rgb = rgb.astype(float)
    dark = (rgb.mean(2)<116) & (np.ptp(rgb,axis=2)<46)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype('uint8'))
    return labels == 1+np.argmax(stats[1:,cv2.CC_STAT_AREA])


def boundaries(mask):
    rows = np.where(mask.sum(1)>5)[0]
    lo = np.argmax(mask,axis=1)
    hi = mask.shape[1]-1-np.argmax(mask[:,::-1],axis=1)
    return (rows[0], np.interp(np.arange(512),rows,lo[rows]),
            np.interp(np.arange(512),rows,hi[rows]))


def fit_shell(grid,cameras,masks):
    result = grid.copy()
    u = np.linspace(0,1,37)[:,None,None]
    v = np.linspace(0,1,33)[None,:,None]
    # Corresponding part, temple, ear tuck and first hanging samples.
    front = np.array([[278,135],[305,140],[328,151],[349,172],[364,193],
                      [376,214],[380,234],[390,217],[399,209],[407,229],
                      [410,252],[412,281],[416,313],[422,350],[431,390],
                      [441,429],[449,455]])
    profile = np.array([[100,125],[112,129],[128,149],[149,177],[173,202],
                        [196,221],[220,239],[251,220],[276,214],[282,232],
                        [285,255],[286,286],[287,316],[287,349],[297,390],
                        [319,429],[351,461]])
    def matrix(c):
        return np.array(c['R'])[:2]*np.array([[c['scale']],[-c['scale']]])
    A = np.vstack([matrix(cameras[0]),matrix(cameras[2])])
    targets=np.hstack([front-[cameras[0]['tx'],cameras[0]['ty']],
                       profile-[cameras[2]['tx'],cameras[2]['ty']]])
    edge=targets @ np.linalg.pinv(A).T
    edge=np.stack([np.interp(np.arange(33),np.arange(0,33,2),a) for a in edge.T],axis=-1)
    for side in range(2):
        target=edge.copy()
        if side==0:target[:,0]=2*MID-target[:,0]
        hem=.025+.008*np.sin(np.pi*u)
        result[side,:,:,1:2]+=hem*np.maximum(0,2*v-1)**1.3
        result[side]+=(target-result[side,0])*(1-u)**6
    origin = result.copy()
    origin[...,0]=MID
    origin[...,1]=np.minimum(origin[...,1],.309)
    origin[...,2]=.031
    direction=result-origin
    direction/=np.maximum(1e-10,np.linalg.norm(direction,axis=-1,keepdims=True))
    limits=[boundaries(m) for m in masks]
    def inside(points):
        ok=np.ones(points.shape[:-1],bool)
        for i,(c,limit) in enumerate(zip(cameras,limits)):
            for mirrored in ([False,True] if i in (1,2) else [False]):
                p=points.copy()
                if mirrored:p[...,0]=2*MID-p[...,0]
                q=project(p,c)
                top,left,right=limit
                x,y=q[...,0],q[...,1]
                # Continue the side envelope through the photographic bust crop.
                row=np.clip(y,0,461)
                ok&=(y>=top)&(x>=np.interp(row,np.arange(512),left))&(x<=np.interp(row,np.arange(512),right))
        return ok
    lo=np.full(result.shape[:-1],-.012);hi=np.full_like(lo,.046)
    for _ in range(16):
        mid=(lo+hi)*.5
        ok=inside(result+direction*mid[...,None])
        lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
    radial=gaussian_filter(lo,(0,1.1,.85))
    # The hairline is internal to the silhouette. Keep its measured fold and
    # bring the combed volume into the exterior envelope behind it.
    weight=1-(1-u)**5*(1-np.clip((v-.38)*6,0,1))
    result+=direction*radial[...,None]*weight
    delta=result-grid
    # Average the two observations in the same groom coordinates.
    flip=np.array([-1,1,1])
    delta[1]=(delta[1]+delta[0]*flip)*.5
    delta[0]=delta[1]*flip
    return grid+delta


def bake_texture(surface,cameras,images,masks):
    # UV never changes with camera or pose. Use only surface-facing samples and
    # extend valid boundary hair texels into small grazing/occluded regions.
    width,height=1536,1024
    t,u=np.mgrid[0:height,0:width]
    coords=[u/(width-1)*36,t/(height-1)*32]
    panels=[]
    for side,grid in enumerate(surface):
        p=np.stack([map_coordinates(grid[...,axis],coords,order=3,mode='nearest') for axis in range(3)],axis=-1)
        normal=np.cross(np.gradient(p,axis=1),np.gradient(p,axis=0))
        normal*=1 if side else -1
        normal/=np.maximum(1e-14,np.linalg.norm(normal,axis=2,keepdims=True))
        outward=p-[MID,.309,.031];outward[...,1]=np.maximum(outward[...,1],0)
        normal*=np.where((normal*outward).sum(2)>=0,1,-1)[...,None]
        total=np.zeros_like(p);mass=np.zeros(p.shape[:2])
        for i,(c,rgb,mask) in enumerate(zip(cameras,images,masks)):
            inward=distance_transform_edt(mask)
            safe=inward>1.8
            nearest=distance_transform_edt(~safe,return_distances=False,return_indices=True)
            padded=rgb[nearest[0],nearest[1]]
            point=p.copy();n=normal.copy()
            if not side and i in (1,2):
                point[...,0]=2*MID-point[...,0];n[...,0]*=-1
            q=project(point,c).astype('float32')
            def sample(im):
                return cv2.remap(im,q[...,0],q[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            distance=sample((inward-distance_transform_edt(~mask)).astype('float32'))
            facing=np.maximum(0,n@np.array(c['R'])[2])
            w=(.002+facing**5)*np.exp(-.09*np.maximum(0,2-distance))
            total+=sample(padded)*w[...,None];mass+=w
        panels.append(total/np.maximum(mass[...,None],1e-12))
    rgb=np.uint8(np.clip(np.concatenate(panels,axis=1),0,255))
    return Image.fromarray(rgb)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sheet',type=Path)
    parser.add_argument('--guides',type=Path,required=True)
    args=parser.parse_args()
    sheet=np.array(Image.open(args.sheet).convert('RGB'))
    if sheet.shape!=(1024,1536,3):raise ValueError('Expected six 512px reference tiles')
    cameras=json.loads((ASSETS/'fitted.json').read_bytes())['cameras'][:4]
    images=[sheet[i//3*512:i//3*512+512,i%3*512:i%3*512+512] for i in range(4)]
    masks=[hair_mask(rgb) for rgb in images]
    grid=np.array(json.loads(args.guides.read_bytes())).reshape(2,37,33,3)
    surface=fit_shell(grid,cameras,masks)
    (surface-grid).astype('<f4').tofile(ASSETS/'center-part-offsets.bin')
    color=bake_texture(surface,cameras,images,masks)
    alpha=Image.open(ASSETS/'center-part-fibers.png').getchannel('A').resize((color.width//2,color.height))
    coverage=Image.new('L',color.size)
    coverage.paste(alpha,(0,0));coverage.paste(alpha,(alpha.width,0))
    color.putalpha(coverage)
    color.save(ASSETS/'center-part-color.webp',quality=95,method=6)


if __name__=='__main__':main()
