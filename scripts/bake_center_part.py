"""Fit the optional groom geometry from four 512px reference tiles.

Usage: python scripts/bake_center_part.py sheet.png --guides neutral-guides.json --out candidate.bin
The guide grid is emitted by scripts/export_hair_guides.mjs. All projections
use the fitted head's existing cameras. Only hair assets are written.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr


ASSETS = Path(__file__).resolve().parents[1] / 'dist/assets'



def project(points, camera):
    local = points @ np.asarray(camera['R']).T
    return local[..., :2]*[camera['scale'], -camera['scale']]+[camera['tx'], camera['ty']]


def hair_mask(rgb):
    # Retain the connected dark hair mass. Isolated eyes, brows, clothing,
    # skin and the page background never enter the texture sampling domain.
    rgb = rgb.astype(float)
    dark = (rgb.mean(2)<116) & (np.ptp(rgb,axis=2)<30)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype('uint8'))
    ids=[1+np.argmax(stats[1:,cv2.CC_STAT_AREA])]
    for label,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area>280 and h>65 and y+h>370:ids.append(label)
    return np.isin(labels,ids)


def boundaries(mask):
    rows = np.where(mask.sum(1)>5)[0]
    lo = np.argmax(mask,axis=1)
    hi = mask.shape[1]-1-np.argmax(mask[:,::-1],axis=1)
    return (rows[0], np.interp(np.arange(512),rows,lo[rows]),
            np.interp(np.arange(512),rows,hi[rows]))


def refine_outline(grid,cameras,masks):
    """Fit a smooth, low-resolution cage to the outer visible photo boundaries."""
    ids=np.arange(2*37*33).reshape(2,37,33)
    starts=np.r_[ids[:,:-1,:].ravel(),ids[:,:,:-1].ravel()]
    ends=np.r_[ids[:,1:,:].ravel(),ids[:,:,1:].ravel()]
    # 7 x 9 cage per panel. Coordinates of the part and rear seams are shared.
    cage=np.arange(126).reshape(2,7,9)
    cage[1,-1]=cage[0,-1];cage[1,:,0]=cage[0,:,0]
    su,sv=np.indices((37,33));i=np.minimum(su//6,5);j=np.minimum(sv//4,7)
    u=su/6-i;v=sv/4-j
    node=np.stack([cage[:,i,j],cage[:,i+1,j],cage[:,i,j+1],cage[:,i+1,j+1]],axis=-1).reshape(-1,4)
    basis=np.tile(np.stack([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v],axis=-1).reshape(-1,4),(2,1))
    result=grid.copy()
    for _ in range(3):
        rr=[];cc=[];vv=[];rhs=[]
        def equation(columns,values,target):
            rr.extend([len(rhs)]*len(columns));cc.extend(columns);vv.extend(values);rhs.append(target)
        for view,(camera,mask) in enumerate(zip(cameras,masks)):
            screen=project(result.reshape(-1,3),camera)
            matrix=np.array(camera['R'])[:2]*np.array([[camera['scale']],[-camera['scale']]])*.001
            for axis in (0,1):
                along=1-axis
                for level in range(24,455,5):
                    row=mask[level] if axis==0 else mask[:,level]
                    observed=np.flatnonzero(row)
                    if len(observed)<8:continue
                    ya=screen[starts,along];yb=screen[ends,along]
                    hit=np.where((np.minimum(ya,yb)<=level)&(np.maximum(ya,yb)>level))[0]
                    if not hit.size:continue
                    ia=starts[hit];ib=ends[hit]
                    fraction=(level-ya[hit])/(yb[hit]-ya[hit])
                    x=screen[ia,axis]+fraction*(screen[ib,axis]-screen[ia,axis])
                    for lower in (True,False):
                        if axis==1 and (not lower or observed[0]>115):continue
                        if axis==0 and lower and view in (1,2) and level>175:continue
                        k=np.argmin(x) if lower else np.argmax(x)
                        a,b=ia[k],ib[k]
                        target=observed[0] if lower else observed[-1]
                        slope=(screen[b,axis]-screen[a,axis])/(screen[b,along]-screen[a,along])
                        scale=1/np.hypot(1,slope)
                        jac=(matrix[axis]-slope*matrix[along])*scale
                        knots=np.r_[node[a],node[b]]
                        weights=np.r_[basis[a]*(1-fraction[k]),basis[b]*fraction[k]]
                        equation((3*knots[:,None]+np.arange(3)).ravel(),(weights[:,None]*jac).ravel(),
                                 np.clip((target-x[k])*scale,-16,16))
        for axis in range(3):
            for n in np.unique(cage):equation([3*n+axis],[.75],0)
            for a,b in [(cage[:,:-1],cage[:,1:]),(cage[:,:,:-1],cage[:,:,1:])]:
                for na,nb in zip(a.ravel(),b.ravel()):
                    equation([3*na+axis,3*nb+axis],[1.9,-1.9],0)
            for n in cage[:,0,:5].ravel():equation([3*n+axis],[3.0],0)
        design=coo_matrix((vv,(rr,cc)),shape=(len(rhs),126*3)).tocsr()
        move=lsqr(design,rhs,atol=1e-7,btol=1e-7)[0].reshape(-1,3)
        change=(move[node]*basis[...,None]).sum(1).reshape(grid.shape)
        result+=np.clip(change,-6,6)*.00085
    return result


def fit_shell(grid,cameras,masks,midline):
    result = grid.copy()
    u = np.linspace(0,1,37)[:,None,None]
    v = np.linspace(0,1,33)[None,:,None]
    # Corresponding part, temple, ear tuck and first hanging samples.
    front = np.array([[278,135],[305,140],[328,151],[349,172],[364,193],
                      [376,214],[380,226],[390,217],[399,209],[407,229],
                      [410,252],[412,281],[416,313],[422,350],[431,390],
                      [441,429],[449,455]])
    profile = np.array([[100,125],[112,129],[128,149],[149,177],[173,202],
                        [196,219],[220,231],[251,220],[276,214],[282,232],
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
        if side==0:target[:,0]=2*midline-target[:,0]
        hem=.025+.008*np.sin(np.pi*u)
        result[side,:,:,1:2]+=hem*np.maximum(0,2*v-1)**1.3
        result[side]+=(target-result[side,0])*(1-u)**6
    origin = result.copy()
    origin[...,0]=midline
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
                if mirrored:p[...,0]=2*midline-p[...,0]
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
    # The visible side mass lies *behind* the frontal ear tuck. Preserve that
    # interior edge while giving the hanging section its measured full width.
    c=cameras[0]; r=np.array(c['R'])[0]
    for side in range(2):
        panel=result[side]
        q=project(panel,c)
        row=np.minimum(q[...,1],450)
        edge_x=np.interp(row,np.arange(512),limits[0][side+1])
        x_bound=((edge_x-c['tx'])/c['scale']-r[1]*panel[...,1]-r[2]*panel[...,2])/r[0]
        ratio=np.clip((u[...,0]-.23)/.77,0,1)
        desired=midline+(x_bound-midline)*np.cos(ratio*np.pi/2)
        front_mix=np.clip(u[...,0]/.23,0,1)
        desired=panel[0,:,0]+(desired-panel[0,:,0])*np.sin(front_mix*np.pi/2)
        mix=np.clip((v[...,0]-.28)/.22,0,1)
        panel[...,0]+=mix*mix*(3-2*mix)*(desired-panel[...,0])
        # Carry the occipital lengths down the outer profile, keeping the
        # near-ear layers in front of them. This removes the rear nape pinch.
        mirrored=panel.copy()
        if not side:mirrored[...,0]=2*midline-mirrored[...,0]
        cside=cameras[2];rs=np.array(cside['R'])[0]
        qs=project(mirrored,cside)
        right=np.interp(np.minimum(qs[...,1],475),np.arange(512),limits[2][2])
        rear=((right-cside['tx'])/cside['scale']-rs[0]*mirrored[...,0]-rs[1]*mirrored[...,1])/rs[2]
        depth=panel[0,:,2]+(rear-panel[0,:,2])*np.sin(u[...,0]*np.pi/2)
        panel[...,2]+=mix*mix*(3-2*mix)*(depth-panel[...,2])
    delta=result-grid
    # Average the two observations in the same groom coordinates.
    flip=np.array([-1,1,1])
    delta[1]=(delta[1]+delta[0]*flip)*.5
    delta[0]=delta[1]*flip
    # A frontal camera roll shifts the screen-space part relative to the native
    # midline. Do not mirror that image shift into an artificial bald strip.
    delta[:,:,:,0]*=np.clip(np.arange(33)/4,0,1)
    return refine_outline(grid+delta,cameras,masks)


def comb_from_photo(surface,cameras,images,masks,midline):
    # A structure tensor measures local fiber orientation without transferring
    # intensity. Solve for a transverse drift du along each longitudinal step.
    result=surface.copy()
    for side,grid in enumerate(surface):
        support=np.ones((37,33))*.1
        drift=np.zeros_like(support)
        for k,(c,img,mask) in enumerate(zip(cameras,images,masks)):
            panel=grid.copy()
            if not side and k in (1,2):panel[...,0]=2*midline-panel[...,0]
            q=project(panel,c)
            gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY).astype('float32')
            gx=cv2.Sobel(gray,-1,1,0);gy=cv2.Sobel(gray,-1,0,1)
            x=q[...,0].round().astype(int).clip(0,511);y=q[...,1].round().astype(int).clip(0,511)
            xx,xy,yy=[gaussian_filter(a,3)[y,x] for a in (gx*gx,gx*gy,gy*gy)]
            du=np.gradient(q,axis=0);dv=np.gradient(q,axis=1)
            ax=xx*du[...,0]+xy*du[...,1];ay=xy*du[...,0]+yy*du[...,1]
            alignment=-(ax*dv[...,0]+ay*dv[...,1])/(1+ax*du[...,0]+ay*du[...,1])
            normal=np.cross(np.gradient(panel,axis=0),np.gradient(panel,axis=1))
            normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-12)
            radial=panel-[midline,.309,.031];radial[...,1]=np.maximum(0,radial[...,1])
            normal*=np.sign((normal*radial).sum(2))[...,None]
            confidence=np.hypot(xx-yy,2*xy)/(xx+yy+5)
            weight=mask[y,x]*confidence*np.maximum(0,normal@np.array(c['R'])[2])**2
            drift+=weight*np.clip(alignment,-1.2,1.2);support+=weight
        rates=gaussian_filter(drift/support,1.1)
        original=np.arange(37,dtype=float);current=original.copy()
        for j in range(1,33):
            step=np.interp(current,original,rates[:,j-1])*np.sin(current*np.pi/36)
            current=original+np.clip(.88*(current-original)+step,-3.5,3.5)
            for axis in range(3):result[side,:,j,axis]=np.interp(current,original,grid[:,j,axis])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sheet',type=Path)
    parser.add_argument('--guides',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True,help='Output little-endian Float32 XYZ corrections')
    args=parser.parse_args()
    sheet=np.array(Image.open(args.sheet).convert('RGB'))
    if sheet.shape!=(1024,1536,3):raise ValueError('Expected six 512px reference tiles')
    fit=json.loads((ASSETS/'fitted.json').read_bytes())
    cameras=fit['cameras'][:4]
    midline=json.loads((ASSETS/fit['faceSymmetryFile']).read_bytes())['planeXMetres']
    images=[sheet[i//3*512:i//3*512+512,i%3*512:i%3*512+512] for i in range(4)]
    masks=[hair_mask(rgb) for rgb in images]
    grid=np.array(json.loads(args.guides.read_bytes())).reshape(2,37,33,3)
    surface=comb_from_photo(fit_shell(grid,cameras,masks,midline),cameras,images,masks,midline)
    # Round the comb-to-free transition over neighboring guide samples.
    blend=np.exp(-.5*((np.arange(33)-16)/3.4)**2)[None,None,:,None]
    surface+=blend*(gaussian_filter(surface,(0,.45,1.65,0))-surface)
    # Smooth residuals measured on the visible browser hair contour, including
    # the edges that are occluded by the ears and shoulders in different views.
    cage_path = Path(__file__).parent/'data/center-part-fibers/outline-cage.json'
    cage = np.asarray(json.loads(cage_path.read_bytes())['displacements']) * .001
    u, t = np.indices((37, 33)) / np.array([6, 4])[:, None, None]
    i, j = np.minimum(u.astype(int), 5), np.minimum(t.astype(int), 7)
    a, b = (u-i)[..., None], (t-j)[..., None]
    surface += ((1-a)*(1-b)*cage[:, i, j] + a*(1-b)*cage[:, i+1, j]
                + (1-a)*b*cage[:, i, j+1] + a*b*cage[:, i+1, j+1])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    (surface-grid).astype('<f4').tofile(args.out)


if __name__=='__main__':main()
