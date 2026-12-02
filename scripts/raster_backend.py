"""Small optional native raster backend for precise offline GNM baking/QA."""
from pathlib import Path
import ctypes as C
import subprocess
import numpy as np


def _ptr(x):return x.ctypes.data_as(C.c_void_p)


class RasterBackend:
    def __init__(self):
        source=Path(__file__).with_name('texture_raster.cpp')
        cache=source.parent.parent/'.work'/'raster'
        cache.mkdir(parents=True,exist_ok=True)
        target=cache/'texture_raster.so'
        if not target.exists() or target.stat().st_mtime<source.stat().st_mtime:
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(source),'-o',str(target)],check=True)
        self.lib=C.CDLL(str(target))
        for name in ['raster_depth','raster_hits','raster_uv','raster_uv_mask','render_texture']:getattr(self.lib,name).restype=None

    def depth(self,projected,faces,size=512):
        projected=np.ascontiguousarray(projected,dtype=np.float32);faces=np.ascontiguousarray(faces,dtype=np.uint32)
        out=np.empty((size,size),dtype=np.float32)
        self.lib.raster_depth(size,size,len(faces),_ptr(faces),_ptr(projected),_ptr(out))
        return out

    def hits(self,projected,faces,size=512):
        """Return visible depth, input face ID and three barycentric weights.

        Samples are at (x+.5, y+.5) in supplied projected coordinates. Greater
        z is nearer the camera. Background is depth=-1e8, face_id=-1, bary=0.
        Both triangle sides participate, matching the existing depth renderer.
        """
        projected=np.ascontiguousarray(projected,dtype=np.float32)
        faces=np.ascontiguousarray(faces,dtype=np.uint32)
        if projected.ndim!=2 or projected.shape[1]!=3 or not np.isfinite(projected).all():
            raise ValueError('Expected finite projected vertices [N,3]')
        if faces.ndim!=2 or faces.shape[1]!=3 or (faces.size and faces.max()>=len(projected)):
            raise ValueError('Expected valid triangle indices [T,3]')
        if not isinstance(size,int) or size<1:
            raise ValueError('Raster size must be a positive integer')
        depth=np.empty((size,size),dtype=np.float32)
        face_id=np.empty((size,size),dtype=np.int32)
        bary=np.empty((size,size,3),dtype=np.float32)
        self.lib.raster_hits(size,size,len(faces),_ptr(faces),_ptr(projected),_ptr(depth),_ptr(face_id),_ptr(bary))
        return depth,face_id,bary

    def uv_surface(self,vertices,normals,faces,uv,uvfaces,size):
        vertices=np.ascontiguousarray(vertices,dtype=np.float32);normals=np.ascontiguousarray(normals,dtype=np.float32)
        faces=np.ascontiguousarray(faces,dtype=np.uint32);uv=np.ascontiguousarray(uv,dtype=np.float32);uvfaces=np.ascontiguousarray(uvfaces,dtype=np.uint32)
        pmap=np.zeros((size,size,3),dtype=np.float32);nmap=np.zeros_like(pmap);mask=np.zeros((size,size),dtype=np.uint8)
        self.lib.raster_uv(size,size,len(faces),_ptr(faces),_ptr(uvfaces),_ptr(uv),_ptr(vertices),_ptr(normals),_ptr(pmap),_ptr(nmap),_ptr(mask))
        return pmap,nmap,mask.astype(bool)

    def uv_mask(self,uv,uvfaces,size):
        uv=np.ascontiguousarray(uv,dtype=np.float32);uvfaces=np.ascontiguousarray(uvfaces,dtype=np.uint32)
        mask=np.zeros((size,size),dtype=np.uint8)
        self.lib.raster_uv_mask(size,size,len(uvfaces),_ptr(uvfaces),_ptr(uv),_ptr(mask))
        return mask.astype(bool)

    def render(self,projected,faces,uv,uvfaces,material,skin,eye=None,size=512,hide_teeth=False):
        projected=np.ascontiguousarray(projected,dtype=np.float32);faces=np.ascontiguousarray(faces,dtype=np.uint32)
        uv=np.ascontiguousarray(uv,dtype=np.float32);uvfaces=np.ascontiguousarray(uvfaces,dtype=np.uint32);material=np.ascontiguousarray(material,dtype=np.uint8)
        skin=np.ascontiguousarray(skin,dtype=np.uint8);eye=np.ascontiguousarray(eye if eye is not None else np.zeros((1,1,3)),dtype=np.uint8)
        out=np.empty((size,size,3),dtype=np.uint8);depth=np.empty((size,size),dtype=np.float32);mat=np.empty((size,size),dtype=np.uint8)
        self.lib.render_texture(size,size,len(faces),_ptr(faces),_ptr(uvfaces),_ptr(uv),_ptr(material),_ptr(projected),_ptr(skin),len(skin),_ptr(eye),len(eye) if len(eye)>1 else 0,_ptr(out),_ptr(depth),_ptr(mat),int(hide_teeth))
        return out,depth,mat
