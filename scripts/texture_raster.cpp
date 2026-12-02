// Deterministic CPU triangle rasterization for offline texture QA and baking.
// Built locally as a shared object by raster_backend.py; not a runtime dependency.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

template<class FN> static void each_pixel(const float *a,const float *b,const float *c,int w,int h,FN fn,float sample_offset=0.f){
 const double den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);
 if(std::abs(den)<1e-12)return;
 const int minx=std::max(0,(int)std::floor(std::min({a[0],b[0],c[0]})));
 const int maxx=std::min(w-1,(int)std::ceil(std::max({a[0],b[0],c[0]})));
 const int miny=std::max(0,(int)std::floor(std::min({a[1],b[1],c[1]})));
 const int maxy=std::min(h-1,(int)std::ceil(std::max({a[1],b[1],c[1]})));
 for(int y=miny;y<=maxy;y++)for(int x=minx;x<=maxx;x++){
  const float u=((b[1]-c[1])*(x+sample_offset-c[0])+(c[0]-b[0])*(y+sample_offset-c[1]))/den;
  const float v=((c[1]-a[1])*(x+sample_offset-c[0])+(a[0]-c[0])*(y+sample_offset-c[1]))/den;
  const float t=1-u-v;
  if(u>=-1e-5f&&v>=-1e-5f&&t>=-1e-5f)fn(y*w+x,u,v,t);
 }
}

// Exact visible surface correspondence for inverse contour fitting. Unlike the
// legacy integer-center render audit above, this API samples (x + .5, y + .5).
// Barycentric weights refer to the original input face order; greater z wins.
extern "C" void raster_hits(int w,int h,int triangles,const uint32_t *faces,const float *projected,float *depth,int32_t *face_id,float *bary){
 std::fill(depth,depth+w*h,-1e8f);
 std::fill(face_id,face_id+w*h,-1);
 std::fill(bary,bary+3*w*h,0.f);
 for(int f=0;f<triangles;f++){
  const float *a=projected+3*faces[3*f],*b=projected+3*faces[3*f+1],*c=projected+3*faces[3*f+2];
  each_pixel(a,b,c,w,h,[&](int p,float u,float v,float t){
   const float z=u*a[2]+v*b[2]+t*c[2];
   if(z<=depth[p])return;
   depth[p]=z;face_id[p]=f;
   bary[3*p]=u;bary[3*p+1]=v;bary[3*p+2]=t;
  },.5f);
 }
}

extern "C" void raster_depth(int w,int h,int triangles,const uint32_t *faces,const float *projected,float *depth){
 std::fill(depth,depth+w*h,-1e8f);
 for(int f=0;f<triangles;f++){
  const float *a=projected+3*faces[3*f],*b=projected+3*faces[3*f+1],*c=projected+3*faces[3*f+2];
  each_pixel(a,b,c,w,h,[&](int p,float u,float v,float t){depth[p]=std::max(depth[p],u*a[2]+v*b[2]+t*c[2]);});
 }
}

extern "C" void raster_uv(int w,int h,int triangles,const uint32_t *faces,const uint32_t *uvfaces,const float *uv,const float *vertices,const float *normals,float *pmap,float *nmap,uint8_t *mask){
 for(int f=0;f<triangles;f++){
  const uint32_t *gi=faces+3*f,*ui=uvfaces+3*f;
  const float a[2]={uv[2*ui[0]]*(w-1),(1-uv[2*ui[0]+1])*(h-1)};
  const float b[2]={uv[2*ui[1]]*(w-1),(1-uv[2*ui[1]+1])*(h-1)};
  const float c[2]={uv[2*ui[2]]*(w-1),(1-uv[2*ui[2]+1])*(h-1)};
  each_pixel(a,b,c,w,h,[&](int p,float u,float v,float t){
   mask[p]=1;
   for(int k=0;k<3;k++){
    pmap[3*p+k]=u*vertices[3*gi[0]+k]+v*vertices[3*gi[1]+k]+t*vertices[3*gi[2]+k];
    nmap[3*p+k]=u*normals[3*gi[0]+k]+v*normals[3*gi[1]+k]+t*normals[3*gi[2]+k];
   }
  });
 }
}

extern "C" void raster_uv_mask(int w,int h,int triangles,const uint32_t *uvfaces,const float *uv,uint8_t *mask){
 for(int f=0;f<triangles;f++){
  const uint32_t *ui=uvfaces+3*f;
  const float a[2]={uv[2*ui[0]]*(w-1),(1-uv[2*ui[0]+1])*(h-1)};
  const float b[2]={uv[2*ui[1]]*(w-1),(1-uv[2*ui[1]+1])*(h-1)};
  const float c[2]={uv[2*ui[2]]*(w-1),(1-uv[2*ui[2]+1])*(h-1)};
  each_pixel(a,b,c,w,h,[&](int p,float,float,float){mask[p]=1;});
 }
}

static void sample_rgb(const uint8_t *image,int size,float u,float v,float *rgb){
 const float x=std::clamp(u,0.f,1.f)*(size-1),y=(1-std::clamp(v,0.f,1.f))*(size-1);
 const int x0=(int)x,y0=(int)y,x1=std::min(x0+1,size-1),y1=std::min(y0+1,size-1);
 const float sx=x-x0,sy=y-y0;
 for(int k=0;k<3;k++)rgb[k]=(1-sy)*((1-sx)*image[3*(y0*size+x0)+k]+sx*image[3*(y0*size+x1)+k])+sy*((1-sx)*image[3*(y1*size+x0)+k]+sx*image[3*(y1*size+x1)+k]);
}

extern "C" void render_texture(int w,int h,int triangles,const uint32_t *faces,const uint32_t *uvfaces,const float *uv,const uint8_t *material,const float *projected,const uint8_t *skin,int skin_size,const uint8_t *eye,int eye_size,uint8_t *rgb,float *depth,uint8_t *material_map,int hide_teeth){
 std::fill(rgb,rgb+3*w*h,255);std::fill(depth,depth+w*h,-1e8f);std::fill(material_map,material_map+w*h,255);
 // Oral entries reproduce the browser's neutral .10 linear cavity multiplier.
 // Their geometry remains in the depth buffer and occludes deeper surfaces.
 const float palette[7][3]={{198,172,166},{79.2f,77.0f,71.6f},{54.9f,29.6f,29.2f},{54.9f,28.0f,30.7f},{166,148,152},{99,79,67},{35,27,25}};
 for(int f=0;f<triangles;f++){
  const int mat=material[f];
  if(hide_teeth&&mat==1)continue;
  const uint32_t *gi=faces+3*f,*ui=uvfaces+3*f;
  const float *a=projected+3*gi[0],*b=projected+3*gi[1],*c=projected+3*gi[2];
  each_pixel(a,b,c,w,h,[&](int p,float u,float v,float t){
   const float z=u*a[2]+v*b[2]+t*c[2];if(z<=depth[p])return;
   const float tu=u*uv[2*ui[0]]+v*uv[2*ui[1]]+t*uv[2*ui[2]],tv=u*uv[2*ui[0]+1]+v*uv[2*ui[1]+1]+t*uv[2*ui[2]+1];
   float color[3];
   if(mat==0)sample_rgb(skin,skin_size,tu,tv,color);
   else if(mat>=4&&eye_size>0)sample_rgb(eye,eye_size,tu,tv,color);
   else for(int k=0;k<3;k++)color[k]=palette[mat][k];
   for(int k=0;k<3;k++)rgb[3*p+k]=(uint8_t)std::clamp(std::round(color[k]),0.f,255.f);
   depth[p]=z;material_map[p]=mat;
  });
 }
}
