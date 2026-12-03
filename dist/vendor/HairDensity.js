import {Data3DTexture, RedFormat, LinearFilter, Vector3} from './three.module.js';

// A low-resolution optical-density field in groom space. Each strip deposits
// area, so adding tessellation alone does not make a lock more opaque.
const steps=[.65,1.6,3.1,5.5], weights=[.24,.31,.48,.66];
export const densityIntegralGLSL=(field='hairDensity',coord='coord',direction='direction')=>steps.map((step,i)=>
  `texture(${field}, ${coord} + ${direction} * ${step}).r * ${weights[i]}`).join(' + ');

export class HairDensity {
  constructor(patches,width=48,height=72){
    this.patches=patches;
    const layer=width*height;
    this.sum=new Float32Array(layer*width);
    this.bytes=new Uint8Array(this.sum.length);
    this.texture=new Data3DTexture(this.bytes,width,height,width);
    this.texture.format=RedFormat;
    this.texture.minFilter=this.texture.magFilter=LinearFilter;
    this.origin=new Vector3();
    this.size=new Vector3(width,height,width);
    this.cell=.006;
    this.cellUniform={value:this.cell};
  }

  update(xyz){
    let xmin=Infinity,ymin=Infinity,zmin=Infinity,xmax=-Infinity,ymax=-Infinity,zmax=-Infinity;
    const {patches}=this;
    for(const {start,columns,rows} of patches){
      for(let j=0;j<=rows;j++){
        const i=3*(start+j*(columns+1));
        xmin=Math.min(xmin,xyz[i]);xmax=Math.max(xmax,xyz[i]);
        ymin=Math.min(ymin,xyz[i+1]);ymax=Math.max(ymax,xyz[i+1]);
        zmin=Math.min(zmin,xyz[i+2]);zmax=Math.max(zmax,xyz[i+2]);
      }
    }
    this.setBounds(xmin,ymin,zmin,xmax,ymax,zmax,.001);
    const {origin,cell}=this;
    for(const {start,columns,rows} of patches){
      for(let j=0;j<rows;j++){
        const a=3*(start+j*(columns+1)),b=a+3*columns,c=b+3,d=c+3*columns;
        const dx=.5*(xyz[c]+xyz[d]-xyz[a]-xyz[b]);
        const dy=.5*(xyz[c+1]+xyz[d+1]-xyz[a+1]-xyz[b+1]);
        const dz=.5*(xyz[c+2]+xyz[d+2]-xyz[a+2]-xyz[b+2]);
        const ux=.5*(xyz[b]+xyz[d]-xyz[a]-xyz[c]);
        const uy=.5*(xyz[b+1]+xyz[d+1]-xyz[a+1]-xyz[c+1]);
        const uz=.5*(xyz[b+2]+xyz[d+2]-xyz[a+2]-xyz[c+2]);
        const area=Math.hypot(dy*uz-dz*uy,dz*ux-dx*uz,dx*uy-dy*ux);
        const samples=Math.max(1,Math.ceil(Math.hypot(dx,dy,dz)/cell));
        const mass=area/(cell*cell*samples)*(columns===3?.9:.55);
        for(let n=0;n<samples;n++){
          const t=(n+.5)/samples;
          const x=(.5*(xyz[a]+xyz[b])+dx*t-origin.x)/cell-.5;
          const y=(.5*(xyz[a+1]+xyz[b+1])+dy*t-origin.y)/cell-.5;
          const z=(.5*(xyz[a+2]+xyz[b+2])+dz*t-origin.z)/cell-.5;
          this.deposit(x,y,z,mass);
        }
      }
    }
    this.encode(155);
  }

  setBounds(xmin,ymin,zmin,xmax,ymax,zmax,precision){
    const {x:width,y:height}=this.size;
    const cell=this.cell=precision*Math.max(1,Math.ceil(Math.max(
      (xmax-xmin)/(width-8),(ymax-ymin)/(height-8),(zmax-zmin)/(width-8))/precision));
    this.origin.set(Math.floor(xmin/cell)-4,Math.floor(ymin/cell)-4,Math.floor(zmin/cell)-4).multiplyScalar(cell);
    this.cellUniform.value=cell;
    this.sum.fill(0);
  }

  deposit(x,y,z,mass){
    const {x:width,y:height}=this.size,layer=width*height,sum=this.sum;
    const ix=Math.floor(x),iy=Math.floor(y),iz=Math.floor(z);
    if(ix<0||iy<0||iz<0||ix>=width-1||iy>=height-1||iz>=width-1)return;
    const fx=x-ix,fy=y-iy,fz=z-iz;
    for(let v=0;v<2;v++)for(let w=0;w<2;w++){
      const k=ix+(iy+v)*width+(iz+w)*layer;
      const amount=mass*(v?fy:1-fy)*(w?fz:1-fz);
      sum[k]+=amount*(1-fx);sum[k+1]+=amount*fx;
    }
  }

  encode(scale){
    const {sum,bytes}=this;
    for(let i=0;i<bytes.length;i++)bytes[i]=Math.min(255,Math.round(scale*sum[i]));
    this.texture.needsUpdate=true;
  }

  // Resolve the first 12 mm separately from the moving bulk. Integrate actual
  // filament diameter times segment length, including exposed temple roots.
  updateRoots(roots,vertices,xyz,radii,coverage){
    let xmin=Infinity,ymin=Infinity,zmin=Infinity,xmax=-Infinity,ymax=-Infinity,zmax=-Infinity;
    for(const root of roots){
      const k=root*3;
      xmin=Math.min(xmin,xyz[k]);xmax=Math.max(xmax,xyz[k]);
      ymin=Math.min(ymin,xyz[k+1]);ymax=Math.max(ymax,xyz[k+1]);
      zmin=Math.min(zmin,xyz[k+2]);zmax=Math.max(zmax,xyz[k+2]);
    }
    this.setBounds(xmin-.012,ymin-.012,zmin-.012,xmax+.012,ymax+.012,zmax+.012,.00025);
    const {origin,cell}=this;
    for(const root of roots){
      let remaining=.012,i=root;
      while(remaining>0 && vertices[i].after!==i){
        const next=vertices[i].after,a=3*i,b=3*next;
        const dx=xyz[b]-xyz[a],dy=xyz[b+1]-xyz[a+1],dz=xyz[b+2]-xyz[a+2];
        const length=Math.hypot(dx,dy,dz),exposed=Math.min(length,remaining);
        const steps=Math.max(1,Math.ceil(2*exposed/cell));
        const mass=(Math.abs(radii[i])*coverage[i]+Math.abs(radii[next])*coverage[next])*exposed/(steps*cell*cell);
        for(let j=0;j<steps;j++){
          const t=(j+.5)*exposed/(steps*Math.max(1e-9,length));
          this.deposit((xyz[a]+t*dx-origin.x)/cell-.5,(xyz[a+1]+t*dy-origin.y)/cell-.5,
            (xyz[a+2]+t*dz-origin.z)/cell-.5,mass);
        }
        remaining-=exposed;i=next;
      }
    }
    this.encode(255);
  }

  // Trilinear texture lookup in voxel coordinates.
  sample(px,py,pz){
    const data=this.bytes;
    const {x:width,y:height}=this.size,layer=width*height;
    const ix=Math.floor(px),iy=Math.floor(py),iz=Math.floor(pz);
    if(ix<0||iy<0||iz<0||ix>=width-1||iy>=height-1||iz>=width-1)return 0;
    const fx=px-ix,fy=py-iy,fz=pz-iz,k=ix+iy*width+iz*layer;
    let value=0;
    for(let v=0;v<2;v++)for(let w=0;w<2;w++){
      const a=k+v*width+w*layer;
      value+=(data[a]*(1-fx)+data[a+1]*fx)*(v?fy:1-fy)*(w?fz:1-fz);
    }
    return value/255;
  }

  opticalDepth(x,y,z,lx,ly,lz){
    let depth=0;
    for(let j=0;j<steps.length;j++){
      const t=steps[j];
      depth+=weights[j]*this.sample(x+t*lx,y+t*ly,z+t*lz);
    }
    return depth;
  }
}
