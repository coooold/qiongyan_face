import {EyeGazeRig} from './EyeGaze.js';

// Pivots and influence radii are in millimetres in the fitted head frame.
// Landmark pivots follow the current fitted model. Other pivots are measured
// relative to its fitted symmetry plane and chin landmark.
const translation = ['间距','高度','前后'];
const contour = [...translation,'宽度','厚度','倾斜','外翻','角度','饱满'];
const midline = ['高度','前后','宽度','长度','角度','饱满'];
const eyelid = [...translation,'长短','宽度','旋转','外翻','角度'];
const brow = [...translation,'长度','宽度','外翻','角度','饱满'];
const cheek = [...translation,'角度','饱满'];
function region(name, pivot, radii, axes, pair = false) {
  return {name,pivot,radii,axes,pair};
}
export const sculptRegions = {
  脸型: [
    region('头部整体',[0,292,60],[106,124,119],['前后','中庭长度','长短','宽窄']),
    region('额头',[0,332,113],[53,31,40],midline),
    region('额头两侧',[39,329,102],[30,32,35],cheek,true),
    region('印堂',27,[17,19,20],midline),
    region('颧骨',[52,281,97],[33,31,36],['左右','高度','前后','长度','角度','饱满'],true),
    region('人中两侧',[9,246,124],[11,11,14],cheek,true),
    region('苹果肌',[34,278,114],[23,20,22],cheek,true),
    region('脸颊',[40,253,100],[30,32,37],cheek,true),
    region('腮帮',[48,236,71],[25,30,38],cheek,true),
    region('下颌整体',[0,212,81],[87,44,80],['前后','高度']),
    region('下颌',11,[28,24,38],contour,true),
    region('下颌角',13,[29,26,39],contour,true),
    region('下巴上方',[0,214,119],[24,15,25],['前后','高度','角度','饱满']),
    region('下巴整体',8,[38,28,43],['前后','高度','角度']),
    region('下巴头',8,[24,20,28],midline),
    region('下巴两侧',9,[20,21,31],contour,true)
  ],
  眉眼: [
    region('眉眼整体',[32,302,111],[41,27,32],['高度','前后','上下间距','左右间距'],true),
    region('眉骨整体',24,[36,18,24],brow,true),
    region('眉头',22,[13,12,17],brow,true),
    region('眉中',24,[18,12,18],brow,true),
    region('眉尾',26,[17,13,18],brow,true),
    region('眼睛整体',[32,294,110],[33,18,22],[...translation,'整体大小','旋转','外翻','角度'],true),
    region('眼球整体',[32,294,104],[24,18,23],['内外','上下'],true),
    region('上眼皮头',43,[13,9,14],eyelid,true),
    region('上眼皮尾',44,[13,9,14],eyelid,true),
    region('下眼皮',47,[21,9,14],eyelid,true),
    region('内眼角',42,[11,10,13],eyelid,true),
    region('外眼角',45,[13,11,14],eyelid,true)
  ],
  鼻子: [
    region('鼻子整体',[0,271,127],[28,36,30],['高度','前后','左右','大小','倾斜','角度']),
    region('鼻根',27,[16,14,19],midline),
    region('鼻梁上方',28,[15,16,20],midline),
    region('鼻梁',29,[17,22,22],['高度','前后','侧移','宽度','倾斜','角度','饱满']),
    region('鼻梁两侧',[8,276,124],[10,17,15],cheek,true),
    region('鼻头整体',30,[23,19,24],midline),
    region('鼻尖',30,[14,13,17],midline),
    region('鼻翼',35,[13,13,16],[...translation,'厚度','宽度','倾斜','外翻','角度','饱满'],true),
    region('鼻底',33,[17,12,18],midline)
  ],
  唇部: [
    region('嘴唇整体',[0,232,124],[34,21,24],['高度','前后','大小']),
    region('口轮匝肌',[23,233,116],[18,19,23],['间距','前后','外翻','角度','饱满'],true),
    region('上唇整体',51,[31,14,20],['高度','前后','厚度']),
    region('上唇中',51,[13,10,14],midline),
    region('上唇两侧',53,[13,10,15],contour,true),
    region('下唇整体',57,[29,14,20],['高度','前后','厚度']),
    region('下唇中',57,[15,10,14],midline),
    region('下唇两侧',55,[14,11,14],contour,true),
    region('嘴角',54,[15,12,16],contour,true)
  ],
  耳朵: [
    region('耳朵整体',[77,278,25],[29,46,34],['间距','高低','前后','大小','外翻','倾斜','角度'],true),
    region('耳廓',[78,292,24],[24,24,25],['间距','高低','前后','角度'],true),
    region('耳垂',[77,257,28],[18,18,21],['间距','高低','前后','大小','角度'],true)
  ]
};
export function readSculptValues(input) {
  const values = {};
  for (const regions of Object.values(sculptRegions)) for (const region of regions) {
    for (const side of region.pair ? ['L','R'] : ['C']) for (const axis of region.axes) {
      const key = [region.name,side,axis].join('/');
      const v = input?.[key];
      if (Number.isFinite(v) && v !== 50) values[key] = Math.max(0,Math.min(100,Math.round(v)));
    }
  }
  return values;
}

// Each local field fades to zero with zero boundary slope. The affine terms
// act about the selected pivot. Surrounding tissue shares the same continuous
// field across mesh labels (including the two surfaces at the lip seam).
function displacement(axis,x,y,z,radii,paired) {
  const [rx,ry,rz] = radii;
  const step = Math.min(rx,ry,rz)*0.13;
  switch(axis) {
    case '左右': case '侧移': case '内外': case '间距': case '左右间距': return [step,0,0];
    case '高低': case '上下': case '高度': return [0,step,0];
    case '前后': return [0,0,step];
    case '上下间距': return [0,y*.18,0];
    case '中庭长度': {
      // Vary the brow-to-nose span, carrying the lower face with the nose.
      const t=Math.max(0,Math.min(1,(13-y)/50));
      return [0,-step*t*t*(3-2*t),0];
    }
    case '宽窄': case '宽度': return [x*.18,0,0];
    case '长度': case '长短': return paired ? [x*.13,y*.06,0] : [0,y*.18,0];
    case '厚度': return [0,y*.12,z*.14];
    case '整体大小': case '大小': return [x*.13,y*.13,z*.13];
    case '倾斜': case '旋转': return [-y*.14,x*.14,0];
    case '外翻': return [z*.16,0,-x*.16];
    case '角度': return [0,-z*.17,y*.17];
    case '饱满': return [x*.04,y*.04,step*0.85+z*.07];
    default: throw Error('未知捏脸参数 '+axis);
  }
}
// Keep teeth, gums and tongue on their existing GNM animation. Give the
// adjacent lining a fixed collar and ease the edit into the external lips.
function oralFreedom(model,rest) {
  const cells=new Map(),size=.014,freedom=new Float32Array(model.numVertices).fill(1);
  const distance=new Float32Array(model.numVertices).fill(.012),queue=[];
  const cell=(v,a)=>Math.floor(rest[3*v+a]/size);
  const key=(x,y,z)=>[x,y,z].join(',');
  for(let i=0;i<model.numVertices;i++)if(model.componentId[i]>=3) {
    const k=key(cell(i,0),cell(i,1),cell(i,2));
    if(!cells.has(k))cells.set(k,[]);
    cells.get(k).push(3*i);
  }
  for(let i=0;i<model.numVertices;i++) {
    if(model.componentId[i]>=3){freedom[i]=0;continue;}
    if(model.componentId[i]!==0 || model.regionId[i]!==255)continue;
    let squared=size*size;
    const j=3*i,cx=cell(i,0),cy=cell(i,1),cz=cell(i,2);
    for(let x=cx-1;x<=cx+1;x++)for(let y=cy-1;y<=cy+1;y++)for(let z=cz-1;z<=cz+1;z++) {
      const ids=cells.get(key(x,y,z));
      if(ids)for(const k of ids)squared=Math.min(squared,(rest[j]-rest[k])**2+
        (rest[j+1]-rest[k+1])**2+(rest[j+2]-rest[k+2])**2);
    }
    if(squared<size*size){distance[i]=0;queue.push(i);}
  }
  // Spread only along connected skin. The outer lip sits close to the
  // teeth in space, but is separated from the inner lining on the mesh.
  const neighbors=Array.from({length:model.numVertices},()=>new Set());
  const triangles=model.triangles;
  for(let j=0;j<triangles.length;j+=3)for(let k=0;k<3;k++){
    const a=triangles[j+k],b=triangles[j+(k+1)%3];
    neighbors[a].add(b);neighbors[b].add(a);
  }
  for(let head=0;head<queue.length;head++) {
    const i=queue[head];
    for(const j of neighbors[i]){
      const d=distance[i]+Math.hypot(rest[i*3]-rest[j*3],rest[i*3+1]-rest[j*3+1],rest[i*3+2]-rest[j*3+2]);
      if(d+.000001<distance[j]){distance[j]=d;queue.push(j);}
    }
  }
  for(let i=0;i<distance.length;i++)if(model.componentId[i]===0){
    const t=Math.min(1,distance[i]/.012);freedom[i]=t*t*(3-2*t);
  }
  return freedom;
}

// The signed projected triangle area along p + t*d is quadratic in t.
// Limit the common edit strength before any native face loses 20% of its
// projected area, including a possible minimum inside the interval.
function safeStrength(positions,delta,triangles) {
  let strength=1;
  for(let k=0;k<triangles.length;k+=3) {
    const a=3*triangles[k],b=3*triangles[k+1],c=3*triangles[k+2];
    const ux=delta[b]-delta[a],uy=delta[b+1]-delta[a+1],uz=delta[b+2]-delta[a+2];
    const vx=delta[c]-delta[a],vy=delta[c+1]-delta[a+1],vz=delta[c+2]-delta[a+2];
    if(!(ux||uy||uz||vx||vy||vz))continue;
    const ex=positions[b]-positions[a],ey=positions[b+1]-positions[a+1],ez=positions[b+2]-positions[a+2];
    const fx=positions[c]-positions[a],fy=positions[c+1]-positions[a+1],fz=positions[c+2]-positions[a+2];
    const nx=ey*fz-ez*fy,ny=ez*fx-ex*fz,nz=ex*fy-ey*fx;
    const area=nx*nx+ny*ny+nz*nz;
    if(area<1e-22)continue;
    const linear=((uy*fz-uz*fy+ey*vz-ez*vy)*nx+
      (uz*fx-ux*fz+ez*vx-ex*vz)*ny+(ux*fy-uy*fx+ex*vy-ey*vx)*nz)/area;
    const quadratic=((uy*vz-uz*vy)*nx+(uz*vx-ux*vz)*ny+(ux*vy-uy*vx)*nz)/area;
    let end=strength;
    if(quadratic>0)end=Math.min(end,Math.max(0,-linear/(2*quadratic)));
    if(end*(linear+quadratic*end)>=-.2)continue;
    let lo=0,hi=end;
    for(let i=0;i<22;i++){
      const t=(lo+hi)/2;
      if(t*(linear+quadratic*t)<-.2)hi=t;else lo=t;
    }
    strength=lo;
  }
  return strength;
}

export class RegionalSculpt {
  constructor(model,rest,symmetry) {
    this.model=model;
    this.eyeRig=new EyeGazeRig(model,rest);

    const landmarks=new Float32Array(model.landmarkIndices.length);
    model.computeLandmarks(rest,landmarks);
    // Legacy fits without a mirror specification still open. Their nose
    // landmark locates the centre for spatial handles and optional pairs.
    this.symmetry=symmetry??{planeXMetres:landmarks[30*3],donors:[],recipients:[],centerIndices:[]};
    this.plane=this.symmetry.planeXMetres*1000;
    this.pivots=new Map();
    for(const regions of Object.values(sculptRegions)) for(const region of regions) {
      const point=region.pivot;
      const pivot=Array.isArray(point)
        ? [this.plane+point[0],point[1]+landmarks[25]*1000-196,point[2]+landmarks[26]*1000-113]
        : Array.from(landmarks.slice(3*point,3*point+3),v=>v*1000);
      if(!region.pair) pivot[0]=this.plane;
      this.pivots.set(region,pivot);
    }
    this.oralFreedom=oralFreedom(model,rest);
    for(let k=0;k<this.symmetry.donors.length;k++) {
      const i=this.symmetry.donors[k],j=this.symmetry.recipients[k];
      this.oralFreedom[i]=this.oralFreedom[j]=Math.min(this.oralFreedom[i],this.oralFreedom[j]);
    }
    this.canonical=new Float64Array(model.numVertices*3);
    this.delta=new Float32Array(model.numVertices*3);
  }

  updateCoordinates(posed) {
    const symmetry=this.symmetry;
    for(let i=0;i<this.canonical.length;i++)this.canonical[i]=posed[i]*1000;
    for(let k=0;k<symmetry.donors.length;k++) {
      const i=symmetry.donors[k]*3,j=symmetry.recipients[k]*3;
      const x=(this.canonical[i]-this.canonical[j])/2;
      this.canonical[i]=this.plane+x;this.canonical[j]=this.plane-x;
      for(const a of [1,2]) this.canonical[i+a]=this.canonical[j+a]=(this.canonical[i+a]+this.canonical[j+a])/2;
    }
    for(const i of symmetry.centerIndices) this.canonical[i*3]=this.plane;
  }

  build(values,posed) {
    this.updateCoordinates(posed);
    const {model,delta,canonical}=this;
    delta.fill(0);
    for(const [region,pivot] of this.pivots) {
      for(const side of region.pair ? ['L','R'] : ['C']) {
        const axes=region.axes.map(axis=>[axis,((values[[region.name,side,axis].join('/')]??50)-50)/50]).filter(([,v])=>v);
        if(!axes.length) continue;
        const sign=side==='L'?-1:1;
        const cx=this.plane+sign*(pivot[0]-this.plane);
        const [rx,ry,rz]=region.radii;
        const gain=1/Math.max(1,Math.hypot(...axes.map(([,v])=>v)));
        for(let i=0;i<model.numVertices;i++) {
          const j=i*3,x=sign*(canonical[j]-cx),y=canonical[j+1]-pivot[1],z=canonical[j+2]-pivot[2];
          const q=(x/rx)**2+(y/ry)**2+(z/rz)**2;
          if(q>=1) continue;
          const w=(1-q)**2*gain*.001;
          for(const [axis,value] of axes) {
            const d=displacement(axis,x,y,z,region.radii,region.pair);
            delta[j]+=w*value*sign*d[0];delta[j+1]+=w*value*d[1];delta[j+2]+=w*value*d[2];
          }
        }
      }
    }
    // Limit accumulated edits smoothly where adjacent handles overlap.
    for(let i=0;i<delta.length;i+=3) {
      const ratio=Math.hypot(delta[i],delta[i+1],delta[i+2])/.007;
      const scale=this.oralFreedom[i/3]/Math.sqrt(1+ratio*ratio);
      for(let a=0;a<3;a++) delta[i+a]*=scale;
    }
    this.constrainOrbitalField(posed);
  }

  constrainOrbitalField(posed) {
    const {model,delta}=this;
    // All native points of both layers of each globe receive one translation.
    const pivots=this.eyeRig.getPivots(posed);
    for(const eye of [1,2]) {
      const sum=[0,0,0];let count=0;
      for(let i=0;i<model.numVertices;i++) if(model.componentId[i]===eye) {
        count++;for(let a=0;a<3;a++)sum[a]+=delta[3*i+a];
      }
      const shift=sum.map(v=>v/count);
      const pivot=pivots[eye-1];
      for(let i=0;i<model.numVertices;i++) {
        const j=i*3;
        if(model.componentId[i]===eye) {
          delta.set(shift,j);
          continue;
        }
        if(model.componentId[i]!==0)continue;
        const x=posed[j]-pivot[0],y=posed[j+1]-pivot[1],z=posed[j+2]-pivot[2];
        const radius=Math.hypot(x,y,z);
        if(radius>=.022 || radius<1e-8)continue;
        // Slide the near-orbital skin tangentially on its original shell
        // around the translated globe. Fade this constraint into the socket.
        const blend=Math.max(0,Math.min(1,(.022-radius)/.008));
        const weight=blend*blend*(3-2*blend);
        const X=x+delta[j]-shift[0],Y=y+delta[j+1]-shift[1],Z=z+delta[j+2]-shift[2];
        const radial=weight*(radius/Math.max(1e-8,Math.hypot(X,Y,Z))-1);
        delta[j]+=X*radial;delta[j+1]+=Y*radial;delta[j+2]+=Z*radial;
      }
    }
  }

  preserveLipCorners(posed) {
    // Both sides of the seam and the tiny folded inner commissure travel
    // together at the corner. Outside its core retain the local sculpt field.
    const {model,delta}=this;
    for(const landmark of [48,54]){
      const center=[0,0,0],shift=[0,0,0];
      for(let k=0;k<3;k++){
        const idx=model.landmarkIndices[3*landmark+k]*3,w=model.landmarkWeights[3*landmark+k];
        for(let axis=0;axis<3;axis++){
          center[axis]+=posed[idx+axis]*w;shift[axis]+=delta[idx+axis]*w;
        }
      }
      for(let i=0;i<model.numVertices;i++)if(model.componentId[i]===0){
        const j=3*i,r=Math.hypot(posed[j]-center[0],posed[j+1]-center[1],posed[j+2]-center[2]);
        if(r>=.009)continue;
        const t=Math.max(0,Math.min(1,(.009-r)/.004)),w=t*t*(3-2*t);
        for(let a=0;a<3;a++)delta[j+a]+=w*(shift[a]-delta[j+a]);
      }
    }
  }

  apply(out,values) {
    if(!values || !Object.keys(values).length) return;
    // Evaluate on the current expression so closing lids and lips sample
    // the same continuous field wherever the original surfaces meet.
    this.build(values,out);
    this.preserveLipCorners(out);
    const strength=safeStrength(out,this.delta,this.model.triangles);
    for(let i=0;i<this.model.numRenderVertices;i++) {
      const src=this.model.uvSource?.[i]??i;
      for(let a=0;a<3;a++) out[i*3+a]+=strength*this.delta[src*3+a];
    }
  }
}
