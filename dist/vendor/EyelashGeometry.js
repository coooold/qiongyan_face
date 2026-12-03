/**
 * Real tapered eyelash tubes, attached to the GNM eyelid surface.
 *
 * No Three.js dependency. A fixed configuration produces a fixed indexed mesh.
 * Every vertex is an affine function of native control positions: local frames
 * use differences of fixed surface samples with NEUTRAL normalization factors.
 * There is no animated normalization, collision projection or view-dependent
 * placement. Therefore additive expression morphs commute with this generator.
 */
import {EYELASH_BINDINGS, EYELASH_BINDING_META} from './EyelashBindings.js';

export const EYELASH_GEOMETRY_VERSION='gnm-lashes-approved-blink-fan-v14';
export const DEFAULT_EYELASH_SETTINGS=Object.freeze({enabled:true,density:1,length:1,curl:.70});
export const EYELASH_SETTING_RANGES=Object.freeze({density:[0,2],length:[.25,2],curl:[0,1]});
export const EYELASH_MATERIAL=Object.freeze({name:'Natural brown-black eyelash fibers',color:0x241916,
  roughness:.78,metalness:0,opacity:1,transparent:false,doubleSided:false});

const SIDES=5;
const RINGS=[0,.14,.30,.48,.67,.84];
const VERTICES_PER_LASH=RINGS.length*SIDES+2;
const clamp=(x,lo,hi)=>Math.min(hi,Math.max(lo,x));
const add=(a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]];
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const mul=(a,s)=>[a[0]*s,a[1]*s,a[2]*s];
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const norm=a=>Math.hypot(...a);
const unit=a=>mul(a,1/Math.max(norm(a),1e-12));
const smooth=(a,b,x)=>{const t=clamp((x-a)/(b-a),0,1);return t*t*(3-2*t);};

export function normalizeEyelashSettings(settings={}){
  const result={enabled:typeof settings.enabled==='boolean'?settings.enabled:DEFAULT_EYELASH_SETTINGS.enabled};
  for(const key of ['density','length','curl']){
    const value=typeof settings[key]==='number'&&Number.isFinite(settings[key])?settings[key]:DEFAULT_EYELASH_SETTINGS[key];
    result[key]=clamp(value,...EYELASH_SETTING_RANGES[key]);
  }
  return result;
}

function noise(seed){
  let x=(seed+0x6d2b79f5)|0;x=Math.imul(x^(x>>>15),x|1);x^=x+Math.imul(x^(x>>>7),x|61);
  return ((x^(x>>>14))>>>0)/4294967296;
}

function evaluateRow(row,positions){
  let x=0,y=0,z=0;
  for(let i=0;i<row.indices.length;i++){
    const k=row.indices[i]*3,w=row.weights[i];x+=positions[k]*w;y+=positions[k+1]*w;z+=positions[k+2]*w;
  }
  return [x,y,z];
}

function blendRows(a,b,t){
  const weights=new Map();
  for(const [row,factor] of [[a,1-t],[b,t]])for(let i=0;i<row.indices.length;i++){
    const id=row.indices[i];weights.set(id,(weights.get(id)||0)+row.weights[i]*factor);
  }
  const entries=[...weights].filter(([,w])=>Math.abs(w)>1e-13).sort((a,b)=>a[0]-b[0]);
  return {indices:Uint16Array.from(entries,entry=>entry[0]),weights:Float64Array.from(entries,entry=>entry[1])};
}

function sampleRow(arc,t,key='root'){
  const samples=arc.samples;
  const f=clamp((t-samples[0].t)/(samples.at(-1).t-samples[0].t)*(samples.length-1),0,samples.length-1);
  const i=Math.min(Math.floor(f),samples.length-2);
  return blendRows(samples[i][key],samples[i+1][key],f-i);
}

function frame(lash,positions){
  const root=evaluateRow(lash.root,positions);
  return {root,
    tangent:mul(sub(evaluateRow(lash.after,positions),evaluateRow(lash.before,positions)),lash.inverseLengths[0]),
    skinward:mul(sub(evaluateRow(lash.skinward,positions),root),lash.inverseLengths[1]),
    radial:mul(sub(root,evaluateRow(lash.center,positions)),lash.inverseLengths[2])};
}

function stableFrame(lash,positions){
  const root=evaluateRow(lash.root,positions);
  const axes=lash.eyeAxes.map(axis=>{
    const a=axis.negative*3,b=axis.positive*3,s=axis.inverseLength;
    return [(positions[b]-positions[a])*s,(positions[b+1]-positions[a+1])*s,(positions[b+2]-positions[a+2])*s];
  });
  return {root,axes,radial:mul(sub(root,evaluateRow(lash.center,positions)),lash.inverseLengths[2])};
}

function attachment(arc,t,eyeAxes,neutral){
  const lash={arc:arc.name,upper:arc.upper,t,root:sampleRow(arc,t),skinward:sampleRow(arc,t,'skinward'),
    before:sampleRow(arc,t-.018),after:sampleRow(arc,t+.018),center:arc.eyeCenter,inverseLengths:[1,1,1],eyeAxes};
  let rest=frame(lash,neutral);
  lash.inverseLengths=[1/norm(rest.tangent),1/norm(rest.skinward),1/norm(rest.radial)];
  rest=frame(lash,neutral);
  return {lash,rest};
}

function curveSpecification(arc,t,seed,settings,rest){
  const skinward=unit(sub(rest.skinward,mul(rest.tangent,dot(rest.skinward,rest.tangent))));
  const fan=arc.upper?.65*(t-.32)+.35*smooth(.55,.95,t):.30*(t-.42);
  const forward=unit(add(add([0,0,.85],mul(rest.radial,.35)),mul(rest.tangent,fan)));
  const variation=.86+.26*noise(seed+17);
  const nominal=arc.upper?.0015+.0027*Math.sqrt(t)+.0012*smooth(.62,.95,t):.00065+.00115*Math.sqrt(Math.sin(Math.PI*t));
  const length=nominal*settings.length*variation*(arc.upper?1.08:1);
  const curl=settings.curl*(arc.upper?1:.38);
  return {length,
    p1:mul(forward,length*.32),
    p2:add(mul(forward,length*.67),mul(skinward,length*.31*curl)),
    p3:add(mul(forward,length*.92),mul(skinward,length*.68*curl)),
    radius:(arc.upper?.000080:.000045)*(.88+.20*noise(seed+39)),
    rootOffset:mul(rest.radial,.000012)};
}

function outerBundles(count,seed){
  const result=new Array(count).fill(null),start=Math.floor(count*.18),remaining=count-start;
  if(remaining<6)return result;
  let threes=(4-remaining%4)%4;
  if(remaining-3*(threes+4)>=0)threes+=4;
  let fours=(remaining-3*threes)/4;
  if(fours<0)return result;
  let at=start,group=0;
  while(threes||fours){
    const size=threes&&(group%2||!fours)?3:4;
    if(size===3)threes--;else fours--;
    const center=(at+size*.5+(noise(seed+group*719)-.5)*.18)/count;
    for(let member=0;member<size;member++)result[at+member]={id:group,center,member,size};
    at+=size;group++;
  }
  return result;
}

function inverseBasis(a,b,c){
  const bxC=cross(b,c),det=dot(a,bxC);
  if(!Number.isFinite(det)||Math.abs(det)<1e-4)throw new Error('Eyelash attachment frame is degenerate.');
  return [mul(bxC,1/det),mul(cross(c,a),1/det),mul(cross(a,b),1/det)];
}

function bezier(p1,p2,p3,t){
  const s=1-t;
  return add(add(mul(p1,3*s*s*t),mul(p2,3*s*t*t)),mul(p3,t*t*t));
}

function bezierTangent(p1,p2,p3,t){
  const s=1-t;
  return add(add(mul(p1,3*s*s),mul(sub(p2,p1),6*s*t)),mul(sub(p3,p2),3*t*t));
}

function computeNormals(positions,index,normals){
  normals.fill(0);
  for(let i=0;i<index.length;i+=3){
    const a=index[i]*3,b=index[i+1]*3,c=index[i+2]*3;
    const ax=positions[b]-positions[a],ay=positions[b+1]-positions[a+1],az=positions[b+2]-positions[a+2];
    const bx=positions[c]-positions[a],by=positions[c+1]-positions[a+1],bz=positions[c+2]-positions[a+2];
    const x=ay*bz-az*by,y=az*bx-ax*bz,z=ax*by-ay*bx;
    for(const v of [a,b,c]){normals[v]+=x;normals[v+1]+=y;normals[v+2]+=z;}
  }
  for(let i=0;i<normals.length;i+=3){
    const length=Math.hypot(normals[i],normals[i+1],normals[i+2]);
    if(length>1e-20){normals[i]/=length;normals[i+1]/=length;normals[i+2]/=length;}
    else {normals[i]=0;normals[i+1]=0;normals[i+2]=1;}
  }
}

export class EyelashGeometry {
  constructor(model,neutralCoarsePositions,symmetry=null){
    if(model.numVertices!==EYELASH_BINDING_META.nativeVertices)throw new Error('Eyelash bindings require the native GNM Head 3.0 topology.');
    if(!neutralCoarsePositions||neutralCoarsePositions.length<model.numVertices*3)throw new Error('Eyelashes need neutral native control positions.');
    for(const arc of EYELASH_BINDINGS)for(const sample of arc.samples)for(const id of sample.root.indices){
      if(model.componentId[id]!==0)throw new Error('A lash root is not bound to eyelid skin.');
    }
    this.nativeVertices=model.numVertices;
    this.neutral=Float32Array.from(neutralCoarsePositions.subarray(0,model.numVertices*3));
    this.bindings=EYELASH_BINDINGS;
    this.bindingMetadata=EYELASH_BINDING_META;
    if(symmetry){
      // The mirrored eye is registered to the donor eye in v13. Its old,
      // independently fitted attachment rows cannot follow that new surface.
      // Mirror the positive eye's exact surface stencils, including the globe
      // center, so tube roots and their affine frames share one anatomy.
      const pair=new Int32Array(model.numVertices).fill(-1);
      for(let k=0;k<symmetry.recipients.length;k++)if(symmetry.weights[k]===1){
        const i=symmetry.recipients[k],j=symmetry.donors[k];pair[i]=j;pair[j]=i;
      }
      const mirrorRow=row=>{
        const indices=Array.from(row.indices,id=>pair[id]);
        if(indices.some(id=>id<0))throw new Error('A mirrored eyelash attachment leaves the symmetric face core.');
        return {indices,weights:Array.from(row.weights)};
      };
      this.bindings=EYELASH_BINDINGS.map(arc=>{
        if(arc.eyeComponent!==2)return arc;
        const donor=EYELASH_BINDINGS.find(a=>a.eyeComponent===1&&a.upper===arc.upper);
        if(!donor)throw new Error('Missing donor eyelash arc.');
        return {...donor,name:arc.name,eyeComponent:2,eyeCenter:mirrorRow(donor.eyeCenter),
          samples:donor.samples.map(sample=>({...sample,root:mirrorRow(sample.root),skinward:mirrorRow(sample.skinward)}))};
      });
      this.bindingMetadata={version:'gnm3-mirrored-lid-surface-v13',nativeVertices:model.numVertices,
        sourceFitRevision:symmetry.modelRevision,sourceVerticesSha256:symmetry.restGeometrySha256,
        source:'Positive-X eyelid L2 attachment stencils transferred through verified native skin and oriented-quad eye mirror correspondence. Both eyes retain the same deterministic fan styling.',
        historicalDonorBinding:EYELASH_BINDING_META};
    }
    this.eyeAxes=new Map();
    for(const component of [1,2]){
      const axes=[];
      for(let coordinate=0;coordinate<3;coordinate++){
        let negative=-1,positive=-1;
        for(let i=0;i<model.numVertices;i++)if(model.componentId[i]===component){
          if(negative<0||this.neutral[i*3+coordinate]<this.neutral[negative*3+coordinate])negative=i;
          if(positive<0||this.neutral[i*3+coordinate]>this.neutral[positive*3+coordinate])positive=i;
        }
        if(negative<0||positive<0)throw new Error('Missing GNM eye component for eyelash frame.');
        const difference=[0,1,2].map(c=>this.neutral[positive*3+c]-this.neutral[negative*3+c]);
        axes.push({negative,positive,inverseLength:1/norm(difference)});
      }
      this.eyeAxes.set(component,axes);
    }
    this.settings=null;this.lashes=[];this.coefficients=new Float32Array();this.index=new Uint32Array();
    this.configure(DEFAULT_EYELASH_SETTINGS);
  }

  configure(settings={}){
    const normalized=normalizeEyelashSettings(settings);
    if(this.settings&&Object.keys(normalized).every(key=>normalized[key]===this.settings[key]))return this.getTopology();
    this.settings=normalized;this.lashes=[];
    const coefficients=[],index=[];
    if(normalized.enabled&&normalized.density>0)for(let arcIndex=0;arcIndex<this.bindings.length;arcIndex++){
      const arc=this.bindings[arcIndex];
      const count=Math.round((arc.upper?64:20)*normalized.density);
      // Paired eyes use the same layout/variation in their local eyelid frame.
      // This preserves bilateral styling without moving the fitted eyelids.
      const pairedSeed=arc.upper?1:2;
      const bundles=arc.upper?outerBundles(count,pairedSeed*1777):new Array(count).fill(null);
      const bundleShapes=new Map();
      for(let i=0;i<count;i++){
        const seed=pairedSeed*10007+i*101;
        const start=arc.upper?.125:.19,end=arc.upper?.975:.945;
        const originalT=start+(end-start)*(i+.5+(noise(seed)-.5)*.52)/count;
        const bundle=bundles[i],strength=bundle?smooth(.22,.45,originalT):0;
        const groupT=bundle?start+(end-start)*bundle.center:originalT;
        const t=originalT+(groupT-originalT)*.30*strength;
        const {lash,rest}=attachment(arc,t,this.eyeAxes.get(arc.eyeComponent),this.neutral);
        lash.bundle=bundle?`${arcIndex}:${bundle.id}`:null;
        const stable=stableFrame(lash,this.neutral);
        const inverse=inverseBasis(...stable.axes);
        const shape=curveSpecification(arc,t,seed,normalized,rest);
        const {length,p1,radius,rootOffset}=shape;
        let {p2,p3}=shape;
        if(bundle&&strength>0){
          if(!bundleShapes.has(bundle.id)){
            const group=attachment(arc,groupT,this.eyeAxes.get(arc.eyeComponent),this.neutral);
            const shape=curveSpecification(arc,groupT,pairedSeed*29009+bundle.id*389,normalized,group.rest);
            bundleShapes.set(bundle.id,{rest:group.rest,shape});
          }
          const group=bundleShapes.get(bundle.id);
          const stagger=bundle.member===bundle.size-1?.07:(noise(seed+71)-.5)*.06;
          const spread=(bundle.member-(bundle.size-1)/2)*.000045;
          const commonTip=add(add(group.rest.root,group.shape.rootOffset),
            add(mul(group.shape.p3,1+stagger),mul(group.rest.tangent,spread)));
          const target=sub(sub(commonTip,rest.root),rootOffset);
          const adjustment=mul(sub(target,p3),.88*strength);
          p2=add(p2,mul(adjustment,.66));p3=add(p3,adjustment);
        }
        // Half-embed each closed base ring in its actual skin triangle.
        // The upper fan follows the descending lid. Subtract the same radial
        // term at rest below, so the neutral curl and every root ring stay fixed.
        const followLength=length*(arc.upper?1.10:.65);
        lash.restRadialY=stable.radial[1];
        lash.outerSweep=arc.upper?(arc.eyeComponent===1?1:-1)*1.9*smooth(.45,.95,t):0;
        const offsets=[],radialFollow=[];
        for(const along of RINGS){
          const center=add(rootOffset,bezier(p1,p2,p3,along));
          const tangent=unit(bezierTangent(p1,p2,p3,along));
          const lateral=unit(sub(rest.tangent,mul(tangent,dot(rest.tangent,tangent))));
          const normal=unit(cross(tangent,lateral));
          const r=radius*Math.pow(1-along,1.10);
          for(let side=0;side<SIDES;side++){
            const angle=side/SIDES*Math.PI*2;
            offsets.push(add(center,add(mul(lateral,r*Math.cos(angle)),mul(normal,r*Math.sin(angle)))));
            radialFollow.push(followLength*along);
          }
        }
        offsets.push(rootOffset,add(rootOffset,p3));
        radialFollow.push(0,followLength);
        // Near a canthus the skin tangent and radial directions can be almost
        // parallel. Stable globe diameter axes carry tube thickness; a bounded
        // linear radial term lets its length/curl follow lid motion naturally.
        for(let j=0;j<offsets.length;j++){
          const offset=sub(offsets[j],mul(rest.radial,radialFollow[j]));
          coefficients.push(dot(inverse[0],offset),dot(inverse[1],offset),dot(inverse[2],offset),radialFollow[j]);
        }
        const base=this.lashes.length*VERTICES_PER_LASH;
        for(let ring=0;ring<RINGS.length-1;ring++)for(let side=0;side<SIDES;side++){
          const a=base+ring*SIDES+side,b=base+ring*SIDES+(side+1)%SIDES,c=a+SIDES,d=b+SIDES;
          index.push(a,b,c,b,d,c);
        }
        for(let side=0;side<SIDES;side++){
          index.push(base+RINGS.length*SIDES,base+(side+1)%SIDES,base+side);
          const a=base+(RINGS.length-1)*SIDES+side,b=base+(RINGS.length-1)*SIDES+(side+1)%SIDES;
          index.push(a,b,base+RINGS.length*SIDES+1);
        }
        lash.nominalLength=length;lash.baseRadius=radius;this.lashes.push(lash);
      }
    }
    this.coefficients=Float32Array.from(coefficients);this.index=Uint32Array.from(index);
    return this.getTopology();
  }

  getTopology(){
    return {index:this.index,vertexCount:this.coefficients.length/4,triangleCount:this.index.length/3,
      lashCount:this.lashes.length,materialInfo:EYELASH_MATERIAL};
  }

  getMetadata(){
    return {generator:'GNM surface-bound affine eyelash tubes',geometryVersion:EYELASH_GEOMETRY_VERSION,settings:{...this.settings},defaults:{...DEFAULT_EYELASH_SETTINGS},
      allowedRanges:EYELASH_SETTING_RANGES,binding:this.bindingMetadata,
      vertexCount:this.coefficients.length/4,triangleCount:this.index.length/3,lashCount:this.lashes.length,
      upperLashes:this.lashes.filter(lash=>lash.upper).length,lowerLashes:this.lashes.filter(lash=>!lash.upper).length,
      outerBundles:new Set(this.lashes.map(lash=>lash.bundle).filter(Boolean)).size,
      layout:'Paired deterministic fans: shorter fine inner lashes, swept outer groups of three or four with staggered tapered tips, and fine sparse lower lashes. Both eyes share the same local styling.',
      sides:SIDES,curveSegments:RINGS.length,
      expressionMapping:'Fixed affine native-control weights. Use identical settings and neutral constructor state for every GLB morph endpoint.',
      offsetFrame:'Stable native globe diameter axes plus bounded linear root-to-globe radial follow; no animated frame normalization.',
      materialInfo:EYELASH_MATERIAL};
  }

  evaluate(coarsePositions,output={}){
    if(coarsePositions.length<this.nativeVertices*3)throw new Error('Incomplete native control positions for eyelash evaluation.');
    const length=this.coefficients.length/4*3;
    if(!(output.positions instanceof Float32Array)||output.positions.length!==length)output.positions=new Float32Array(length);
    if(!(output.normals instanceof Float32Array)||output.normals.length!==length)output.normals=new Float32Array(length);
    for(let i=0;i<this.lashes.length;i++){
      const lash=this.lashes[i],f=stableFrame(lash,coarsePositions);
      // Bring the outer fan toward the rim as the root descends. This is
      // linear in native controls and zero at the neutral constructor pose.
      const sweep=lash.outerSweep*(f.radial[1]-lash.restRadialY);
      for(let vertex=i*VERTICES_PER_LASH;vertex<(i+1)*VERTICES_PER_LASH;vertex++){
        const j=vertex*3,c=vertex*4;
        const x=this.coefficients[c],y=this.coefficients[c+1],z=this.coefficients[c+2],radial=this.coefficients[c+3];
        for(let axis=0;axis<3;axis++)output.positions[j+axis]=f.root[axis]+x*f.axes[0][axis]+y*f.axes[1][axis]+z*f.axes[2][axis]+radial*f.radial[axis];
        output.positions[j]+=radial*sweep;
      }
    }
    computeNormals(output.positions,this.index,output.normals);
    output.index=this.index;output.lashCount=this.lashes.length;output.materialInfo=EYELASH_MATERIAL;
    return output;
  }

  /** Exact sparse root attachments, useful for provenance and focused QA. */
  getRootBindings(){
    return this.lashes.map(lash=>({arc:lash.arc,upper:lash.upper,t:lash.t,indices:lash.root.indices,weights:lash.root.weights}));
  }
}
