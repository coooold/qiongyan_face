// Bilateral brow and lid motion at the peak of the reference GIFs.
// Each handle is [GNM landmark, support radii (mm), outward/up/forward (mm)].
// The front view gives in-plane movement. Depth and falloff are modelling
// choices. Keep both lip surfaces together and the eyeballs on the gaze rig.
const handles={
  smileClosed:[],
  anger:[
    // Track the descending inner brow; the disconnected upper brow in the
    // anger peak is a rendering artifact and supplies no handle or texture.
    [23,[32,21,29],[-2.1,-6.1,1.0]],
    [22,[23,18,25],[-1.2,-2.9,1.0]],
    [44,[18,11,18],[0,-1.3,0]],
  ],
  pride:[
    [25,[31,17,25],[.3,1.5,0]],
    [46,[22,12,18],[0,2.1,.3]],
    [47,[18,11,16],[0,1.1,.2]],
  ],
};
export const referenceNames=[...Object.keys(handles),'blink'];
const browSources={angerBrow:'anger',prideBrow:'pride'};
export const referenceMorphNames=[...referenceNames,...Object.keys(browSources)];
export const referenceStrengthCaps=Object.freeze({smileClosed:.55,anger:.80});
const prideCornerLift=.32;

export function mixReferenceWeights(values,expressionPhase=1,blinkPhase=1){
  const unit=key=>Number.isFinite(values?.[key])?Math.max(0,Math.min(1,values[key])):0;
  const anger=unit('anger'),pride=unit('pride'),blink=unit('blink')*blinkPhase;
  const upperTotal=Math.max(1,anger*referenceStrengthCaps.anger+pride);
  const prideWeight=pride/upperTotal*expressionPhase;
  // Reserve the closing lids for the blink and retain pride's mouth lift
  // through the shared smile target as its eye movement fades.
  const prideInSmileUnits=prideCornerLift/referenceStrengthCaps.smileClosed;
  const mouthWeight=unit('smileClosed')*(1-prideInSmileUnits*pride/upperTotal)*expressionPhase;
  const angerWeight=anger/upperTotal*expressionPhase;
  return {
    smileClosed:mouthWeight+prideInSmileUnits*prideWeight*blink,
    anger:angerWeight*(1-blink),
    pride:prideWeight*(1-blink),
    blink,
    angerBrow:angerWeight*blink,
    prideBrow:prideWeight*blink,
  };
}

// 07_blink.gif. Closure follows the moving lash roots and exposed aperture,
// excluding the disconnected eyeliner above them. Times are frame ends in ms.
const blinkFrames=[
  [1100,0],[1130,.08],[1160,.70],[1190,.88],[1250,1],
  [1280,.96],[1320,.82],[1360,.52],[1400,.08],[1440,0],
];
export function blinkWeightAt(elapsed){
  const t=elapsed%1440;
  return blinkFrames.find(([end])=>t<end)[1];
}

// Frames 0 and 9 hold for 350 and 420 ms. Each intervening GIF frame
// lasts 80 ms. Playback samples the original rise and its mirrored return.
const rise=[0,.035,.115,.24,.40,.565,.73,.87,.965,1];
export function referenceWeightAt(elapsed){
  const t=elapsed%2050;
  if(t<350)return 0;
  if(t<990)return rise[1+Math.floor((t-350)/80)];
  if(t<1410)return 1;
  return rise[8-Math.floor((t-1410)/80)];
}

export class ReferenceExpressions {
  constructor(sculpt,rest,closedSmile,strengthCaps=referenceStrengthCaps){
    if(closedSmile.length!==3*sculpt.model.numVertices)throw new Error('微笑形态与头雕拓扑不匹配');
    this.sculpt=sculpt;
    this.rest=rest;
    this.closedSmile=closedSmile;
    this.strengthCaps=strengthCaps;
    this.landmarks=new Float32Array(sculpt.model.landmarkIndices.length);
    sculpt.model.computeLandmarks(rest,this.landmarks);
    this.fields=new Map();
  }

  build(name){
    // Eyelid contributions fade as a blink closes. Restore the complementary
    // part of the posed brow so the blink only translates its existing shape.
    if(Object.hasOwn(browSources,name)){
      const field=new Float32Array(this.rest.length);
      this.apply(field,browSources[name],1);
      for(let i=0;i<field.length/3;i++){
        const src=this.sculpt.model.uvSource?.[i]??i;
        const weight=Math.abs(this.browMask[src])/127;
        for(let axis=0;axis<3;axis++)field[i*3+axis]*=weight;
      }
      this.fields.set(name,field);
      return field;
    }
    const {model,canonical,delta,plane}=this.sculpt;
    this.sculpt.updateCoordinates(this.rest);
    delta.fill(0);
    for(const [landmark,radii,shift] of handles[name]){
      const k=3*landmark;
      const cx=Math.abs(this.landmarks[k]*1000-plane);
      const cy=this.landmarks[k+1]*1000,cz=this.landmarks[k+2]*1000;
      for(let i=0;i<model.numVertices;i++){
        if(model.componentId[i]!==0)continue;
        const j=3*i,x=canonical[j]-plane;
        const q=((Math.abs(x)-cx)/radii[0])**2+
          ((canonical[j+1]-cy)/radii[1])**2+((canonical[j+2]-cz)/radii[2])**2;
        if(q>=1)continue;
        const weight=(1-q)**2*.001;
        delta[j]+=weight*shift[0]*Math.max(-1,Math.min(1,x/8));
        delta[j+1]+=weight*shift[1];
        delta[j+2]+=weight*shift[2];
      }
    }
    this.sculpt.constrainOrbitalField(this.rest);
    // Both clips keep the lips together. Pride has about one third of
    // the corner lift measured in the closed smile.
    const smileWeight=name==='smileClosed'?1:name==='pride'?prideCornerLift:0;
    const field=new Float32Array(this.rest.length);
    for(let i=0;i<model.numRenderVertices;i++){
      const src=model.uvSource?.[i]??i;
      for(let a=0;a<3;a++)field[3*i+a]=delta[3*src+a]+smileWeight*this.closedSmile[3*src+a];
    }
    this.fields.set(name,field);
    return field;
  }

  apply(out,name,weight){
    if(!weight)return;
    const field=this.fields.get(name)??this.build(name);
    const strength=weight*(this.strengthCaps[name]??1);
    for(let j=0;j<out.length;j++)out[j]+=strength*field[j];
  }
}
