import assert from 'node:assert/strict';
import fs from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {parseContainer,GNMHeadModel} from '../dist/vendor/GNMModel.js';
import {PIN,STEPS} from '../dist/vendor/HairGroom.js';
import {HairSystem} from '../dist/vendor/HairSystem.js';
import {HeadPoseRig,normalizeHeadPose} from '../dist/vendor/HeadPose.js';

const assets=new URL('../dist/assets/',import.meta.url);
const read=name=>fs.readFileSync(new URL(name,assets));
const buffer=bytes=>bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
const fit=JSON.parse(read('fitted.json'));
const {meta,sections}=parseContainer(buffer(gunzipSync(read('gnm_head_web.bin.gz'))));
const model=new GNMHeadModel(meta,sections);
const neutral=new Float32Array(buffer(read(fit.verticesFile))),original=neutral.slice();
const offsets=new Float32Array(buffer(read('center-part-offsets.bin')));
const symmetry=JSON.parse(read(fit.faceSymmetryFile));
const {planeXMetres}=symmetry;
model.setIdentityVector(fit.identity);
const rig=new HeadPoseRig(model,neutral,symmetry),posed=neutral.slice();
const comb=new Int16Array(buffer(read('center-part-comb.bin')));
const hair=new HairSystem(model,neutral,planeXMetres,offsets,comb),groom=hair.groom;
hair.fit(neutral,1);hair.reset();
const initial=groom.guides.map(g=>g.position.map(p=>p.clone()));
const mean=values=>values.reduce((sum,value)=>sum+value,0)/values.length;
const tipY=curves=>mean(curves.map(g=>g.rest[STEPS].y));
const hemDropMm=1000*(tipY(groom.guides.filter(g=>g.u<.1))-tipY(groom.guides.filter(g=>g.u>.9)));
const tipAngleDegrees=mean(groom.guides.map(g=>{
  const d=g.rest[STEPS].clone().sub(g.rest[STEPS-2]);
  return Math.atan2(Math.hypot(d.x,d.z),-d.y)*180/Math.PI;
}));
assert(hemDropMm>50&&tipAngleDegrees<12);
const opacity=hair.mesh.geometry.attributes.rootCoverage.array;
for(const i of hair.filamentPairs)assert.equal(opacity[i],opacity[i+1]);
assert(mean(hair.follicles.map(i=>opacity[i]))<.40);

function simulate(wind,frames,dt){
  for(let i=0;i<frames;i++)groom.update(dt,wind);
  let tip=0,loose=0,maxStretch=0;
  for(const g of groom.guides){
    for(let j=0;j<=STEPS;j++){
      assert(g.position[j].toArray().every(Number.isFinite));
      if(j<=PIN)assert(g.position[j].distanceTo(g.rest[j])<1e-12);
      else{
        maxStretch=Math.max(maxStretch,g.position[j].distanceTo(g.position[j-1])/g.lengths[j]-1);
        const probe=g.position[j].clone();groom.collider.limit(probe);
        assert(probe.distanceTo(g.position[j])<1e-7);
      }
    }
    tip+=g.position[STEPS].x-g.rest[STEPS].x;loose+=g.wisp.x;
  }
  return {meanTipMm:tip*1000/groom.guides.length,meanWispMm:loose*1000/groom.guides.length,maxStretch};
}
const right=simulate(1.8,180,1/60);
assert(right.meanTipMm>10&&right.meanWispMm>1);
assert(right.maxStretch<.015);
const left=simulate(-1.8,90,1/30);
assert(left.meanTipMm<-10&&left.meanWispMm<-1);
assert(left.maxStretch<.015);
const stopped=simulate(0,240,1/60);
assert(Math.abs(stopped.meanTipMm)<.01&&Math.abs(stopped.meanWispMm)<.01);
// Exercise the controls through the same update method used by the viewer.
function transient(action,frames){
  hair.reset();hair[action]();
  let peakYaw=0,peakTipMetres=0;
  for(let i=0;i<frames;i++){
    const yaw=normalizeHeadPose({yaw:hair.advanceTurn(1/60)*180/Math.PI}).yaw;
    rig.setPose({yaw,pitch:0});
    hair.update(1/60,0,rig.frame,rig.inHeadFrame(neutral,posed));
    peakYaw=Math.max(peakYaw,Math.abs(yaw));
    for(const g of groom.guides){
      peakTipMetres=Math.max(peakTipMetres,g.position[STEPS].distanceTo(g.rest[STEPS]));
      assert.equal(g.position[PIN].distanceToSquared(g.rest[PIN]),0);
    }
  }
  const geometry=hair.mesh.geometry;
  for(const name of ['position','fiberTangent','normal'])assert(geometry.attributes[name].array.every(Number.isFinite));
  // Updating only moving strands must also preserve the normals on their
  // boundary with the pinned rows. Compare against a full surface update.
  const tangents=geometry.attributes.fiberTangent.array.slice(), normals=geometry.attributes.normal.array.slice();
  hair.writeSurface(true);
  assert.deepEqual(geometry.attributes.fiberTangent.array,tangents);
  assert.deepEqual(geometry.attributes.normal.array,normals);
  const xyz=geometry.attributes.position.array;
  for(const i of hair.filamentPairs)for(let axis=0;axis<3;axis++)assert.equal(xyz[i*3+axis],xyz[i*3+axis+3]);
  assert(peakTipMetres>.005);
  assert.equal(hair.yaw,0);
  return {peakYawDegrees:peakYaw,peakTipMm:peakTipMetres*1000};
}
const turn=transient('turn',88),gust=transient('gust',100);
assert(turn.peakYawDegrees===50&&gust.peakYawDegrees===0);
// At a sustained pitch the terminal span settles closer to world vertical
// than it would if the entire haircut simply rotated with the skull.
hair.reset();
rig.setPose({yaw:0,pitch:22});
hair.followHead(rig.frame,rig.inHeadFrame(neutral,posed));
simulate(0,240,1/60);
const plumbAngle=field=>mean(groom.guides.filter(g=>g.u>.65).map(g=>{
  const span=g[field][STEPS].clone().sub(g[field][PIN]).applyQuaternion(rig.rotation);
  return Math.atan2(Math.hypot(span.x,span.z),-span.y)*180/Math.PI;
}));
const pitchedDegrees={rigid:plumbAngle('rest'),simulated:plumbAngle('position')};
assert(pitchedDegrees.simulated<pitchedDegrees.rigid-2,JSON.stringify(pitchedDegrees));
hair.reset();
const individualFibers=hair.centers.filter(i=>!hair.vertices[i].isLock&&hair.vertices[i].before===i).length;
function rootGapMm(vertices){
  let maxGap=0;
  for(let k=0;k<hair.follicles.length;k++){
    const pin=hair.folliclePins[k];
    assert(pin,'Visible root must bind to a native skin triangle');
    const [a,b,c]=pin.ids,w=pin.weights,j=hair.follicles[k]*3;
    let squared=0;
    for(let axis=0;axis<3;axis++){
      const skin=w.x*vertices[3*a+axis]+w.y*vertices[3*b+axis]+w.z*vertices[3*c+axis];
      squared+=(hair.mesh.geometry.attributes.position.array[j+axis]-skin)**2;
    }
    maxGap=Math.max(maxGap,Math.sqrt(squared));
  }
  assert(maxGap<1e-6);
  return maxGap*1000;
}
const neutralRootGapMm=rootGapMm(neutral);
assert(hair.rootDensity.bytes.some(value=>value>0));
assert(hair.mesh.geometry.attributes.rootCoverage.array.some(value=>value>0&&value<1));
// Translate the scalp while also widening it. Every combed sample remains
// attached to its original native triangle under a local shape edit.
const moved=neutral.slice();
for(let i=0;i<moved.length;i+=3){moved[i]=(moved[i]-planeXMetres)*1.08+planeXMetres;moved[i+1]+=.012;}
hair.fit(moved,1);
const editedRootGapMm=rootGapMm(moved);
for(let k=0;k<groom.guides.length;k++){
  const g=groom.guides[k];
  for(const pin of g.shellPins)assert(Math.abs(pin.weights.x+pin.weights.y+pin.weights.z-1)<1e-10);
  assert(Math.abs(g.position[0].y-initial[k][0].y-.012)<.001);
}
assert.deepEqual(neutral,original);
console.log(JSON.stringify({model:fit.modelRevision,guides:groom.guides.length,individualFibers,
  follicleCount:hair.follicles.length,neutralRootGapMm,editedRootGapMm,
  renderVertices:hair.mesh.geometry.attributes.position.count,hemDropMm,tipAngleDegrees,pitchedDegrees,
  right,left,stopped,turn,gust},null,2));
