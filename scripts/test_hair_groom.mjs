import assert from 'node:assert/strict';
import fs from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {parseContainer,GNMHeadModel} from '../dist/vendor/GNMModel.js';
import {HairGroom,PIN,STEPS} from '../dist/vendor/HairGroom.js';

const assets=new URL('../dist/assets/',import.meta.url);
const read=name=>fs.readFileSync(new URL(name,assets));
const buffer=bytes=>bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
const fit=JSON.parse(read('fitted.json'));
const {meta,sections}=parseContainer(buffer(gunzipSync(read('gnm_head_web.bin.gz'))));
const model=new GNMHeadModel(meta,sections);
const neutral=new Float32Array(buffer(read(fit.verticesFile))),original=neutral.slice();
const offsets=new Float32Array(buffer(read('center-part-offsets.bin')));
const {planeXMetres}=JSON.parse(read(fit.faceSymmetryFile));
const groom=new HairGroom(model,neutral,planeXMetres,offsets);
groom.fit(neutral);groom.reset();
const initial=groom.guides.map(g=>g.position.map(p=>p.clone()));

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
// Translate the scalp while also widening it. Every combed sample remains
// attached to its original native triangle under a local shape edit.
const moved=neutral.slice();
for(let i=0;i<moved.length;i+=3){moved[i]=(moved[i]-planeXMetres)*1.08+planeXMetres;moved[i+1]+=.012;}
groom.fit(moved);
for(let k=0;k<groom.guides.length;k++){
  const g=groom.guides[k];
  for(const pin of g.shellPins)assert(Math.abs(pin.weights.x+pin.weights.y+pin.weights.z-1)<1e-10);
  assert(Math.abs(g.position[0].y-initial[k][0].y-.012)<.001);
}
assert.deepEqual(neutral,original);
console.log(JSON.stringify({model:fit.modelRevision,guides:groom.guides.length,right,left,stopped},null,2));
