import assert from 'node:assert/strict';
import fs from 'node:fs';
import zlib from 'node:zlib';
import {parseContainer,GNMHeadModel} from '../dist/vendor/GNMModel.js';
import {RegionalSculpt,sculptRegions,readSculptValues} from '../dist/vendor/RegionalSculpt.js';

const assets=new URL('../dist/assets/',import.meta.url);
function read(name){return fs.readFileSync(new URL(name,assets));}
function buffer(bytes){return bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);}
const data=parseContainer(buffer(zlib.gunzipSync(read('gnm_head_web.bin.gz'))));
const model=new GNMHeadModel(data.meta,data.sections);
model.attachUvs(parseContainer(buffer(read('gnm_head_uvs.bin'))).sections);
const fit=JSON.parse(read('fitted.json'));
const symmetry=JSON.parse(read(fit.faceSymmetryFile));
const native=new Float32Array(buffer(read(fit.verticesFile)));
const base=new Float32Array(3*model.numRenderVertices);
for(let i=0;i<model.numRenderVertices;i++){
  const source=i<model.numVertices?i:model.uvSource[i];
  base.set(native.subarray(3*source,3*source+3),3*i);
}
const rig=new RegionalSculpt(model,base,symmetry),out=base.slice();
rig.apply(out,{});assert.deepEqual(out,base);
assert.deepEqual(readSculptValues({'颧骨/L/高度':50,bogus:99}),{});
const eyeIndices=[1,2].map(eye=>Array.from({length:model.numVertices},(_,i)=>i).filter(i=>model.componentId[i]===eye));
let controls=0,samples=0,minAreaRatio=1,maxShift=0,minEffect=Infinity,worst='';
const combinations=[{},{},{}];
function measure(values,label) {
  samples++;out.set(base);rig.apply(out,values);
  let effect=0;
  for(let i=0;i<native.length;i+=3){
    const d=Math.hypot(out[i]-base[i],out[i+1]-base[i+1],out[i+2]-base[i+2]);
    effect=Math.max(effect,d);
  }
  assert(effect>1e-6 && effect<.0071,label+' displacement '+effect);
  for(const ids of eyeIndices)for(const i of ids)for(let a=0;a<3;a++){
    const delta=out[3*i+a]-base[3*i+a],anchor=3*ids[0]+a;
    assert(Math.abs(delta-(out[anchor]-base[anchor]))<4e-8,label+' rigid eye');
  }
  minEffect=Math.min(minEffect,effect);maxShift=Math.max(maxShift,effect);
  const t=model.triangles;
  for(let j=0;j<t.length;j+=3){
    const a=t[j]*3,b=t[j+1]*3,c=t[j+2]*3;
    const norm=(v)=>{
      const x=v[b]-v[a],y=v[b+1]-v[a+1],z=v[b+2]-v[a+2];
      const X=v[c]-v[a],Y=v[c+1]-v[a+1],Z=v[c+2]-v[a+2];
      return [y*Z-z*Y,z*X-x*Z,x*Y-y*X];
    };
    const n=norm(base),m=norm(out),area=n[0]**2+n[1]**2+n[2]**2;
    if(area<1e-22)continue;
    const ratio=(n[0]*m[0]+n[1]*m[1]+n[2]*m[2])/area;
    if(ratio<minAreaRatio){minAreaRatio=ratio;worst=label;}
    assert(Number.isFinite(ratio)&&ratio>.795,label+' projected area '+ratio+' triangle '+j/3);
  }
  for(let i=model.numVertices;i<model.numRenderVertices;i++)for(let a=0;a<3;a++)
    assert.equal(out[3*i+a],out[3*model.uvSource[i]+a]);
}
for(const regions of Object.values(sculptRegions))for(const r of regions)for(const axis of r.axes){
  controls++;
  for(const value of [0,100]){
    const values={};
    for(const side of r.pair?['L','R']:['C']){
      const key=[r.name,side,axis].join('/');values[key]=value;
      combinations[0][key]=0;combinations[1][key]=100;
      combinations[2][key]=(controls%2===0)===(side==='L')?100:0;
    }
    measure(values,r.name+'/'+axis+'/'+value);
  }
}
for(const [i,values] of combinations.entries())measure(values,'组合'+i);
console.log(JSON.stringify({controls,samples,minAreaRatio,worst,minEffectMM:minEffect*1000,maxShiftMM:maxShift*1000}));

