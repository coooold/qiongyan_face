/** Verify bind-space corrections through the shipped official GNM JS forward pass. */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import {parseContainer, GNMHeadModel} from '../dist/vendor/GNMModel.js';
const args={};
for(let i=2;i<process.argv.length;i+=2) args[process.argv[i].replace(/^--/,'')]=process.argv[i+1];
if(!args.fit||!args.model) throw new Error('Usage: --fit DIR --model GNMW[.gz] [--pre-clearance DIR]');
const directory=path.resolve(args.fit);
const fit=JSON.parse(fs.readFileSync(path.join(directory,'fitted.json'),'utf8'));
const bytes=fs.readFileSync(args.model);
const raw=bytes[0]===0x1f&&bytes[1]===0x8b?zlib.gunzipSync(bytes):bytes;
const buffer=raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength);
function floats(file){const b=fs.readFileSync(file);return new Float32Array(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));}
function modelFor(directory){
  const {meta,sections}=parseContainer(buffer.slice(0));
  const model=new GNMHeadModel(meta,sections);
  const displacement=floats(path.join(directory,'fitted-displacement.bin'));
  for(let i=0;i<displacement.length;i++) model.template[i]+=displacement[i];
  model.setIdentityVector(fit.identity);model.setExpressionVector(fit.expression);
  return model;
}
const model=modelFor(directory);
const expected=floats(path.join(directory,'fitted-vertices.bin'));
const actual=new Float32Array(expected.length);model.computeVertices(actual);
let maxError=0,sumSquares=0,nonFinite=0;
for(let i=0;i<actual.length;i++){const e=actual[i]-expected[i];maxError=Math.max(maxError,Math.abs(e));sumSquares+=e*e;if(!Number.isFinite(actual[i]))nonFinite++;}
if(nonFinite||maxError>1e-6) throw new Error(`Forward mismatch ${maxError} m; nonfinite=${nonFinite}`);
const audit=path.join(directory,'audit');fs.mkdirSync(audit,{recursive:true});
const result={source:'Shipped official GNMModel.js; displacement added to template before identity/expression/bone evaluation.',native_vertices:model.numVertices,neutral:{max_abs_coordinate_error_m:maxError,rms_coordinate_error_m:Math.sqrt(sumSquares/actual.length),nonfinite:nonFinite}};
const presets=JSON.parse(fs.readFileSync(new URL('../dist/assets/expressions.json',import.meta.url),'utf8'));
for(const amount of [.5,1]){
  const expression=Float32Array.from(fit.expression);
  for(let k=200;k<350;k++)expression[k]+=amount*.75*(presets.mouthOpen[k]-fit.expression[k]);
  model.setExpressionVector(expression);model.computeVertices(actual);
  const key=`mouthOpen_${Math.round(amount*100)}`;
  fs.writeFileSync(path.join(audit,`${key}-vertices.bin`),Buffer.from(actual.buffer));
  result[key]={browser_slider:amount,nonfinite:[...actual].filter(x=>!Number.isFinite(x)).length};
  if(args['pre-clearance']){
    const previous=modelFor(path.resolve(args['pre-clearance']));previous.setExpressionVector(expression);const before=new Float32Array(actual.length);previous.computeVertices(before);
    let upperMin=Infinity,upperMax=0,lowerMax=0;
    for(let i=0;i<model.numVertices;i++){
      const distance=Math.hypot(actual[i*3]-before[i*3],actual[i*3+1]-before[i*3+1],actual[i*3+2]-before[i*3+2])*1000;
      if(model.componentId[i]===3){upperMin=Math.min(upperMin,distance);upperMax=Math.max(upperMax,distance);}
      if(model.componentId[i]===4)lowerMax=Math.max(lowerMax,distance);
    }
    result[key].upper_dental_rigid_offset_mm={min:upperMin,max:upperMax};result[key].lower_dental_max_change_mm=lowerMax;
  }
}
fs.writeFileSync(path.join(audit,'js-forward-parity.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));
