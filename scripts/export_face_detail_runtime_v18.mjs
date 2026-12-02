/** Capture actual production lid, globe and lash geometry for a local v18 audit.
 * node scripts/export_face_detail_runtime_v18.mjs --candidate DIR --output DIR
 * The candidate can override native/bind/fit/symmetry; other inputs use dist/assets.
 * Large S2 buffers are reproducible scratch evidence, not release assets.
 */
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import zlib from 'node:zlib';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import * as THREE from '../dist/vendor/three.module.js';
import {parseContainer, GNMHeadModel} from '../dist/vendor/GNMModel.js';
import {SubdivisionSurface} from '../dist/vendor/SubdivisionSurface.js';
import {SymmetricDeformation} from '../dist/vendor/SymmetricDeformation.js';
import {EyeGazeRig, clampGaze, GAZE_LIMITS} from '../dist/vendor/EyeGaze.js';
import {EyelashGeometry, DEFAULT_EYELASH_SETTINGS} from '../dist/vendor/EyelashGeometry.js';

const root=path.resolve(import.meta.dirname,'..'),argv=process.argv.slice(2);
const option=(name,fallback)=>{const i=argv.indexOf(name);return i<0?fallback:path.resolve(argv[i+1]);};
const assets=path.join(root,'dist/assets'),candidate=option('--candidate',assets),output=option('--output',path.join(root,'.work/v18/runtime/candidate'));
fs.mkdirSync(output,{recursive:true});
const read=file=>{const b=fs.readFileSync(file);return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);};
const sha=file=>createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const resolve=name=>fs.existsSync(path.join(candidate,name))?path.join(candidate,name):path.join(assets,name);
const write=(name,array)=>fs.writeFileSync(path.join(output,name),Buffer.from(array.buffer,array.byteOffset,array.byteLength));
const fitPath=resolve('fitted.json'),fit=JSON.parse(fs.readFileSync(fitPath));
const packed=zlib.gunzipSync(fs.readFileSync(path.join(assets,'gnm_head_web.bin.gz')));
const data=parseContainer(packed.buffer.slice(packed.byteOffset,packed.byteOffset+packed.byteLength));
const model=new GNMHeadModel(data.meta,data.sections);model.attachUvs(parseContainer(read(path.join(assets,'gnm_head_uvs.bin'))).sections);
const nativePath=resolve(fit.verticesFile),bindPath=resolve(fit.displacementFile),blinkPath=resolve(fit.blinkCorrectiveFile),symmetryPath=resolve(fit.faceSymmetryFile);
const bind=new Float32Array(read(bindPath)),blinkCorrective=new Float32Array(read(blinkPath));
model.template=Float32Array.from(model.template,(v,i)=>v+bind[i]);model.setIdentityVector(fit.identity);model.setExpressionVector(fit.expression);
const restPositions=new Float32Array(model.numRenderVertices*3);model.computeVertices(restPositions);
const faceSymmetrySpec=JSON.parse(fs.readFileSync(symmetryPath)),faceSymmetry=new SymmetricDeformation(model,faceSymmetrySpec);
const expressions=JSON.parse(fs.readFileSync(path.join(assets,'expressions.json')));
function center(cid,pupil){const sum=[0,0,0];let n=0;for(let i=0;i<model.numVertices;i++)if(model.componentId[i]===cid&&(!pupil||model.materialId[i]===6)){n++;for(let k=0;k<3;k++)sum[k]+=restPositions[i*3+k];}return sum.map(v=>v/n);}
const source=fs.readFileSync(path.join(root,'dist/app.js'),'utf8');
const take=name=>{const start=source.indexOf('function '+name+'(');assert(start>=0,'Missing actual app function '+name);return source.slice(start,source.indexOf('\n}',start)+2);};
const state={shape:Object.fromEntries(['headWidth','headHeight','jawWidth','chinLength','noseProjection','eyeSize','earSize'].map(k=>[k,0])),expression:{smile:0,mouthOpen:0,blink:0}};
const context=vm.createContext({THREE,model,fit,expressions,state,restPositions,blinkCorrective,faceSymmetry,eyeCenters:[center(1,false),center(2,false)],irisCenters:[center(1,true),center(2,true)],gaussian:(v,c,s)=>Math.exp(-(((v-c)/s)**2))});
vm.runInContext(take('composeExpression')+'\n'+take('sculpt'),context);
const surface=new SubdivisionSurface(model),topology=surface.getTopology(2),gaze=new EyeGazeRig(model,restPositions),lashes=new EyelashGeometry(model,restPositions,faceSymmetrySpec);
lashes.configure(DEFAULT_EYELASH_SETTINGS);
write('head-indices.bin',topology.index);write('head-render-to-welded.bin',topology.renderToVertex);
write('head-components.bin',Uint8Array.from(topology.renderToVertex,i=>topology.componentId[i]));
write('head-uv.bin',topology.uv);
const manifest={version:18,source:'Actual production app composeExpression/sculpt, GNM model, symmetry, S2, EyeGazeRig and EyelashGeometry.',modelRevision:fit.modelRevision,level:2,
  nativeVertices:model.numVertices,renderVertices:topology.vertexCount,weldedVertices:topology.geometricVertexCount,headTriangles:topology.triangleCount,
  inputs:{native:{path:nativePath,sha256:sha(nativePath)},bind:{path:bindPath,sha256:sha(bindPath)},atlas:{path:resolve(fit.textureFile),sha256:sha(resolve(fit.textureFile))},fit:{path:fitPath,sha256:sha(fitPath)},symmetry:{path:symmetryPath,sha256:sha(symmetryPath)},blinkCorrective:{path:blinkPath,sha256:sha(blinkPath)}},
  moduleSha256:Object.fromEntries(['app.js','vendor/GNMModel.js','vendor/SubdivisionSurface.js','vendor/SymmetricDeformation.js','vendor/EyeGaze.js','vendor/EyelashGeometry.js'].map(n=>['dist/'+n,sha(path.join(root,'dist',n))])),gazeLimits:GAZE_LIMITS,states:[]};
const specs=[['neutral',0,0,0],['blinkHalf',.5,0,0],['blinkFull',1,0,0],['yawLeft',0,-28,0],['yawRight',0,28,0],['pitchUp',0,0,18],['pitchDown',0,0,-22],['upperDiagonal',0,28,18],['lowerDiagonal',0,-28,-22]];
for(const [name,blink,yaw,pitch] of specs){
  const expression={smile:0,mouthOpen:0,blink};model.setExpressionVector(context.composeExpression(expression));
  const coarse=new Float32Array(model.numRenderVertices*3);model.computeVertices(coarse);context.sculpt(coarse,expression);
  const lash= lashes.evaluate(coarse),angle=clampGaze(yaw,pitch),pose={...angle,vergence:0,eyes:[{...angle},{...angle}]};
  write(name+'-native-ungazed.bin',coarse.subarray(0,model.numVertices*3));
  write(name+'-lash-position.bin',lash.positions);write(name+'-lash-normal.bin',lash.normals);
  gaze.applyNative(coarse,pose);write(name+'-native.bin',coarse.subarray(0,model.numVertices*3));
  const positions=surface.evaluate(coarse,2),normals=surface.computeNormals(positions,2);
  assert(positions.every(Number.isFinite)&&normals.every(Number.isFinite)&&lash.positions.every(Number.isFinite));
  write(name+'-head-position.bin',positions);write(name+'-head-normal.bin',normals);
  if(name==='neutral'){
    const expected=new Float32Array(read(nativePath));let e=0;for(let i=0;i<expected.length;i++)e=Math.max(e,Math.abs(expected[i]-coarse[i]));assert(e<2e-7,'Current native/bind reconstruction mismatch: '+e);
    manifest.maximumNeutralCoordinateErrorMetres=e;write('lash-indices.bin',lash.index);
  }
  manifest.states.push({name,expression,requestedGaze:{yaw,pitch},appliedPose:pose,headVertices:positions.length/3,lashVertices:lash.positions.length/3});
}
const bindings=lashes.getRootBindings().map(r=>({...r,indices:Array.from(r.indices),weights:Array.from(r.weights)}));
fs.writeFileSync(path.join(output,'lash-root-bindings.json'),JSON.stringify(bindings));
manifest.lashes=lashes.getMetadata();manifest.files=Object.fromEntries(fs.readdirSync(output).filter(n=>n.endsWith('.bin')||n==='lash-root-bindings.json').sort().map(n=>[n,{sha256:sha(path.join(output,n)),bytes:fs.statSync(path.join(output,n)).size}]));
fs.writeFileSync(path.join(output,'manifest.json'),JSON.stringify(manifest,null,2)+'\n');
console.log(JSON.stringify({output,states:manifest.states.length,headVertices:manifest.renderVertices,lashCount:manifest.lashes.lashCount,nativeSha256:manifest.inputs.native.sha256,maximumNeutralCoordinateErrorMetres:manifest.maximumNeutralCoordinateErrorMetres}));
