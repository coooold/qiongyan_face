import assert from 'node:assert/strict';
import fs from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {Vector3} from '../dist/vendor/three.module.js';
import {GNMHeadModel,parseContainer} from '../dist/vendor/GNMModel.js';
import {HeadPoseRig,HeadFollowMotion,cameraHeadTarget,normalizeHeadPose,pitchLimits} from '../dist/vendor/HeadPose.js';
import {GazeMotion,clampGaze,coordinatedGaze} from '../dist/vendor/EyeGaze.js';

const asset=name=>fs.readFileSync(new URL('../dist/assets/'+name,import.meta.url));
const arrayBuffer=data=>data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength);
const fit=JSON.parse(asset('fitted.json'));
const {meta,sections}=parseContainer(arrayBuffer(gunzipSync(asset('gnm_head_web.bin.gz'))));
const model=new GNMHeadModel(meta,sections);
model.attachUvs(parseContainer(arrayBuffer(asset('gnm_head_uvs.bin'))).sections);
model.setIdentityVector(fit.identity);
const rest=new Float32Array(model.numRenderVertices*3);
model.computeVertices(rest);
const fitted=new Float32Array(arrayBuffer(asset(fit.verticesFile)));
for(let i=0;i<model.numRenderVertices;i++) {
  const j=3*model.uvSource[i];
  rest.set(fitted.subarray(j,j+3),3*i);
}
const symmetry=JSON.parse(asset(fit.faceSymmetryFile));
const rig=new HeadPoseRig(model,rest,symmetry);
const local=new Float32Array(rest.length),world=new Vector3(),original=new Vector3();
assert.equal(rig.inHeadFrame(rest,local),rest);
assert.deepEqual(normalizeHeadPose({yaw:100,pitch:99}),{yaw:50,pitch:19});
assert.deepEqual(normalizeHeadPose({pitch:NaN}),{yaw:0,pitch:0});

// Compare the muscle belly against joint-only skinning at the same pose.
// Check direction in the posed frame using an outward offset as a probe.
const jointOnly=new HeadPoseRig(model,rest,{...symmetry,sternocleidomastoidPairs:[]});
const pairs=symmetry.sternocleidomastoidPairs;
assert.ok(pairs.length>0);
const [positive,negative,dx,dz]=pairs.reduce((a,b)=>Math.hypot(a[2],a[3])>Math.hypot(b[2],b[3])?a:b);
const outward=rest.slice();
for(const [id,side] of [[positive,1],[negative,-1]]){
  outward[3*id]+=side*dx*1e-6;
  outward[3*id+2]+=dz*1e-6;
}
for(const yaw of [-50,-25,-5,0,5,25,50]){
  const pose={yaw,pitch:9};
  rig.setPose(pose);
  jointOnly.setPose(pose);
  const base=jointOnly.inHeadFrame(rest,rest.slice());
  const probe=jointOnly.inHeadFrame(outward,outward.slice());
  const result=rig.inHeadFrame(rest,local);
  const inPlace=rest.slice();
  assert.deepEqual(rig.inHeadFrame(inPlace,inPlace),result);
  for(const [id,side] of [[positive,1],[negative,-1]]){
    const origin=new Vector3().fromArray(base,3*id);
    const axis=new Vector3().fromArray(probe,3*id).sub(origin);
    const delta=new Vector3().fromArray(result,3*id).sub(origin);
    const t=Math.abs(yaw)/50;
    const expected=(side*yaw<0?1:-.18)*t*t*(3-2*t);
    assert.ok(Math.abs(delta.dot(axis)/axis.lengthSq()-expected)<1e-4,
      'Opposite belly recruits and the lengthened side relaxes');
  }
}

for(const yaw of [-50,-25,0,25,50]){
  const {min,max}=pitchLimits(yaw);
  for(const pitch of [min,0,max]){
    rig.setPose({yaw,pitch});
    const displayed=rig.inHeadFrame(rest,local);
    assert.ok(displayed.every(Number.isFinite));
    for(let i=0;i<model.numRenderVertices;i++){
      const src=model.uvSource[i];
      original.fromArray(rest,3*src);
      world.fromArray(displayed,3*i);
      if(i>=model.numVertices)assert.ok(world.equals(new Vector3().fromArray(displayed,3*src)));
      if(model.componentId[src]!==0 || original.y>.265)
        assert.ok(world.equals(original),'Skull, globes and mouth share the rigid head frame');
      if(original.y<.12 || (Math.abs(original.x)>.08 && original.y<.15))
        assert.ok(world.applyMatrix4(rig.frame).distanceTo(original)<5e-8,'Shoulder anchor moved');
    }
  }
}

const rad=Math.PI/180;
function ray(yaw,pitch) {
  return new Vector3(Math.sin(yaw*rad)*Math.cos(pitch*rad), Math.sin(pitch*rad),
    Math.cos(yaw*rad)*Math.cos(pitch*rad));
}
for(const [yaw,pitch] of [[-84,0],[84,0],[0,54],[0,-46],[60,22],[-60,-25]]){
  const target=cameraHeadTarget(ray(yaw,pitch));
  assert.ok(target.inRange);
  for(const rate of [5,30,120]){
    const head=new HeadFollowMotion();
    for(let t=0;t<4;t+=1/rate){
      head.update(t,target);
      const {min,max}=pitchLimits(head.pose.yaw);
      assert.ok(Math.abs(head.pose.yaw)<=50 && head.pose.pitch>=min && head.pose.pitch<=max);
      if(t<=.26)assert.deepEqual(head.pose,{yaw:0,pitch:0});
      rig.setPose(head.pose);
      const eye=coordinatedGaze(ray(yaw,pitch).applyQuaternion(rig.rotation.clone().invert()));
      assert.ok(eye.inRange);
      assert.deepEqual(clampGaze(eye.yaw,eye.pitch),{yaw:eye.yaw,pitch:eye.pitch});
    }
    assert.ok(Math.hypot(head.pose.yaw-target.yaw,head.pose.pitch-target.pitch)<.04);
  }
}
for(const [yaw,pitch] of [[85,0],[0,55],[0,-47],[70,40],[180,0]])
  assert.deepEqual(cameraHeadTarget(ray(yaw,pitch)),{yaw:0,pitch:0,inRange:false});

// The camera is stationary in bust space. After acquisition, neck motion
// should transfer yaw out of the eyes without waiting for another saccade.
const eye=new GazeMotion(),head=new HeadFollowMotion(),direction=ray(80,0);
const target=cameraHeadTarget(direction);
let prior=coordinatedGaze(direction),firstEye,firstHead;
for(let frame=0;frame<=240;frame++){
  const time=frame/60;
  head.update(time,target);rig.setPose(head.pose);
  const next=coordinatedGaze(direction.clone().applyQuaternion(rig.rotation.clone().invert()));
  eye.compensateHeadTurn(next.yaw-prior.yaw,next.pitch-prior.pitch);
  eye.update(time,next);
  const pose=eye.snapshot();
  if(pose.yaw>.1)firstEye??=time;
  if(head.pose.yaw>.1)firstHead??=time;
  if(time>1)assert.ok(Math.abs(head.pose.yaw+pose.yaw-80)<.1);
  prior=next;
}
assert.ok(firstEye<firstHead);
console.log('Head pose, UV seams, shoulder anchors, coordinated acquisition and eye compensation passed.');
