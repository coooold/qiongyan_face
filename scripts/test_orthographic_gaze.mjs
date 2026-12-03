import assert from 'node:assert/strict';
import fs from 'node:fs';
import {CAMERA_GAZE_LIMITS, GAZE_LIMITS, GazeMotion, clampGaze, orthographicGaze} from '../dist/vendor/EyeGaze.js';

const radians=Math.PI/180;
function fromView(yaw,pitch){
  const horizontal=Math.cos(pitch*radians);
  return orthographicGaze({
    x:horizontal*Math.sin(yaw*radians),
    y:Math.sin(pitch*radians),
    z:horizontal*Math.cos(yaw*radians),
  });
}
function near(actual,expected){
  assert.ok(Math.abs(actual-expected)<1e-8,`Expected ${expected}, got ${actual}`);
}
function insideEyeLimits({yaw,pitch}){
  const clamped=clampGaze(yaw,pitch);
  near(yaw,clamped.yaw);
  near(pitch,clamped.pitch);
}

// Keep the fitted frontal eye contact with the 7° lift.
const fit=JSON.parse(fs.readFileSync(new URL('../dist/assets/fitted.json',import.meta.url)));
const [front,left,leftProfile,back,rightProfile,right]=fit.cameras.map(camera=>{
  const [x,y,z]=camera.R[2];
  return orthographicGaze({x,y,z});
});
near(front.pitch,-10.100598572644227+7);
assert.ok(Math.abs(front.yaw)<2);
assert.ok(front.inRange);
const centered={yaw:0,pitch:0,vergence:0,inRange:false};
assert.ok(left.inRange && right.inRange);
near(left.yaw,-right.yaw);
near(left.pitch,right.pitch);
for(const view of [leftProfile,back,rightProfile])assert.deepEqual(view,centered);

// The viewing cone is larger than the globe's vertical travel.
for(const pitch of [-CAMERA_GAZE_LIMITS.down,-15,0,18,CAMERA_GAZE_LIMITS.up]){
  const vertical=pitch>=0?CAMERA_GAZE_LIMITS.up:CAMERA_GAZE_LIMITS.down;
  const maxYaw=CAMERA_GAZE_LIMITS.yaw*Math.sqrt(1-(pitch/vertical)**2);
  for(const side of [-1,1]){
    const edge=fromView(side*maxYaw,pitch);
    assert.ok(edge.inRange);
    near(edge.yaw,-fromView(-side*maxYaw,pitch).yaw);
    assert.ok(Math.abs(edge.yaw)<=Math.min(maxYaw,GAZE_LIMITS.yaw)+1e-8);
    insideEyeLimits(edge);
    assert.deepEqual(fromView(side*(maxYaw+.05),pitch),centered);
  }
}
for(const pitch of [-90,-30.01,42.01,90])assert.deepEqual(fromView(0,pitch),centered);
assert.ok(fromView(34,8.5).inRange);
assert.ok(fromView(24,22).inRange);
assert.ok(fromView(0,-28).inRange);
assert.ok(fromView(0,40).inRange);
assert.ok(fromView(40,10).inRange);
near(fromView(42,0).yaw,GAZE_LIMITS.yaw);
for(const side of [-1,1]){
  assert.ok(fromView(side*33,24).inRange);
  const oblique=fromView(side*26,17);
  assert.ok(oblique.inRange && oblique.pitch>-5);
  assert.ok(side*oblique.yaw>23 && side*oblique.yaw<26);
}
for(let elevation=9;elevation<CAMERA_GAZE_LIMITS.up;elevation+=.25){
  assert.ok(fromView(0,elevation+.25).pitch>=fromView(0,elevation).pitch);
}
for(let yaw=0;yaw<=44;yaw+=.5){
  for(let pitch=-32;pitch<=44;pitch+=.5){
    const right=fromView(yaw,pitch),left=fromView(-yaw,pitch);
    assert.equal(left.inRange,right.inRange);
    near(left.yaw,-right.yaw);
    near(left.pitch,right.pitch);
    insideEyeLimits(right);
  }
}

// At full lateral travel the globe pitches down to keep the pupil center in the lid opening.
assert.deepEqual(clampGaze(0,18),{yaw:0,pitch:7});
assert.deepEqual(clampGaze(0,-30),{yaw:0,pitch:-24});
assert.deepEqual(clampGaze(12,4),{yaw:12,pitch:4});
for(const side of [-1,1]){
  const fullTurn=clampGaze(side*45,0);
  near(fullTurn.yaw,side*36);
  near(fullTurn.pitch,-12.152);

  const motion=new GazeMotion(),edge=fromView(side*42,0),outside=fromView(side*42.1,0);
  motion.update(0,edge);motion.update(1,edge);
  near(motion.snapshot().yaw,side*36);
  motion.update(2,outside);motion.update(2.15,outside);
  near(motion.snapshot().yaw,side*36);
  motion.update(2.25,outside);
  assert.ok(motion.snapshot().yaw*side>0 && motion.snapshot().yaw*side<36);
  motion.update(3,outside);motion.update(4,fromView(-side*80,0));
  for(const eye of motion.snapshot().eyes)assert.deepEqual(eye,{yaw:0,pitch:0});
  motion.update(5,edge);motion.update(6,edge);
  near(motion.snapshot().yaw,side*36);

  const converged={yaw:-side*36,pitch:7,vergence:GAZE_LIMITS.vergence};
  for(let t=7;t<=8;t+=.002){
    motion.update(t,converged);
    for(const eye of motion.snapshot().eyes)insideEyeLimits(eye);
  }
  const settled=motion.snapshot();
  near(settled.yaw,-side*(GAZE_LIMITS.yaw-GAZE_LIMITS.vergence));
  near(settled.vergence,GAZE_LIMITS.vergence);
}
console.log('Orthographic gaze checks passed.');
