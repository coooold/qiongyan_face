import assert from 'node:assert/strict';
import fs from 'node:fs';
import {GAZE_LIMITS, GazeMotion, clampGaze, orthographicGaze} from '../dist/vendor/EyeGaze.js';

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

// Measured with the connected dark center of the eye atlas on the open S2
// surface. The softer outer pupil transition can pass behind a lid.
const fit=JSON.parse(fs.readFileSync(new URL('../dist/assets/fitted.json',import.meta.url)));
const [front,leftOblique,leftProfile,back,rightProfile,rightOblique]=fit.cameras.map(camera=>{
  const [x,y,z]=camera.R[2];
  return orthographicGaze({x,y,z});
});
near(front.pitch,-10.100598572644227+4);
assert.ok(Math.abs(front.yaw)<2);
const centered={yaw:0,pitch:0,vergence:0,inRange:false};
assert.ok(front.inRange);
for(const view of [leftOblique,rightOblique,leftProfile,rightProfile,back]){
  assert.deepEqual(view,centered);
}

// Include the axis and diagonal boundaries themselves; reject targets just beyond.
for(const pitch of [-GAZE_LIMITS.down,-11,0,9,GAZE_LIMITS.up]){
  const vertical=pitch>=0?GAZE_LIMITS.up:GAZE_LIMITS.down;
  const maxYaw=GAZE_LIMITS.yaw*Math.sqrt(1-(pitch/vertical)**2);
  for(const side of [-1,1]){
    const edge=fromView(side*maxYaw,pitch);
    assert.ok(edge.inRange);
    near(edge.yaw,side*maxYaw);
    if(pitch===0 || maxYaw===0)near(edge.pitch,pitch);
    assert.deepEqual(fromView(side*(maxYaw+.05),pitch),centered);
  }
}
for(const pitch of [-90,-22.01,18.01,90])assert.deepEqual(fromView(0,pitch),centered);
for(let elevation=9;elevation<18;elevation+=.25){
  assert.ok(fromView(0,elevation+.25).pitch>=fromView(0,elevation).pitch);
}
for(let yaw=0;yaw<=30;yaw+=.5){
  for(let pitch=-24;pitch<=20;pitch+=.5){
    const right=fromView(yaw,pitch),left=fromView(-yaw,pitch);
    assert.equal(left.inRange,right.inRange);
    near(left.yaw,-right.yaw);near(left.pitch,right.pitch);
    const vertical=right.pitch>=0?GAZE_LIMITS.up:GAZE_LIMITS.down;
    assert.ok(Math.hypot(right.yaw/GAZE_LIMITS.yaw,right.pitch/vertical)<=1+1e-10);
  }
}

// Start at each horizontal endpoint, leave the cone, hold center, then reacquire.
for(const side of [-1,1]){
  const motion=new GazeMotion(),edge=fromView(side*28,0),outside=fromView(side*29,0);
  motion.update(0,edge);motion.update(1,edge);
  near(motion.snapshot().yaw,side*28);
  motion.update(2,outside);motion.update(2.15,outside);
  near(motion.snapshot().yaw,side*28);
  motion.update(2.25,outside);
  assert.ok(motion.snapshot().yaw*side>0 && motion.snapshot().yaw*side<28);
  motion.update(3,outside);motion.update(4,fromView(-side*80,0));
  for(const eye of motion.snapshot().eyes)assert.deepEqual(eye,{yaw:0,pitch:0});
  motion.update(5,edge);motion.update(6,edge);
  near(motion.snapshot().yaw,side*28);
}
assert.deepEqual(clampGaze(28,0),{yaw:28,pitch:0});
assert.deepEqual(clampGaze(0,18),{yaw:0,pitch:18});
assert.deepEqual(clampGaze(0,-22),{yaw:0,pitch:-22});
console.log('Orthographic gaze checks passed.');
