import assert from 'node:assert/strict';
import {IdleMotion,restingIdle} from '../dist/vendor/IdleMotion.js';

function generator(seed){
  return ()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/2**32);
}
function replay(rate,seconds){
  const motion=new IdleMotion(generator(42)),samples=[];
  for(let i=0;i<=rate*seconds;i++){
    const out=motion.sample(i/rate,true);
    if(i%(rate/30)===0)samples.push(out);
  }
  return samples;
}
const samples=replay(30,600);
assert.deepEqual(replay(60,600),samples);
const expressions=['smileClosed','pride','anger'];
const peaks=Object.fromEntries([...expressions,'blink'].map(key=>[key,0]));
let neutral=0,returns=0,away=false;
for(const p of samples){
  assert.ok(Object.values(p).every(Number.isFinite));
  const active=expressions.filter(key=>p[key]>0);
  assert.ok(active.length<=1);
  if(!active.length)neutral++;
  if(Math.abs(p.gazeYaw)>=2)away=true;
  if(away&&Math.abs(p.gazeYaw)<1){returns++;away=false;}
  for(const key of Object.keys(peaks))peaks[key]=Math.max(peaks[key],p[key]);
  assert.ok(Math.abs(p.headYaw)<=2.2&&Math.abs(p.headPitch)<=1.1);
}
const fraction=neutral/samples.length;
assert.ok(fraction>.87&&fraction<.95);
assert.ok(returns>50&&peaks.blink===1);
for(const key of expressions)assert.ok(peaks[key]>0&&peaks[key]<=.18);

const motion=new IdleMotion(generator(7));
motion.sample(0,true);
for(let i=1;i<400;i++)motion.sample(i/30,true);
const before=motion.sample(14,true),start=motion.sample(14,false);
assert.equal(before.headYaw,start.headYaw);
assert.deepEqual(motion.sample(14.5,false),restingIdle);
assert.deepEqual(motion.sample(90,true),restingIdle);
for(let i=0;i<600;i++){
  const held=motion.sample(90+i/30,true,{head:true,gaze:true,blink:true,expression:true});
  assert.deepEqual(held,restingIdle);
}
motion.reset();
assert.deepEqual(motion.sample(10000,true),restingIdle);
console.log(`Idle replay passed at 30/60 FPS: ${(fraction*100).toFixed(1)}% neutral, ${returns} gaze returns in 600 s.`);
