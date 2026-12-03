/** Bounded whole-globe gaze. Angles are degrees; positive yaw is model +X,
 * positive pitch is up. Delayed acquisition and finite saccades approximate
 * the observed latency/main sequence, not an individual's clinical physiology.
 */
export const GAZE_LIMITS = Object.freeze({yaw:36,up:7,down:24,vergence:1.6});
export const CAMERA_GAZE_LIMITS = Object.freeze({yaw:42,up:42,down:30});
export const GAZE_DYNAMICS = Object.freeze({
  delaySeconds:.20,fixationSeconds:.08,triggerDegrees:.35,settleDegrees:.12,
  durationInterceptSeconds:.030,durationPerDegreeSeconds:.0028,
  maxSpeedDegPerSecond:500,maxAccelerationDegPerSecond2:30000,
  interruptionSeconds:5,
  profile:'Finite smooth saccade with amplitude-dependent duration and longer deceleration for larger turns; phenomenological approximation.'
});
export const DEFAULT_GAZE = Object.freeze({yaw:0,pitch:0,followCamera:false});
const rad=Math.PI/180;
const finite=v=>typeof v==='number'&&Number.isFinite(v)?v:0;
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
function smoothstep(low,high,value){
  const t=clamp((value-low)/(high-low),0,1);
  return t*t*(3-2*t);
}

// S2 pupil-center visibility with the fitted lids open. Sideways gaze reaches
// farther below the horizontal axis, where the medial lid leaves more room.
function upperPitch(side){
  return GAZE_LIMITS.up-.10*side-.012*side*side;
}
function clampEyePitch(pitch,side){
  return clamp(finite(pitch),-GAZE_LIMITS.down+.19*side,upperPitch(side));
}
export function clampGaze(yaw=0,pitch=0){
  yaw=clamp(finite(yaw),-GAZE_LIMITS.yaw,GAZE_LIMITS.yaw);
  return {yaw,pitch:clampEyePitch(pitch,Math.abs(yaw))};
}
export function normalizeGaze(settings={}){
  settings=settings&&typeof settings==='object'?settings:{};
  return {...clampGaze(settings.yaw,settings.pitch),followCamera:settings.followCamera===true};
}
function limitTarget(target){
  target=target&&typeof target==='object'?target:{};
  const vergence=clamp(finite(target.vergence),0,GAZE_LIMITS.vergence);
  const maxYaw=GAZE_LIMITS.yaw-vergence;
  const yaw=clamp(finite(target.yaw),-maxYaw,maxYaw);
  return [yaw,clampEyePitch(target.pitch,Math.abs(yaw)+vergence),vergence];
}
// Conjugate rotation and vergence add in one eye. Measure the larger globe
// movement, rather than the norm of three controller coordinates.
const eyeMagnitude=v=>Math.max(Math.hypot(v[0]-v[2],v[1]),Math.hypot(v[0]+v[2],v[1]));

export class GazeMotion {
  constructor(){
    this.position=[0,0,0];this.velocity=[0,0,0];this.acceleration=[0,0,0];
    this.lastTime=null;this.pending=null;this.saccade=null;this.holdUntil=-Infinity;this.phase='fixation';
  }
  suspend(){
    this.lastTime=null;this.pending=null;this.saccade=null;this.holdUntil=-Infinity;
    this.velocity.fill(0);this.acceleration.fill(0);this.phase='fixation';
  }
  observe(time,goal){
    const reference=this.saccade?this.saccade.to:this.position;
    const error=eyeMagnitude(goal.map((v,i)=>v-reference[i]));
    const centering=goal.every(value=>value===0);
    if(error<=(centering?0:GAZE_DYNAMICS.settleDegrees))this.pending=null;
    else if(error>(centering?0:GAZE_DYNAMICS.triggerDegrees)&&!this.pending)this.pending={since:time,to:goal};
    // Keep the first acquisition deadline while the camera moves. Updating a
    // pending endpoint must not postpone the eye turn indefinitely.
    if(this.pending)this.pending.to=goal;
  }
  begin(time,to){
    const from=[...this.position],delta=to.map((v,i)=>v-from[i]),amplitude=eyeMagnitude(delta);
    const skew=clamp((amplitude-10)/30,0,1);
    // The observed main sequence motivates 30 ms + 2.8 ms/degree. Smooth
    // polynomial profiles are an animation approximation, not a fitted eye
    // muscle model. A larger turn has an earlier speed peak and longer braking.
    const peakBound=1.875*(1-skew)+2.0736*skew;
    const accelerationBound=5.773503*(1-skew)+8.2*skew;
    const duration=Math.max(
      GAZE_DYNAMICS.durationInterceptSeconds+GAZE_DYNAMICS.durationPerDegreeSeconds*amplitude,
      amplitude*peakBound/GAZE_DYNAMICS.maxSpeedDegPerSecond,
      Math.sqrt(amplitude*accelerationBound/GAZE_DYNAMICS.maxAccelerationDegPerSecond2)
    );
    this.saccade={start:time,end:time+duration,duration,from,to:[...to],delta,amplitude,skew};
  }
  advance(time,inclusive){
    // Advance scheduled events in wall time, before observing a new sample.
    // A sparse frame cannot retroactively send a newly seen target into an
    // already-started saccade. At low FPS the fast trajectory is undersampled,
    // rather than stretched into slow pursuit or repeatedly reset.
    for(;;){
      if(this.saccade){
        const s=this.saccade;
        if(time>=s.end){
          this.position=[...s.to];this.velocity.fill(0);this.acceleration.fill(0);
          this.holdUntil=s.end+GAZE_DYNAMICS.fixationSeconds;this.saccade=null;
        }else{
          const u=clamp((time-s.start)/s.duration,0,1),q=1-u,w=s.skew;
          const symmetric=u*u*u*(10+u*(-15+6*u));
          const braking=u*u*u*(20+u*(-45+u*(36-10*u)));
          const blend=(1-w)*symmetric+w*braking;
          const speed=((1-w)*30*u*u*q*q+w*60*u*u*q*q*q)/s.duration;
          const acceleration=((1-w)*60*u*q*(1-2*u)+w*60*u*q*q*(2-5*u))/(s.duration*s.duration);
          this.position=s.from.map((v,i)=>v+s.delta[i]*blend);
          this.velocity=s.delta.map(v=>v*speed);this.acceleration=s.delta.map(v=>v*acceleration);
          return;
        }
      }
      if(!this.pending)return;
      const start=Math.max(this.pending.since+GAZE_DYNAMICS.delaySeconds,this.holdUntil);
      if(start>time||(!inclusive&&start===time))return;
      const to=this.pending.to;this.pending=null;this.begin(start,to);
    }
  }
  update(timeSeconds,target){
    if(!Number.isFinite(timeSeconds))return false;
    const goal=limitTarget(target),before=[...this.position],dt=this.lastTime===null?0:timeSeconds-this.lastTime;
    if(this.lastTime===null||dt<0||dt>GAZE_DYNAMICS.interruptionSeconds){
      this.suspend();this.lastTime=timeSeconds;this.observe(timeSeconds,goal);
    }else{
      this.advance(timeSeconds,false);
      this.observe(timeSeconds,goal);
      this.advance(timeSeconds,true);
      this.lastTime=timeSeconds;
    }
    this.phase=this.saccade?'saccade':this.pending?'latency':'fixation';
    // Every pose lies on the segment between two feasible endpoints. The
    // coupled-eye limits are convex, so no boundary clamp causes an impulse.
    return before.some((v,i)=>Math.abs(v-this.position[i])>1e-8);
  }
  snapshot(){
    const [yaw,pitch,vergence]=this.position;
    return {yaw,pitch,vergence,eyes:[clampGaze(yaw-vergence,pitch),clampGaze(yaw+vergence,pitch)]};
  }
  compensateHeadTurn(yaw,pitch){
    if(!yaw&&!pitch)return false;
    // Re-express the existing fixation and both ends of a running saccade in
    // the new head frame. The camera's own motion still incurs saccadic latency.
    const shift=v=>limitTarget({yaw:v[0]+yaw,pitch:v[1]+pitch,vergence:v[2]});
    this.position=shift(this.position);
    if(this.pending)this.pending.to=shift(this.pending.to);
    if(this.saccade){
      const s=this.saccade;
      s.from=shift(s.from);s.to=shift(s.to);
      s.delta=s.to.map((v,i)=>v-s.from[i]);
    }
    return true;
  }
}

// An orthographic view has parallel sightlines through both eyes. Its camera
// distance and framing offset carry no information about the fixation target.
export function orthographicGaze({x,y,z}){
  // Test the actual viewing ray before applying any eye-contact calibration.
  const yaw=Math.atan2(x,z)/rad;
  const elevation=Math.atan2(y,Math.hypot(x,z))/rad;
  const vertical=elevation>=0?CAMERA_GAZE_LIMITS.up:CAMERA_GAZE_LIMITS.down;
  const reach=Math.hypot(yaw/CAMERA_GAZE_LIMITS.yaw,elevation/vertical);
  if(z<=0 || reach>1+1e-12)return {yaw:0,pitch:0,vergence:0,inRange:false};

  // Base calibration for the fitted open eyes, before the frontal adjustment.
  // At steeper elevations the lids obscure opposite edges of the pupil.
  const aperturePitch=-11.5-12*y*y*y;
  const front=Math.max(z,0);
  const restingPitch=aperturePitch+3*(1-y*y)*(1-Math.abs(x))*Math.tanh(elevation/15)
    +3*front**3*Math.tanh((elevation-8.5)/12)-4*x*x*front;

  // Give the frontal photo camera (+8.5° elevation) the full 7° lift.
  // Fade it out before the first three-quarter preset on either side.
  const fromFront=Math.acos(clamp(z,-1,1))/rad;
  const frontalLift=7*(1-smoothstep(10,25,fromFront));
  const calibrated=Math.max(restingPitch,elevation-18.6)+frontalLift;
  // Near the camera cone's vertical edges, move towards the lid opening.
  // Looking straight along steep viewing rays would hide the pupil center.
  const upwardPitch=-2.45+.17*(elevation-9)-.9*smoothstep(29,42,elevation);
  const pitch=elevation>=0
    ?Math.min(calibrated,upwardPitch)
    :calibrated+(.55*elevation-5-calibrated)*smoothstep(9,20,-elevation);

  // Trade some sideways rotation for upward travel at raised oblique views.
  // At the widest angles, the far pupil approaches the upper lid and nose.
  const cameraSide=Math.abs(yaw);
  const yawScale=1-.18*smoothstep(9,30,elevation)*smoothstep(10,24,cameraSide);
  const yawLimit=GAZE_LIMITS.yaw-11*smoothstep(12,40,elevation)
    -3*smoothstep(32,42,cameraSide)*smoothstep(3,12,elevation);
  const eyeSide=Math.min(cameraSide*yawScale,yawLimit);
  const obliqueOffset=2*smoothstep(25,36,eyeSide)
    +(2*smoothstep(6,18,elevation)+5*smoothstep(19,38,elevation))*smoothstep(12,32,eyeSide)
    +4*smoothstep(17,25,elevation)*smoothstep(8,26,eyeSide);
  return {...clampGaze(Math.sign(yaw)*eyeSide,Math.min(pitch,upperPitch(eyeSide)-obliqueOffset)),vergence:0,inRange:true};
}

// While the neck catches up, the eyes aim at the nearest radial boundary of
// their own calibrated viewing cone. The bust-space acquisition test is upstream.
export function coordinatedGaze(direction){
  const yaw=Math.atan2(direction.x,direction.z)/rad;
  const pitch=Math.atan2(direction.y,Math.hypot(direction.x,direction.z))/rad;
  const vertical=pitch>=0?CAMERA_GAZE_LIMITS.up:CAMERA_GAZE_LIMITS.down;
  const reach=Math.max(1,Math.hypot(yaw/CAMERA_GAZE_LIMITS.yaw,pitch/vertical));
  if(reach===1)return orthographicGaze(direction);
  const y=yaw*rad/reach,p=pitch*rad/reach;
  return orthographicGaze({x:Math.sin(y)*Math.cos(p),y:Math.sin(p),z:Math.cos(y)*Math.cos(p)});
}

export function cameraGaze(cameraPosition,pivots){
  const mid=[0,1,2].map(i=>(pivots[0][i]+pivots[1][i])*.5);
  const d=mid.map((v,i)=>finite(cameraPosition[i])-v),distance=Math.hypot(...d);
  // A target behind the head cannot be acquired by eye rotation alone.
  if(distance<.08||d[2]<=.04)return {yaw:0,pitch:0,vergence:0};
  const yaw=Math.atan2(d[0],d[2])/rad,pitch=Math.atan2(d[1],Math.hypot(d[0],d[2]))/rad;
  const ipd=Math.hypot(...pivots[0].map((v,i)=>v-pivots[1][i]));
  return {...clampGaze(yaw,pitch),vergence:Math.min(GAZE_LIMITS.vergence,Math.atan2(ipd*.5,Math.max(distance,.45))/rad)};
}

function matrix(angles){
  const y=angles.yaw*rad,p=angles.pitch*rad,cy=Math.cos(y),sy=Math.sin(y),cp=Math.cos(p),sp=Math.sin(p);
  return [cy,-sy*sp,sy*cp,0,cp,sp,-sy,-cy*sp,cy*cp];
}
function rotate(source,offset,destination,targetOffset,pivot,R,normal=false){
  const x=source[offset]-(normal?0:pivot[0]),y=source[offset+1]-(normal?0:pivot[1]),z=source[offset+2]-(normal?0:pivot[2]);
  for(let c=0;c<3;c++)destination[targetOffset+c]=R[c*3]*x+R[c*3+1]*y+R[c*3+2]*z+(normal?0:pivot[c]);
}

function sphereCenter(positions,ids){
  const origin=[0,0,0];for(const i of ids)for(let k=0;k<3;k++)origin[k]+=positions[i*3+k]/ids.length;
  const A=Array.from({length:4},()=>Array(5).fill(0));
  for(const i of ids){
    const x=(positions[i*3]-origin[0])*1000,y=(positions[i*3+1]-origin[1])*1000,z=(positions[i*3+2]-origin[2])*1000;
    const row=[2*x,2*y,2*z,1],b=x*x+y*y+z*z;
    for(let j=0;j<4;j++){for(let k=0;k<4;k++)A[j][k]+=row[j]*row[k];A[j][4]+=row[j]*b;}
  }
  for(let c=0;c<4;c++){
    let pivot=c;for(let j=c+1;j<4;j++)if(Math.abs(A[j][c])>Math.abs(A[pivot][c]))pivot=j;
    if(Math.abs(A[pivot][c])<1e-12)return origin;
    [A[c],A[pivot]]=[A[pivot],A[c]];const divisor=A[c][c];for(let k=c;k<5;k++)A[c][k]/=divisor;
    for(let j=0;j<4;j++)if(j!==c){const f=A[j][c];for(let k=c;k<5;k++)A[j][k]-=f*A[c][k];}
  }
  return origin.map((v,i)=>v+A[i][4]/1000);
}

export class EyeGazeRig {
  constructor(model,restPositions){
    this.model=model;this.pivots=null;this.cache=null;
    this.nativeIds=[1,2].map(cid=>Array.from({length:model.numVertices},(_,i)=>i).filter(i=>model.componentId[i]===cid));
    this.scleraIds=this.nativeIds.map(ids=>{
      const s=ids.filter(i=>model.materialId[i]===4),zs=s.map(i=>restPositions[i*3+2]).sort((a,b)=>a-b),cut=zs[Math.floor(zs.length*.70)];
      return s.filter(i=>restPositions[i*3+2]<cut);
    });
    this.updatePivots(restPositions);
  }
  getPivots(native){return this.scleraIds.map(ids=>sphereCenter(native,ids));}
  updatePivots(native){this.pivots=this.getPivots(native);}
  capture(native,topology,positions,normals){
    this.updatePivots(native);
    if(this.topology!==topology){
      this.cache=[1,2].map(cid=>{
        const ids=[];
        for(let i=0;i<topology.renderToVertex.length;i++){
          if(topology.componentId[topology.renderToVertex[i]]===cid)ids.push(i);
        }
        return {ids,p:new Float32Array(ids.length*3),n:new Float32Array(ids.length*3)};
      });
      this.topology=topology;
    }
    for(const {ids,p,n} of this.cache){
      for(let i=0;i<ids.length;i++){
        const src=ids[i]*3,dst=i*3;
        p[dst]=positions[src];p[dst+1]=positions[src+1];p[dst+2]=positions[src+2];
        n[dst]=normals[src];n[dst+1]=normals[src+1];n[dst+2]=normals[src+2];
      }
    }
  }
  applySurface(positions,normals,pose){
    if(!this.cache)return;
    this.cache.forEach((entry,eye)=>{
      const R=matrix(pose.eyes[eye]);
      entry.ids.forEach((id,i)=>{rotate(entry.p,i*3,positions,id*3,this.pivots[eye],R);rotate(entry.n,i*3,normals,id*3,this.pivots[eye],R,true);});
    });
  }
  applyNative(native,pose){
    const pivots=this.getPivots(native),matrices=pose.eyes.map(matrix);
    for(let i=0;i<this.model.numRenderVertices;i++){
      const src=this.model.uvSource?this.model.uvSource[i]:i,cid=this.model.componentId[src];
      if(cid===1||cid===2)rotate(native,i*3,native,i*3,pivots[cid-1],matrices[cid-1]);
    }
    return native;
  }
  exportState(settings,pose){return {version:16,settings:normalizeGaze(settings),appliedPose:pose,limits:GAZE_LIMITS,cameraLimits:CAMERA_GAZE_LIMITS,dynamics:GAZE_DYNAMICS,
    mode:'Rigid whole-globe rotation after facial symmetry; eyelashes remain on the unrotated eyelids.',
    glbPolicy:'Current applied gaze is baked into neutral and all facial morph endpoints. Camera-follow motion is a browser behavior, not a GLB animation.'};}
}
