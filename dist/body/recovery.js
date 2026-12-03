import {clamp, groundHeight, sides} from './scene.js';

const other = side => side === 'left' ? 'right' : 'left';
const mix = (a,b,t) => a + (b-a)*t;
const smooth = t => t*t*(3-2*t);
const X = ([x,y,z], a) => [x,y*Math.cos(a)-z*Math.sin(a),y*Math.sin(a)+z*Math.cos(a)];
const Y = ([x,y,z], a) => [x*Math.cos(a)+z*Math.sin(a),y,-x*Math.sin(a)+z*Math.cos(a)];

function rotate([w,x,y,z], [a,b,c]) {
  const i = 2*(y*c-z*b), j = 2*(z*a-x*c), k = 2*(x*b-y*a);
  return [a+w*i+y*k-z*j,b+w*j+z*i-x*k,c+w*k+x*j-y*i];
}

function pelvisAxes(state) {
  const [w,x,y,z] = state.root.slice(3);
  return {up:rotate([w,x,y,z],[0,0,1]), local: v => rotate([w,-x,-y,-z], v)};
}

// Solve a world-space ankle target using the rig's X-Y hip, Y knee and Y-X-Z ankle.
function legTargets(state, d, side, point, targets) {
  const {local} = pelvisAxes(state);
  const [x,y,z] = local(point.map((value,i) => value-state.root[i]));
  const dy = y - (side === 'left' ? 1 : -1) * d.hipWidth/2;
  const depth = Math.max(.08,-z);
  const planar = Math.hypot(dy,depth);
  const distance = clamp(Math.hypot(x,planar), .13, d.thigh+d.shin-.001);
  const knee = clamp(Math.acos(clamp((distance**2-d.thigh**2-d.shin**2)/(2*d.thigh*d.shin),-1,1)), 0,2.30);
  const hip = clamp(-Math.atan2(x,planar)-Math.atan2(d.shin*Math.sin(knee),d.thigh+d.shin*Math.cos(knee)),-1.68,1.20);
  const spread = clamp(Math.atan2(dy,depth),-.53,.53);
  const footAxis = direction => Y(X(local(Y(direction,state.terrain.pitch)), -spread), -hip-knee);
  const u = footAxis([1,0,0]), v = footAxis([0,1,0]), n = footAxis([0,0,1]);
  Object.assign(targets, {
    [side+'_abduct']:spread, [side+'_hip']:hip, [side+'_knee']:knee,
    [side+'_ankle']:clamp(Math.atan2(n[0],n[2]),-1.17,1.17),
    [side+'_roll']:clamp(Math.asin(clamp(-n[1],-1,1)),-.48,.48),
    [side+'_yaw']:clamp(Math.atan2(u[1],v[1]),-.31,.31),
  });
}

function ankleHeight(state, d, x, y) {
  return groundHeight(state.terrain,x,y) + d.sole/Math.cos(state.terrain.pitch) - .0004;
}

function anchor(state, side) {
  return state.joints[side+'_ankle'].anchor;
}

export class LiveRecovery {
  constructor(dimensions, initial) {
    this.d = dimensions;
    this.standing = initial.hip[2] - Math.min(...initial.ankles.map(ankle => ankle.z)) + dimensions.sole;
    this.phase = 'balance';
    this.started = 0;
    this.steps = 0;
    this.landings = 0;
    this.falls = 0;
    this.getups = 0;
    this.events = [];
  }

  enter(phase, time) {
    this.phase = phase;
    this.started = time;
    this.events.push({phase,time});
    if (this.events.length > 256) this.events.shift();
  }

  rebase(state) {
    return {
      points: Object.fromEntries(sides.map(side => [side,anchor(state,side).slice()])),
      origins: Object.fromEntries(sides.map(side => [side,state.feet[side].position.slice()])),
      center: state.centerOfMass.slice(),
    };
  }

  recoveryFoot(side, center, terrain) {
    const {scale,width} = this.d;
    const left = side === 'left';
    const x = center[0] + (left ? .075 : -.115)*scale;
    const y = center[1] + (left ? 1 : -1)*width/2;
    return [x,y,groundHeight(terrain,x,y)];
  }

  findRecoveryOrigin(state) {
    const center = state.root.slice(0,2);
    if (!state.terrain.rise) return center;
    const {scale,foot} = this.d;
    let winner = center, best = Infinity;
    // A fall beside the step is easier to recover from with both complete
    // soles on the lower surface or both on top of the platform.
    for (const x of [0,-.31,.31]) {
      for (const y of [0,-.25,.25,-.40,.40]) {
        const candidate = [center[0]+x*scale, center[1]+y*scale];
        const heights = sides.flatMap(side => {
          const [px,py] = this.recoveryFoot(side,candidate,state.terrain);
          return [-1,1].flatMap(a => [-1,1].map(b =>
            groundHeight(state.terrain,px+.052*scale+a*foot[0],py+b*foot[1])));
        });
        const score = Math.hypot(x,y) + 6*(Math.max(...heights)-Math.min(...heights));
        if (score < best) {
          best = score;
          winner = candidate;
        }
      }
    }
    return winner;
  }

  control(state, controller) {
    const {up} = pelvisAxes(state);
    const relativeHeight = state.root[2] - groundHeight(state.terrain,state.root[0],state.root[1]);
    const collapsed = up[2] < .58 || relativeHeight < .62*this.standing ||
      (state.bodyContact && relativeHeight < .76*this.standing);
    if ((this.phase === 'balance' || this.phase === 'step') && collapsed) {
      this.falls++;
      this.enter('fallen',state.time);
    }
    if (this.phase === 'fallen') {
      if (state.time - this.started < .52) return {};
      this.recoveryOrigin = this.findRecoveryOrigin(state);
      this.enter('getup',state.time);
    }
    if (this.phase === 'getup') return this.rise(state, up, controller);

    const baseline = this.base ? {...state, footOrigins:this.base.origins, centerTarget:this.base.center} : state;
    const control = controller(baseline);
    if (!control.targets) return control;
    if (this.phase === 'balance') this.maybeStep(state);
    if (this.phase !== 'step') {
      if (this.base) this.holdNewStance(state, control);
      return control;
    }
    const {side, start, end} = this.swing;
    const t = clamp((state.time-this.started)/.34,0,1);
    const foothold = this.base?.points[other(side)] ?? anchor(state,other(side));
    const swing = start.map((value,i) => mix(value,end[i],smooth(t)));
    swing[2] += .108*this.d.scale*Math.sin(Math.PI*t);
    legTargets(state,this.d,side,swing,control.targets);
    legTargets(state,this.d,other(side),foothold,control.targets);
    for (const part of ['abduct','hip','knee','ankle','roll','yaw']) {
      const name = side+'_'+part;
      control.torques[name] = clamp(state.joints[name].gravityTorque,-80,80);
    }
    if ((t >= .91 && state.feet[side].contacts && Math.hypot(swing[0]-anchor(state,side)[0],swing[1]-anchor(state,side)[1]) < .10) ||
        state.time-this.started >= .52) {
      if (state.feet[side].contacts && Math.hypot(start[0]-anchor(state,side)[0],start[1]-anchor(state,side)[1]) > .05) {
        this.landings++;
      }
      this.base = this.rebase(state);
      this.base.targets = {...control.targets};
      this.enter('balance',state.time);
    }
    return control;
  }

  maybeStep(state) {
    const {centerOfMass:c, centerVelocity:v, feet} = state;
    if (state.time-this.started < .32 || Math.hypot(v[0],v[1]) < .20 || !sides.some(side => feet[side].contacts)) return;
    const estimated = [c[0]+.42*v[0],c[1]+.42*v[1]];
    const positions = sides.map(side => feet[side].position);
    const outside = estimated.some((value,i) => {
      const limits = positions.map(point => point[i]);
      const edge = (i === 0 ? .097 : .038)*this.d.scale;
      return value < Math.min(...limits)-edge || value > Math.max(...limits)+edge;
    });
    if (!outside) return;
    const lateral = Math.abs(v[1]) > .67*Math.abs(v[0]);
    const preferred = lateral ? (v[1]>0?'left':'right') :
      (v[0] > 0 ? (positions[0][0] < positions[1][0]?'left':'right') : (positions[0][0] > positions[1][0]?'left':'right'));
    const side = feet[other(preferred)].contacts ? preferred : other(preferred);
    const start = anchor(state,side).slice(), support = anchor(state,other(side));
    const end = [
      clamp(estimated[0]-.045,support[0]-.39*this.d.scale,support[0]+.39*this.d.scale),
      start[1]+clamp(estimated[1]-start[1],-.22*this.d.scale,.22*this.d.scale),
      0,
    ];
    end[1] = side==='left' ? Math.max(end[1],support[1]+.16*this.d.scale) : Math.min(end[1],support[1]-.16*this.d.scale);
    end[2] = ankleHeight(state,this.d,end[0],end[1]);
    if (Math.hypot(end[0]-start[0],end[1]-start[1]) < .06) return;
    this.swing = {side,start,end};
    this.steps++;
    this.enter('step',state.time);
  }

  holdNewStance(state, control) {
    const elapsed = state.time-this.started;
    // Carry the landing angles into the next support interval. A small IK
    // correction accounts for orientation or contact changes just after landing.
    const targets = {...this.base.targets};
    for (const side of sides) {
      legTargets(state,this.d,side,this.base.points[side],targets);
      for (const part of ['abduct','hip','knee','ankle','roll','yaw']) {
        const key = side+'_'+part;
        control.targets[key] = mix(this.base.targets[key],targets[key],.30*Math.max(0,1-elapsed/.55));
      }
    }
  }

  rise(state, up, controller) {
    const elapsed = state.time-this.started;
    const {mass,root,rootVelocity:v} = state;
    const d = this.d, g = state.terrain;
    const [x,y] = this.recoveryOrigin;
    const tuck = smooth(clamp(elapsed/.38,0,1));
    const plant = smooth(clamp((elapsed-.76)/.60,0,1));
    const stand = smooth(clamp((elapsed-1.20)/.95,0,1));
    const ground = Math.min(...sides.map(side => this.recoveryFoot(side,this.recoveryOrigin,g)[2]));
    const planting = smooth(clamp((elapsed-2.15)/.55,0,1));
    const crouch = mix(.47*d.scale+g.rise,.46*d.scale,plant);
    const height = mix(crouch,this.standing-(.046+.037*planting)*d.scale,stand);
    const rootForce = [
      clamp(mass*(36*(x-root[0])-10*v[0]),-mass*5,mass*5),
      clamp(mass*(36*(y-root[1])-10*v[1]),-mass*5,mass*5),
      clamp(mass*(7.4+57*(ground+height-root[2])-12*v[2]),0,mass*16),
    ];
    const worldAngular = rotate(root.slice(3),v.slice(3));
    const forward = rotate(root.slice(3),[1,0,0]);
    const yaw = Math.atan2(forward[1],forward[0]);
    const tilt = Math.acos(clamp(up[2],-1,1)), axisLength = Math.hypot(up[0],up[1]);
    const axis = axisLength > .005 ? [up[1]/axisLength,-up[0]/axisLength] : [up[2]<0?1:0,0];
    const rootTorque = [
      clamp(420*tilt*axis[0]-65*worldAngular[0],-280,280),
      clamp(420*tilt*axis[1]-65*worldAngular[1],-280,280),
      clamp(-145*yaw-25*worldAngular[2],-120,120),
    ];
    const control = controller(state);
    if (!control.targets) return control;
    control.rootAssist = [...rootForce,...rootTorque];
    const grounded = up[2] > .92 && state.root[2]-ground > .86*this.standing &&
      sides.every(side => state.feet[side].contacts) && Math.hypot(...v.slice(0,3)) < .22;
    for (const [i,side] of sides.entries()) {
      const sign = i ? -1 : 1;
      const [footX,footY] = this.recoveryFoot(side,this.recoveryOrigin,g);
      const floor = ankleHeight(state,d,footX,footY);
      const clearance = Math.max(0,state.feet[side].clearance);
      const foothold = [footX,footY,floor-.004*d.scale-planting*Math.min(.025*d.scale,clearance)];
      const leg = {...state.targets, [side+'_hip']:-1.13, [side+'_knee']:2.10, [side+'_ankle']:-.85};
      const ik = {};
      if (up[2]>.68) legTargets(state,d,side,foothold,ik);
      for (const part of ['abduct','hip','knee','ankle','roll','yaw']) {
        const key = side+'_'+part;
        const tucked = mix(state.joints[key].position,leg[key],tuck);
        control.targets[key] = mix(tucked,ik[key]??tucked,plant*clamp((up[2]-.64)/.32,0,1));
        control.torques[key] = clamp(state.joints[key].gravityTorque,-65,65);
      }
      control.targets[side+'_swing'] = mix(-1.07,state.targets[side+'_swing'],stand);
      control.targets[side+'_spread'] = mix(sign*.53,state.targets[side+'_spread'],stand);
      control.targets[side+'_elbow'] = mix(.54,state.targets[side+'_elbow'],stand);
    }
    if (elapsed > 2.16 && grounded) {
      this.getups++;
      this.base = this.rebase(state);
      this.base.targets = {...control.targets};
      this.enter('balance',state.time);
    } else if (elapsed > 4.4) {
      this.recoveryOrigin = this.findRecoveryOrigin(state);
      this.enter('getup',state.time);
    }
    return control;
  }
}
