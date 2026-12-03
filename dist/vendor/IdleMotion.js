// All times are seconds. Sample bounded gestures in time so a sparse frame
// changes the sampling of a movement, never its duration or its random target.
export const restingIdle = Object.freeze({
  headYaw:0, headPitch:0, gazeYaw:0, gazePitch:0,
  smileClosed:0, anger:0, pride:0, blink:0,
});
const channels = ['head','gaze','expression','blink'];
const waits = {head:[3,8], gaze:[2.8,7.5], expression:[10,25], blink:[3,7]};
const smooth = value => {
  const t = Math.max(0, Math.min(1, value));
  return t*t*t*(10+t*(-15+6*t));
};
function envelope(t, rise, hold, fall) {
  return smooth(t/rise) * (1-smooth((t-rise-hold)/fall));
}

export class IdleMotion {
  constructor(random = Math.random) {
    this.random = random;
    this.reset();
  }
  reset() {
    this.enabled = false;
    this.output = restingIdle;
    this.fade = null;
    this.head = this.glance = this.lean = this.expression = this.blink = null;
    this.center = {yaw:0,pitch:0};
    this.due = Object.fromEntries(channels.map(k => [k,Infinity]));
  }
  range(min,max) { return min+(max-min)*this.random(); }
  schedule(channel,time) {
    this.due[channel] = time+this.range(...waits[channel]);
  }
  clear(channel) {
    this.due[channel] = Infinity;
    if (channel === 'gaze') {
      this.glance = this.lean = null;
      this.center = {yaw:0,pitch:0};
    } else {
      this[channel] = null;
      if (channel === 'head') this.lean = null;
    }
  }
  event(channel,time) {
    if (channel === 'head') {
      this.head = {start:time,duration:this.range(1,2.5),
        fromYaw:this.head?.yaw ?? 0,fromPitch:this.head?.pitch ?? 0,
        yaw:this.range(-1.2,1.2),pitch:this.range(-.7,.7)};
      this.schedule('head',time);
    } else if (channel === 'gaze') {
      if (!this.glance) {
        const yaw = this.range(2,5)*(this.random()<.5?-1:1);
        const pitch = this.range(-2,1.5), hold = this.range(.7,2.2);
        this.glance = {yaw,pitch,second:this.random()<.16};
        this.due.gaze = time+hold;
        if (hold>1.45 && Number.isFinite(this.due.head))
          this.lean = {start:time+.46,hold:hold-.95,yaw:yaw*.19,pitch:pitch*.18};
        // An occasional blink accompanies a change of fixation. Only advance
        // an already approaching blink, preserving a refractory interval.
        if (this.due.blink-time<1.1 && this.random()<.35) this.due.blink=time+.12;
      } else if (this.glance.second) {
        this.glance.yaw += this.range(-1,1);
        this.glance.pitch += this.range(-.6,.6);
        this.glance.second = false;
        this.due.gaze = time+this.range(.45,.9);
      } else {
        this.glance = null;
        this.center = {yaw:this.range(-.7,.7),pitch:this.range(-.4,.4)};
        this.schedule('gaze',time);
      }
    } else if (channel === 'blink') {
      this.blink = {start:time,speed:this.range(.85,1.15)};
      this.schedule('blink',time);
    } else {
      const pick = this.random();
      const [name,low,high] = pick<.70 ? ['smileClosed',.08,.18] :
        pick<.92 ? ['pride',.05,.12] : ['anger',.03,.08];
      const duration = this.range(1.2,2.4);
      this.expression = {start:time,duration,name,peak:this.range(low,high)};
      this.schedule('expression',time+duration);
    }
  }
  sample(time,enabled,blocked={}) {
    if (enabled !== this.enabled) {
      const before = this.output;
      this.reset();
      this.enabled = enabled;
      // A quick second toggle also starts from the current visible pose.
      this.fade = {start:time,from:before};
    }
    if (!enabled && !this.fade) return restingIdle;
    if (enabled) {
      for (const channel of channels) {
        if (blocked[channel]) this.clear(channel);
        else if (this.due[channel] === Infinity) this.schedule(channel,time);
      }
      for (;;) {
        let first = channels[0];
        for (const key of channels) if (this.due[key]<this.due[first]) first=key;
        if (this.due[first]>time) break;
        this.event(first,this.due[first]);
      }
    }
    const out = {...restingIdle};
    if (this.head) {
      const h = this.head, w = smooth((time-h.start)/h.duration);
      out.headYaw = h.fromYaw+(h.yaw-h.fromYaw)*w;
      out.headPitch = h.fromPitch+(h.pitch-h.fromPitch)*w;
    }
    if (this.lean) {
      const l = this.lean, w = envelope(time-l.start,.55,l.hold,.9);
      out.headYaw += l.yaw*w;
      out.headPitch += l.pitch*w;
    }
    const gaze = this.glance ?? this.center;
    out.gazeYaw = gaze.yaw;
    out.gazePitch = gaze.pitch;
    if (this.expression) {
      const e = this.expression;
      out[e.name] = e.peak*envelope((time-e.start)/e.duration,.32,.16,.52);
    }
    if (this.blink) out.blink = envelope((time-this.blink.start)/this.blink.speed,.078,.060,.15);
    if (this.fade) {
      const w = 1-smooth((time-this.fade.start)/.4);
      if (!blocked.head) {
        out.headYaw += this.fade.from.headYaw*w;
        out.headPitch += this.fade.from.headPitch*w;
      }
      if (!blocked.expression)
        for (const key of ['smileClosed','anger','pride']) out[key] += this.fade.from[key]*w;
      if (!blocked.blink) out.blink += this.fade.from.blink*w;
      if (w===0) this.fade=null;
    }
    this.output = out;
    return out;
  }
}
