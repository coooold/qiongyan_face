import {Vector3, Ray, Triangle, MathUtils, Quaternion} from './three.module.js';

// The part runs from the forehead to the occiput. Each longitudinal guide
// first follows the scalp, then leaves its last combed point behind the ear.
export const GUIDE_INTERVALS = 36;
export const PIN = 16;
export const STEPS = 32;
const {lerp, smoothstep} = MathUtils;
const vec = (x,y,z) => new Vector3(x,y,z);

function scalpDirection(side, u, t) {
  const angle = lerp(1.06, -.52, u);
  const longitude = lerp(1.92, Math.PI, u);
  const lateral = Math.sin(longitude);
  const back = Math.cos(longitude);
  const arch = Math.cos(angle), front = Math.sin(angle);
  const s = 1-t, b = 3*s*s*t, c = 3*s*t*t, d = t*t*t;
  const x = b*.64*(1-u*u) + c*1.04*lateral + d*lateral;
  const y = s*s*s*arch + b*(arch+.035) + c*(.055+.15*u) - d*(.01+.11*u);
  const z = s*s*s*front + b*(front+.035*(1-u)) + c*(back+.50*(1-u)**3) + d*back;
  const direction=vec(x,y,z).normalize();
  // A shallow widow's peak, recessed temples, then a sweep just above the ear.
  const edge=new Vector3().setFromSphericalCoords(1,
    1.06+.56*smoothstep(t,.18,.80)-.045*Math.sin(2*Math.PI*t),
    1.92*t+.055*Math.sin(2*Math.PI*t));
  direction.lerp(edge,.78*(1-smoothstep(u,0,.34))).normalize();
  const partOffset=(.010*Math.sin(12*u)+.009*Math.sin(21*u))*(1-t)**2;
  return direction.multiply(vec(side*.076,.101,.094)).add(vec(.076*partOffset,0,0)).normalize();
}

function scalpFaces(model, neutral) {
  const faces = [], indices = model.triangles;
  for (let i=0; i<indices.length; i+=3) {
    const ids = [indices[i], indices[i+1], indices[i+2]];
    if (model.componentId[ids[0]] !== 0 || ids.every(id=>neutral[3*id+1]<.255)) continue;
    const points = ids.map(id=>new Vector3().fromArray(neutral,id*3));
    faces.push({ids, points});
  }
  return faces;
}

function bindSurface(ray, faces) {
  const hit = new Vector3(), closest = new Vector3();
  let near = Infinity, face;
  for (const candidate of faces) {
    const [a,b,c] = candidate.points;
    if (!ray.intersectTriangle(a,b,c,false,hit)) continue;
    const distance = hit.distanceToSquared(ray.origin);
    if (distance<near) { near=distance; face=candidate; closest.copy(hit); }
  }
  if (!face) throw new Error('当前模型缺少发型所需的头皮曲面');
  const weights = Triangle.getBarycoord(closest,...face.points,new Vector3());
  return {ids:face.ids, weights, point:closest};
}

// Bind visible edge follicles to nearby skin triangles once. A small spatial
// grid also works with a sculpted head at the moment the groom is enabled.
export function follicleBinder(model,positions){
  const cells=new Map(),size=.009,faces=scalpFaces(model,positions);
  const box=new Triangle(),probe=new Vector3(),closest=new Vector3();
  const key=(x,y,z)=>x+1024*y+1048576*z;
  for(const face of faces){
    const [a,b,c]=face.points;
    const lo=a.clone().min(b).min(c).divideScalar(size).floor();
    const hi=a.clone().max(b).max(c).divideScalar(size).floor();
    for(let z=lo.z;z<=hi.z;z++)for(let y=lo.y;y<=hi.y;y++)for(let x=lo.x;x<=hi.x;x++){
      const k=key(x,y,z);
      if(!cells.has(k))cells.set(k,[]);
      cells.get(k).push(face);
    }
  }
  return function bind(point){
    const x=Math.floor(point.x/size),y=Math.floor(point.y/size),z=Math.floor(point.z/size);
    let nearest=null,best=Infinity;
    for(let dz=-2;dz<=2;dz++)for(let dy=-2;dy<=2;dy++)for(let dx=-2;dx<=2;dx++){
      const cell=cells.get(key(x+dx,y+dy,z+dz));
      if(!cell)continue;
      for(const face of cell){
        box.set(...face.points).closestPointToPoint(point,probe);
        const d=probe.distanceToSquared(point);
        if(d<best){best=d;nearest=face;closest.copy(probe);}
      }
    }
    if(!nearest)return null;
    return {ids:nearest.ids,weights:Triangle.getBarycoord(closest,...nearest.points,new Vector3())};
  };
}

const a = new Vector3(), b = new Vector3(), c = new Vector3(), normal = new Vector3();
const gravityFrame=new Quaternion();
function followSkin(binding, positions, result) {
  const {ids,weights,direction,lift} = binding;
  a.fromArray(positions,3*ids[0]); b.fromArray(positions,3*ids[1]); c.fromArray(positions,3*ids[2]);
  result.copy(a).multiplyScalar(weights.x).addScaledVector(b,weights.y).addScaledVector(c,weights.z);
  Triangle.getNormal(a,b,c,normal);
  if (normal.dot(direction)<0) normal.negate();
  // Blend the local normal with the smooth cranium direction at sparse native faces.
  normal.lerp(direction,.70).normalize();
  return result.addScaledVector(normal,lift);
}

// Posterior depth of the actual posed head, ears, neck and bust. Free guides
// approach these surfaces from behind. Rasterizing triangle interiors also
// covers the large, sparsely tessellated shoulder triangles.
class BackCollider {
  constructor(model) {
    this.indices=model.triangles;
    this.components=model.componentId;
    this.cell=.0025;
    this.width=113; this.height=119;
    this.depth=new Float32Array(this.width*this.height);
  }
  update(p) {
    const {depth,cell,width,height,indices,components}=this;
    depth.fill(Infinity);
    for(let i=0;i<indices.length;i+=3){
      const ia=indices[i]*3, ib=indices[i+1]*3, ic=indices[i+2]*3;
      if(components[indices[i]]!==0 || Math.min(p[ia+1],p[ib+1],p[ic+1])>.335)continue;
      const ax=(p[ia]+.14)/cell, ay=(p[ia+1]-.04)/cell;
      const bx=(p[ib]+.14)/cell, by=(p[ib+1]-.04)/cell;
      const cx=(p[ic]+.14)/cell, cy=(p[ic+1]-.04)/cell;
      const det=(bx-ax)*(cy-ay)-(cx-ax)*(by-ay);
      if(Math.abs(det)<1e-6)continue;
      const x0=Math.max(0,Math.ceil(Math.min(ax,bx,cx))), x1=Math.min(width-1,Math.floor(Math.max(ax,bx,cx)));
      const y0=Math.max(0,Math.ceil(Math.min(ay,by,cy))), y1=Math.min(height-1,Math.floor(Math.max(ay,by,cy)));
      for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
        const u=((x-ax)*(cy-ay)-(y-ay)*(cx-ax))/det;
        const v=((y-ay)*(bx-ax)-(x-ax)*(by-ay))/det;
        if(u<0||v<0||u+v>1)continue;
        const k=y*width+x;
        depth[k]=Math.min(depth[k],p[ia+2]+u*(p[ib+2]-p[ia+2])+v*(p[ic+2]-p[ia+2]));
      }
    }
  }
  limit(point) {
    const x=Math.round((point.x+.14)/this.cell), y=Math.round((point.y-.04)/this.cell);
    if(x<0||x>=this.width||y<0||y>=this.height)return;
    const row=y*this.width, back=this.depth[row+x]-.003;
    if(point.z<=back)return;
    // At the silhouette a sideways slide is shorter than moving the entire
    // lock behind the shoulder. Both exits are tested in the posed depth field.
    const sign=point.x<0?-1:1;
    let edge=x;
    while(edge>=0&&edge<this.width && this.depth[row+edge]-.003<point.z)edge+=sign;
    const edgeX=edge*this.cell-.14;
    if(Math.abs(point.x-edgeX)<point.z-back)point.x=edgeX;
    else point.z=back;
  }
}

const points = () => Array.from({length:STEPS+1},()=>new Vector3());

export class HairGroom {
  constructor(model, neutral, centerX, offsets=null) {
    this.guides=[];
    if(offsets && (offsets.length!==2*(GUIDE_INTERVALS+1)*(STEPS+1)*3 || !offsets.every(Number.isFinite)))
      throw new Error('发型校准数据与引导曲线不匹配');
    this.offsets=offsets;
    this.collider=new BackCollider(model);
    const faces=scalpFaces(model,neutral);
    const origin=vec(centerX,.309,.031);
    for(const side of [-1,1])for(let i=0;i<=GUIDE_INTERVALS;i++){
      const u=i/GUIDE_INTERVALS, pins=[];
      for(let j=0;j<=PIN;j++){
        const t=j/PIN, direction=scalpDirection(side,u,t);
        // Close the part at the rear whorl and leave a narrow irregular scalp line in front.
        direction.x+=side*.003*(1-smoothstep(u,.38,.76))*(1-t);
        direction.normalize();
        const binding=bindSurface(new Ray(origin,direction),faces);
        const puff=Math.sin(Math.PI*t)**.72;
        const rootVolume=smoothstep(u,.34,.82)*.003;
        binding.direction=direction;
        const edge=smoothstep(u,0,.10);
        binding.lift=.00025+rootVolume+(.0008+.0036*edge)*smoothstep(t,0,.23)+(.001+.005*edge)*puff*(1-.28*u);
        pins.push(binding);
      }
      const first=this.guides.length*(STEPS+1)*3;
      // Rebind the fitted combed volume on the original native scalp. The
      // barycentric surface point is the follicle, lift is its styled envelope.
      const shellPins=offsets && pins.map((pin,j)=>{
        const target=followSkin(pin,neutral,new Vector3()).add(a.fromArray(offsets,first+3*j));
        const direction=target.clone().sub(origin).normalize();
        const hit=bindSurface(new Ray(origin,direction),faces);
        hit.direction=direction;
        hit.lift=Math.max(.0004,target.distanceTo(origin)-hit.point.distanceTo(origin));
        return hit;
      });
      this.guides.push({side,u,pins,shellPins,first,rest:points(),position:points(),previous:points(),
        wisp:new Vector3(),wispVelocity:new Vector3(),lengths:new Float32Array(STEPS+1)});
    }
    this.phase=0; this.accumulator=0; this.activeFor=0;
    this.gravity=vec(0,-9.81,0);
    this.windAxis=vec(1,0,0);
  }

  fit(positions,lengthScale=1) {
    this.collider.update(positions);
    for(const g of this.guides){
      const {side,u,rest}=g;
      for(let j=0;j<=PIN;j++)followSkin(g.pins[j],positions,rest[j]);
      const exit=rest[PIN], direction=vec(0,0,0).subVectors(exit,rest[PIN-1]).normalize();
      const drop=(.218+.016*Math.sin(Math.PI*u)+.007*u)*lengthScale;
      for(let j=PIN+1;j<=STEPS;j++){
        const t=(j-PIN)/(STEPS-PIN), ease=t*t*(3-2*t);
        const bend=.010*(1-Math.exp(-12*t));
        rest[j].copy(exit).addScaledVector(direction,bend);
        rest[j].x+=side*Math.sin((1-u)*Math.PI*.5)*(.026*ease+.003*Math.sin(8*t+4*u)*t);
        rest[j].z-=.007*t+.014*ease+.004*Math.sin(4*u)*t;
        rest[j].y-=drop*(t-.075*(1-Math.exp(-t/.075)));
        this.collider.limit(rest[j]);
      }
      // Retain free-guide velocities on sculpt updates in the same head-local frame.
      for(let j=0;j<=STEPS;j++){
        if(g.shellPins){
          if(j<=PIN)followSkin(g.shellPins[j],positions,rest[j]);
          else{
            a.fromArray(this.offsets,g.first+3*j);a.y*=lengthScale;
            rest[j].add(a);this.collider.limit(rest[j]);
          }
        }
        if(j>PIN){
          const t=(j-PIN)/(STEPS-PIN);
          // A long U cut: the side layers clear the shoulders and the middle
          // back retains length. Set rest lengths after cutting and draping.
          const hem=.018*(1-u)**2-.033*smoothstep(u,.08,.89);
          rest[j].y+=hem*lengthScale*smoothstep(t,.43,1);
          if(j>STEPS-6){
            const anchor=rest[STEPS-6],fall=(j-(STEPS-6))/6;
            // Reduce the outward flare below the shoulders. The tips take a
            // slight inward bend, limited by the actual bust surface.
            const weight=.78*smoothstep(fall,0,1);
            rest[j].x=lerp(rest[j].x,anchor.x-side*.003*(1-u),weight);
            rest[j].z=lerp(rest[j].z,anchor.z-.004,weight);
          }
          this.collider.limit(rest[j]);
        }
        if(!this.initialized || j<=PIN){
          g.position[j].copy(rest[j]); g.previous[j].copy(rest[j]);
        }
        if(j)g.lengths[j]=rest[j].distanceTo(rest[j-1]);
      }
    }
    this.activeFor=3;
    this.initialized=true;
  }

  reset() {
    for(const g of this.guides){
      g.wisp.set(0,0,0);g.wispVelocity.set(0,0,0);
      for(let j=0;j<=STEPS;j++){g.position[j].copy(g.rest[j]); g.previous[j].copy(g.rest[j]);}
    }
    this.accumulator=0; this.activeFor=0;
  }

  update(delta,wind,turnAcceleration=0,turnVelocity=0) {
    if(wind || turnAcceleration || turnVelocity)this.activeFor=3;
    if(this.activeFor<=0)return false;
    const dt=1/90;
    this.accumulator+=Math.min(.055,delta);
    let stepped=false;
    while(this.accumulator>=dt){
      this.accumulator-=dt; this.phase+=dt; this.activeFor-=dt;
      this.step(dt,wind,turnAcceleration,turnVelocity); stepped=true;
    }
    // Keep the settled pose under its current gravity and body contacts.
    // A pitched head has a different equilibrium from the authored rest pose.
    if(this.activeFor<=0){
      const threshold=(.0008*dt)**2;
      const moving=this.guides.some(g=>g.wispVelocity.lengthSq()>.0008**2 ||
        g.position.some((p,j)=>j>PIN && p.distanceToSquared(g.previous[j])>threshold));
      if(moving)this.activeFor=.20;
      else this.accumulator=0;
    }
    return stepped;
  }

  step(dt,wind,angularAcceleration,angularVelocity) {
    const velocity=a,segment=b;
    for(const g of this.guides){
      const {position:p,previous,rest}=g;
      // First bending mode of the much lighter loose fibers. Drive the
      // deflection independently of the pinned crown and dense falling locks.
      const shelter=.72+.22*Math.sin(7*g.u+g.side+2.7*this.phase);
      const flow=wind*shelter-g.wispVelocity.dot(this.windAxis);
      const stiffness=245+65*g.u;
      const lever=rest[PIN-3];
      const force=normal.copy(this.windAxis).multiplyScalar(1.65*flow*Math.abs(flow));
      force.x-=angularAcceleration*lever.z;
      force.y+=.18*Math.abs(wind)*Math.sin(3*this.phase+9*g.u);
      force.z+=angularAcceleration*lever.x;
      force.addScaledVector(g.wisp,-stiffness).addScaledVector(g.wispVelocity,-13);
      g.wispVelocity.addScaledVector(force,dt);
      g.wisp.addScaledVector(g.wispVelocity,dt).clampLength(0,.025);
      for(let j=PIN+1;j<=STEPS;j++){
        const t=(j-PIN)/(STEPS-PIN), point=p[j];
        velocity.subVectors(point,previous[j]).multiplyScalar(.95);
        previous[j].copy(point);
        const gust=1+.20*Math.sin(this.phase*2.3+point.y*17)+.11*Math.sin(this.phase*4.4+point.z*33);
        const air=wind*gust-velocity.dot(this.windAxis)/dt;
        const drag=(1.4-.38*t)*air*Math.abs(air);
        const restoring=115-71*t;
        // The authored hanging curve is the equilibrium under gravity. Rotate
        // its balancing elastic force with the hanging span, then add world gravity.
        // This gives pendulum restoring torque without sagging a settled groom twice.
        b.subVectors(rest[j],rest[PIN]).normalize();
        c.subVectors(point,p[PIN]).normalize();
        gravityFrame.setFromUnitVectors(b,c);
        normal.set(0,9.81,0).applyQuaternion(gravityFrame).add(this.gravity).addScaledVector(this.windAxis,drag);
        point.add(velocity);
        point.x+=dt*dt*(normal.x+restoring*(rest[j].x-point.x)
          -angularAcceleration*point.z+angularVelocity**2*point.x);
        point.y+=dt*dt*(normal.y+restoring*(rest[j].y-point.y));
        point.z+=dt*dt*(normal.z+restoring*(rest[j].z-point.z)+angularAcceleration*point.x+angularVelocity**2*point.z);
      }
      // Inextensible links, a compliant bend towards the combed rest curvature,
      // and unilateral body contact. The pin and all upstream samples are kinematic.
      for(let pass=0;pass<7;pass++)for(let j=PIN+1;j<=STEPS;j++){
        const prev=p[j-1],point=p[j];
        if(pass<5&&j>PIN+1){
          segment.copy(rest[j]).add(rest[j-2]).addScaledVector(rest[j-1],-2);
          segment.addScaledVector(prev,2).sub(p[j-2]).sub(point);
          const weight=.50/(j===PIN+2?5:6);
          point.addScaledVector(segment,weight);
          prev.addScaledVector(segment,-2*weight);
          if(j>PIN+2)p[j-2].addScaledVector(segment,weight);
        }
        segment.subVectors(point,prev);
        const length=segment.length();
        if(length>1e-8){
          segment.multiplyScalar((length-g.lengths[j])/length);
          const weight=j===PIN+1||pass===6?1:.65;
          point.addScaledVector(segment,-weight);
          prev.addScaledVector(segment,1-weight);
        }
        this.collider.limit(point);
      }
      // The bend projection at j also moves j-1 and j-2. Resolve their
      // final positions once more before exposing the completed substep.
      for(let j=PIN+1;j<=STEPS;j++){
        const point=p[j],prev=p[j-1],length=g.lengths[j];
        this.collider.limit(point);
        const horizontal=(point.x-prev.x)**2+(point.z-prev.z)**2;
        if(horizontal<length*length && point.distanceToSquared(prev)>length*length*1.002){
          point.y=prev.y+Math.sign(point.y-prev.y)*Math.sqrt(length*length-horizontal);
          this.collider.limit(point);
        }
      }
    }
  }
}
