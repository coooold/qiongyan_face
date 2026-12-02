import * as THREE from './three.module.js';
import {HairGroom, GUIDE_INTERVALS, PIN, STEPS} from './HairGroom.js';

const {lerp,clamp,smoothstep}=THREE.MathUtils;
const rows=64;

function seededRandom() {
  let seed=17821;
  return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
}

// Render strands share the sparse physical guides. Store their interpolation
// weights once; neither subdivision level nor render-UV duplicates enter the bind.
function buildCards() {
  const vertices=[],uv=[],photoUv=[],color=[],indices=[],random=seededRandom();
  function strip(columns,segments,point) {
    const first=vertices.length;
    for(let j=0;j<=segments;j++)for(let i=0;i<=columns;i++){
      const v=point(i/columns,j/segments);
      const gu=clamp(v.u,0,1)*GUIDE_INTERVALS, gv=clamp(v.t,0,1)*STEPS;
      const column=Math.min(GUIDE_INTERVALS-1,Math.floor(gu));
      v.guide=(v.side>0?GUIDE_INTERVALS+1:0)+column;
      v.w=gu-column; v.row=Math.min(STEPS-1,Math.floor(gv)); v.h=gv-v.row;
      const id=vertices.length, stride=columns+1;
      v.before=j?id-stride:id; v.after=j<segments?id+stride:id;
      vertices.push(v);
      uv.push(v.texU,1-v.t);
      photoUv.push(((v.side>0?1:0)+clamp(v.u,.0004,.9996))*.5,1-v.t);
      color.push(v.tint,v.tint,v.tint);
      if(i&&j){
        const d=vertices.length-1,b=d-columns-1;
        indices.push(b-1,d-1,b,b,d-1,d);
      }
    }
  }
  for(const side of [-1,1]){
    // Continuous underlayer closes the silhouette between parted locks.
    strip(192,rows,(u,t)=>{
      const flow=u+.005*Math.sin(9*t+31*u)*Math.sin(Math.PI*u)*t;
      const groove=(.00048*Math.sin(136*flow)+.00025*Math.sin(277*flow+2))*Math.sin(Math.PI*t);
      return {side,u:flow,t,texU:u,lift:groove,dx:0,dy:0,dz:0,tint:.84};
    });
    // Fold the front edge back under the hanging lengths and toward the
    // nape. This gives the free curtain thickness when viewed from the front.
    strip(50,32,(v,h)=>{
      const t=lerp(PIN/STEPS,1,h),turn=Math.PI*v;
      const thickness=smoothstep(h,0,.22);
      return {side,u:0,t,texU:.16*v,lift:0,tint:1-.3*v,
        dx:side*thickness*(-.014*v+.002*Math.sin(turn)),
        dy:thickness*(.003*v+.003*Math.sin(turn)),dz:thickness*(.001*Math.sin(turn)+.003*v)};
    });
    // Overlapping surface locks lift away from the base toward their ends.
    for(let k=0;k<78;k++){
      const center=(k+.5)/78,phase=random()*Math.PI*2,shade=.80+.38*random();
      const finish=.945+.055*random(),wid=.006+.005*random();
      const start=.015+.10*random();
      strip(4,44,(w,h)=>{
        const t=lerp(start,finish,h);
        const spread=smoothstep(h,0,.16)*(1-.91*smoothstep(h,.80,1));
        const u=clamp(center+(w-.5)*2*wid*spread+.004*Math.sin(7*t+phase)*Math.sin(Math.PI*h),.0005,.9995);
        const lift=(.0005+.002*Math.sin(Math.PI*w)) * Math.sin(Math.PI*h);
        return {side,u,t,texU:center+(w-.5)*wid*2,dx:0,dy:0,dz:0,lift,tint:shade};
      });
    }
    // Loose tapered fibers break the hairline, edge and hem. A small group
    // leaves the temple before the tuck and falls in front of the ear.
    for(let k=0;k<150;k++){
      const temple=k<26, edge=k<77;
      const u=edge?.026*random():random();
      const start=temple?.18+.08*random():random()*.49;
      const finish=temple?.31+.07*random():Math.min(1,start+.20+.66*random());
      const width=(temple?.00021:.00009)+.00023*random(),phase=random()*6.28;
      const loose=.001+.0045*random(),drop=temple?.018+.038*random():.005*random();
      const shade=.68+.52*random();
      strip(1,24,(w,h)=>{
        const t=lerp(start,finish,h),swell=Math.sin(Math.PI*h),tip=h*h;
        const offset=width*(w-.5)*Math.max(.05,1-h);
        return {side,u,t,texU:clamp(u+.04*(w-.5),0,1),tint:shade,
          lift:loose*(swell+.33*tip), dx:side*(offset+.0009*Math.sin(6*h+phase)*swell+(temple?.007:0)*tip),
          dy:-drop*tip+offset,dz:(edge?.0035:0)*swell+(temple?.016:0)*tip+offset,
          softness:temple?.21*tip:0};
      });
    }
  }
  const geometry=new THREE.BufferGeometry();
  const position=new THREE.BufferAttribute(new Float32Array(vertices.length*3),3);
  geometry.setAttribute('position',position.setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute('fiberTangent',new THREE.BufferAttribute(new Float32Array(vertices.length*3),3).setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));
  geometry.setAttribute('uv1',new THREE.Float32BufferAttribute(photoUv,2));
  geometry.setAttribute('color',new THREE.Float32BufferAttribute(color,3));
  geometry.setIndex(indices);
  return {vertices,geometry};
}

const point=new THREE.Vector3(), other=new THREE.Vector3(), radial=new THREE.Vector3();
function curve(points,row,h,target) {
  // Cubic Hermite interpolation with centered finite-difference tangents.
  const a=points[Math.max(row-1,0)], b=points[row], c=points[row+1], d=points[Math.min(STEPS,row+2)];
  const h2=h*h, h3=h2*h;
  return target.copy(b).multiplyScalar(1-2.5*h2+1.5*h3)
    .addScaledVector(c,.5*h+2*h2-1.5*h3).addScaledVector(a,-.5*h+h2-.5*h3)
    .addScaledVector(d,-.5*h2+.5*h3);
}

export class HairSystem {
  constructor(model,neutral,centerX,atlas,photo,offsets) {
    this.groom=new HairGroom(model,neutral,centerX,offsets);
    this.centerX=centerX;
    const {vertices,geometry}=buildCards();
    this.vertices=vertices;
    this.base=new Float32Array(vertices.length*3);
    const material=new THREE.MeshPhysicalMaterial({map:atlas,vertexColors:true,
      roughness:.53,metalness:0,ior:1.47,specularIntensity:.18,anisotropy:.76,
      anisotropyRotation:Math.PI/2,side:THREE.DoubleSide,alphaTest:.48,alphaToCoverage:true});
    material.onBeforeCompile=shader=>{
      shader.vertexShader='attribute vec3 fiberTangent; varying vec3 vFiber;\n'+shader.vertexShader;
      shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>',
        '#include <begin_vertex>\n vFiber = mat3(modelViewMatrix) * fiberTangent;');
      shader.fragmentShader='varying vec3 vFiber;\n'+shader.fragmentShader;
      // Shifted longitudinal reflection lobes share the scene's real light colors.
      shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`
        vec3 T = normalize(vFiber);
        vec3 V = geometryViewDir;
        for(int k=0; k<NUM_DIR_LIGHTS; ++k){
          vec3 L = directionalLights[k].direction;
          vec3 H = normalize(L+V);
          float th = dot(T,H);
          float lobe = exp(-27.0*(th-.10)*(th-.10));
          float glint = exp(-96.0*(th+.16)*(th+.16));
          float wrap = smoothstep(-.15,.65,dot(normal,L));
          float fiberValue = clamp(diffuseColor.r*17.0,.18,1.0);
          outgoingLight += directionalLights[k].color * wrap * fiberValue *
            (vec3(.032,.033,.038)*lobe + vec3(.017,.011,.009)*glint);
        }
        #include <opaque_fragment>`);
    };
    photo.channel=1;
    this.referenceMaterial=new THREE.MeshBasicMaterial({map:photo,side:THREE.DoubleSide,
      toneMapped:false,alphaTest:.48,alphaToCoverage:true});
    this.studioMaterial=material;
    this.mesh=new THREE.Mesh(geometry,this.referenceMaterial);
    this.mesh.name='GNM_CenterPart_Groom';this.mesh.userData.headAccessory=true;
    this.mesh.frustumCulled=false;
    this.deltas=this.groom.guides.map(()=>Array.from({length:STEPS+1},()=>new THREE.Vector3()));
    this.turnTime=Infinity; this.yaw=0;
  }

  fit(positions,length) {
    this.groom.fit(positions,length);
    const guides=this.groom.guides;
    for(let i=0;i<this.vertices.length;i++){
      const v=this.vertices[i];
      curve(guides[v.guide].rest,v.row,v.h,point);
      curve(guides[v.guide+1].rest,v.row,v.h,other);
      point.lerp(other,v.w);
      radial.set(point.x-this.centerX,Math.max(0,point.y-.309),point.z-.031).normalize();
      point.addScaledVector(radial,v.lift);
      point.x+=v.dx; point.y+=v.dy; point.z+=v.dz;
      if(v.row>PIN)this.groom.collider.limit(point);
      point.toArray(this.base,i*3);
    }
    this.writeSurface();
  }

  writeSurface() {
    const geometry=this.mesh.geometry, attribute=geometry.attributes.position;
    attribute.array.set(this.base);
    this.groom.guides.forEach((g,i)=>{
      for(let j=PIN+1;j<=STEPS;j++)this.deltas[i][j].subVectors(g.position[j],g.rest[j]);
    });
    for(let i=0;i<this.vertices.length;i++){
      const {guide,w,row,h,softness}=this.vertices[i];
      if(row<PIN&&!softness)continue;
      const left=this.deltas[guide],right=this.deltas[guide+1];
      point.copy(left[row]).lerp(left[row+1],h);
      other.copy(right[row]).lerp(right[row+1],h);
      point.lerp(other,w);
      if(softness)point.addScaledVector(left[STEPS-3],softness);
      attribute.array[3*i]+=point.x; attribute.array[3*i+1]+=point.y; attribute.array[3*i+2]+=point.z;
    }
    attribute.needsUpdate=true;
    const tangents=geometry.attributes.fiberTangent;
    for(let i=0;i<this.vertices.length;i++){
      const {before,after}=this.vertices[i];
      point.fromArray(attribute.array,after*3).sub(other.fromArray(attribute.array,before*3)).normalize();
      point.toArray(tangents.array,3*i);
    }
    tangents.needsUpdate=true;
    geometry.computeVertexNormals();
  }

  reset() {
    this.turnTime=Infinity; this.yaw=0;
    this.groom.reset(); this.writeSurface();
  }

  turn() { this.turnTime=0; }

  update(dt,wind) {
    // A head-local turntable preview. Analytical derivatives supply tangential
    // and centrifugal acceleration; orbiting the inspection camera exerts no force.
    let velocity=0,acceleration=0;
    this.turnTime+=dt;
    if(this.turnTime<1.4){
      const rate=2*Math.PI/1.4,t=this.turnTime*rate;
      this.yaw=.29*(1-Math.cos(t))**2;
      velocity=.58*rate*(1-Math.cos(t))*Math.sin(t);
      acceleration=.58*rate*rate*(Math.sin(t)**2+(1-Math.cos(t))*Math.cos(t));
    }else this.yaw=0;
    if(!this.groom.update(dt,wind,acceleration,velocity))return false;
    this.writeSurface(); return true;
  }
}
