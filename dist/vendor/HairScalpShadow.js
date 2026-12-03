import * as THREE from './three.module.js';
import {densityIntegralGLSL} from './HairDensity.js';

// A read-only receiver using the same skin vertices as the selected display
// subdivision. Only its shadow opacity is composited into the portrait.
export class HairScalpShadow extends THREE.Mesh {
  constructor(density,roots){
    const material=new THREE.MeshStandardMaterial({transparent:true,depthWrite:false,
      polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1});
    super(new THREE.BufferGeometry(),material);
    this.name='GNM_Groom_Scalp_Shadow';
    this.renderOrder=-1;
    this.frustumCulled=false;
    this.density=density;
    this.roots=roots;
    this.viewToGroom=new THREE.Matrix4();
    this.onBeforeRender=(renderer,scene,camera)=>{
      this.viewToGroom.multiplyMatrices(camera.matrixWorldInverse,this.matrixWorld).invert();
    };
    material.onBeforeCompile=shader=>{
      Object.assign(shader.uniforms,{
        hairDensity:{value:density.texture},densityOrigin:{value:density.origin},densityCell:density.cellUniform,
        densitySize:{value:density.size},viewToGroom:{value:this.viewToGroom},
        rootDensity:{value:roots.texture},rootOrigin:{value:roots.origin},rootCell:roots.cellUniform,rootSize:{value:roots.size}
      });
      shader.vertexShader='varying vec3 scalpPosition;\n'+shader.vertexShader.replace('#include <begin_vertex>',
        '#include <begin_vertex>\n scalpPosition=position;');
      shader.fragmentShader='uniform highp sampler3D hairDensity,rootDensity; uniform vec3 densitySize,densityOrigin,rootSize,rootOrigin; uniform float densityCell,rootCell; uniform mat4 viewToGroom; varying vec3 scalpPosition;\n'+shader.fragmentShader;
      shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`
        vec3 coord=(scalpPosition-densityOrigin)/(densityCell*densitySize);
        vec3 rootCoord=(scalpPosition-rootOrigin)/(rootCell*rootSize);
        float blocked=0.0, energy=.65;
        #if NUM_DIR_LIGHTS > 0
        for(int i=0;i<NUM_DIR_LIGHTS;i++){
          vec3 L=directionalLights[i].direction;
          float weight=max(0.0,dot(normal,L))*dot(directionalLights[i].color,vec3(.2126,.7152,.0722));
          vec3 direction=normalize(mat3(viewToGroom)*L)/densitySize;
          float opticalDepth=${densityIntegralGLSL()};
          vec3 rootDirection=normalize(mat3(viewToGroom)*L)/rootSize;
          float rootDepth=${densityIntegralGLSL('rootDensity','rootCoord','rootDirection')};
          blocked+=weight*(1.0-exp(-1.30*opticalDepth-2.4*rootDepth));
          energy+=weight;
        }
        #endif
        // Sample the visible hemisphere in groom space for the soft contact
        // penumbra underneath the overhanging bank, even in diffuse lighting.
        vec3 N=normalize(mat3(viewToGroom)*normal);
        vec3 axis=abs(N.y)<.85?vec3(0,1,0):vec3(1,0,0);
        vec3 U=normalize(cross(N,axis)), W=cross(N,U);
        float ambientBlock=0.0;
        for(int i=0;i<4;i++){
          vec3 tangent=i==0?U:(i==1?-U:(i==2?W:-W));
          vec3 direction=(.48*N+.8773*tangent)/densitySize;
          float path=${densityIntegralGLSL()};
          ambientBlock+=.25*(1.0-exp(-2.4*path));
        }
        // Resolve the contact core on the skin and just above it. The short
        // normal ray catches the underside of a raised lock before its penumbra.
        float nearMass=.55*texture(hairDensity,coord+.35*N/densitySize).r
          +.45*texture(hairDensity,coord+1.15*N/densitySize).r;
        float contact=1.0-exp(-3.8*texture(rootDensity,rootCoord).r-2.1*nearMass);
        float scalpWeight=smoothstep(.277,.300,scalpPosition.y);
        diffuseColor.a=scalpWeight*min(.86,.48*ambientBlock+.36*contact+.58*blocked/energy);
        outgoingLight=vec3(0.0);
        #include <opaque_fragment>`);
    };
  }

  fit(skin){
    if(!skin)return;
    const {position,normal}=skin.attributes;
    if(this.source===skin&&this.positionVersion===position.version&&this.normalVersion===normal.version)return;
    // Cache the subset for this topology. Copy positions and normals on refit
    // so disposing the accessory can never free a live head buffer.
    if(skin!==this.source){
      const source=skin.attributes.position, ids=new Map(),index=[];
      const group=skin.groups.find(g=>g.materialIndex===0);
      if(!group)return;
      const triangles=skin.index.array;
      for(let i=group.start;i<group.start+group.count;i+=3){
        const a=triangles[i],b=triangles[i+1],c=triangles[i+2];
        if(Math.max(source.getY(a),source.getY(b),source.getY(c))<.277)continue;
        for(const id of [a,b,c]){
          if(!ids.has(id))ids.set(id,ids.size);
          index.push(ids.get(id));
        }
      }
      this.geometry.dispose();
      this.geometry=new THREE.BufferGeometry();
      this.ids=Uint32Array.from(ids.keys());
      for(const key of ['position','normal'])this.geometry.setAttribute(key,
        new THREE.BufferAttribute(new Float32Array(ids.size*3),3).setUsage(THREE.DynamicDrawUsage));
      this.geometry.setIndex(index);
      this.alpha=new Float32Array(ids.size);
      this.source=skin;
    }
    for(const key of ['position','normal']){
      const attribute=this.geometry.attributes[key],from=skin.attributes[key].array,out=attribute.array;
      for(let i=0;i<this.ids.length;i++){
        const k=this.ids[i]*3,j=i*3;
        out[j]=from[k];out[j+1]=from[k+1];out[j+2]=from[k+2];
      }
      attribute.needsUpdate=true;
    }
    this.positionVersion=position.version;this.normalVersion=normal.version;
  }

  softwareAlpha(lights){
    const m=new THREE.Matrix4().copy(this.matrixWorld).invert();
    const local=lights.map(l=>({
      dir:new THREE.Vector3(l.x,l.y,l.z).transformDirection(m),
      weight:l.intensity*(.2126*l.r+.7152*l.g+.0722*l.b)
    }));
    const p=this.geometry.attributes.position.array,n=this.geometry.attributes.normal.array;
    const d=this.density,roots=this.roots;
    const N=new THREE.Vector3(),U=new THREE.Vector3(),W=new THREE.Vector3(),axis=new THREE.Vector3();
    for(let i=0;i<this.ids.length;i++){
      const k=i*3,x=(p[k]-d.origin.x)/d.cell-.5,y=(p[k+1]-d.origin.y)/d.cell-.5,z=(p[k+2]-d.origin.z)/d.cell-.5;
      const rx=(p[k]-roots.origin.x)/roots.cell-.5,ry=(p[k+1]-roots.origin.y)/roots.cell-.5,rz=(p[k+2]-roots.origin.z)/roots.cell-.5;
      let blocked=0,energy=.65;
      for(const {dir,weight} of local){
        const w=weight*Math.max(0,n[k]*dir.x+n[k+1]*dir.y+n[k+2]*dir.z);
        if(w===0)continue;
        const optical=d.opticalDepth(x,y,z,dir.x,dir.y,dir.z),fine=roots.opticalDepth(rx,ry,rz,dir.x,dir.y,dir.z);
        blocked+=w*(1-Math.exp(-1.30*optical-2.4*fine));energy+=w;
      }
      N.fromArray(n,k).normalize();
      const nearMass=.55*d.sample(x+.35*N.x,y+.35*N.y,z+.35*N.z)
        +.45*d.sample(x+1.15*N.x,y+1.15*N.y,z+1.15*N.z);
      const contact=1-Math.exp(-3.8*roots.sample(rx,ry,rz)-2.1*nearMass);
      if(Math.abs(N.y)<.85)axis.set(0,1,0);else axis.set(1,0,0);
      U.crossVectors(N,axis).normalize();W.crossVectors(N,U);
      let ambientBlock=0;
      for(let j=0;j<4;j++){
        const t=j<2?U:W,sign=j%2?-.8773:.8773;
        const path=d.opticalDepth(x,y,z,.48*N.x+sign*t.x,.48*N.y+sign*t.y,.48*N.z+sign*t.z);
        ambientBlock+=.25*(1-Math.exp(-2.4*path));
      }
      const scalpWeight=THREE.MathUtils.smoothstep(p[k+1],.277,.300);
      this.alpha[i]=scalpWeight*Math.min(.86,.48*ambientBlock+.36*contact+.58*blocked/energy);
    }
    return this.alpha;
  }
}
