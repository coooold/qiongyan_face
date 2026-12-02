import * as THREE from './three.module.js';

// Dark eumelanin-rich fibers. Reflection at the cuticle is nearly neutral;
// the longer paths inside the cortex contribute wavelength-dependent radiance.
const pigment=[.0093,.0083,.0093], internal=[.0081,.0074,.0087], transmission=[.0234,.0216,.0234];
const glsl=v=>'vec3('+v.join(',')+')';

// Approximate the reference photographs with a portrait rig. Lights
// are specified in camera space only for that preset. Values are common to
// every view. In scene presets we evaluate the live Three.js lights instead.
// Positions in meters relative to the cranium. Radiance is linear RGB at that origin.
const portraitOrigin=new THREE.Vector3(0,.309,.031);
const portraitLamps=[
  {position:[0.00113,0.16814,-0.73262],radiance:[1.93450,1.89938,1.62077]},
  {position:[1.72714,0.96735,0.45724],radiance:[0.36503,0.34346,0.38808]},
  {position:[0.15254,0.17786,-0.02994],radiance:[0.68073,0.68681,0.79860]},
  {position:[0.06107,0.07116,0.31281],radiance:[0.07540,0.07540,0.07540]}
];
const portraitAmbient=1.11882;

function evaluateLamp(direction,intensity){
  return `{
        vec3 L=${direction}, flux=${intensity}, H=L+V;
        H*=inversesqrt(max(dot(H,H),1e-10));
        float nh=dot(normal,H), nl=dot(normal,L), th=dot(T,H);
        float wrap=clamp(.28+.72*nl,0.0,1.0);
        float tl=dot(T,L);
        float cortex=sqrt(max(0.0,1.0-tl*tl));
        float rootLight=.52+.48*smoothstep(.006,.14,t);
        float mask=rootLight*smoothstep(-.20,.76,nh)*clamp(.25+.75*nl,0.0,1.0);
        float tilt=.073+.055*clump+.024*fiber;
        // Schlick approximation for the air/cuticle interface (IOR ~1.55).
        float fresnel=.046+.954*pow(1.0-clamp(dot(L,H),0.0,1.0),5.0);
        float longitudinal=th-tilt*nh;
        float broad=exp(-(18.0+12.0*clump)*longitudinal*longitudinal);
        // A smoother subset of cuticles makes narrow glints inside a lock.
        // Integrate the local angular footprint to suppress subpixel shimmer.
        float slope=.074*sin(6.28318*(s*92.0+.32*sin(31.0*s+5.0*t)))+.025*fiber;
        float offset=longitudinal-slope*nh;
        float variance=0.002741+pow(fwidth(offset),2.0)/12.0;
        float narrow=sqrt(.0035/variance)*exp(-.5*offset*offset/variance);
        float R=fresnel*(.43*broad+2.22*narrow);
        float internalOffset=th+.18*nh;
        float TRT=exp(-48.0*internalOffset*internalOffset);
        // Light entering the back of a packed lock crosses its bulk. A
        // silhouette fiber presents a shorter chord to the same source.
        float chord=max(0.0,-nl);
        float through=exp(-1.8*chord*chord*(.22+.78*clamp(vDepth*3500.0,0.0,1.0)));
        float TT=pow(max(0.0,-dot(L,V)),3.0)*cortex*through;
        vec3 scatter=absorption*wrap*(.28+.72*cortex)
          + mask*(mix(.96,1.48,clump)*R+dye*${glsl(internal)}*TRT)
          + ${glsl(transmission)}*TT*(1.0-wrap);
        float visibility=exp(-150.0*vDepth/(.22+abs(nl)));
        outgoingLight+=flux*scatter*visibility;
      }`;
}

export function hairMaterial(portrait,filament){
  const mat=new THREE.MeshStandardMaterial({vertexColors:true,side:THREE.DoubleSide,roughness:.56,
    transparent:filament,depthWrite:!filament});
  mat.forceSinglePass=true;
  mat.userData.portraitLighting=portrait;
  if(filament){
    mat.defines.HAIR_FILAMENT=1;
    mat.userData.viewportHeight={value:1};
  }
  mat.onBeforeCompile=shader=>{
    shader.uniforms.portraitLighting=portrait;
    shader.vertexShader='varying vec3 portraitPosition; attribute vec3 fiberTangent; attribute float fiberDepth; varying vec3 vFiber; varying vec2 vComb; varying float vDepth;\n'+shader.vertexShader;
    shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>',
      '#include <begin_vertex>\n portraitPosition=mat3(modelViewMatrix)*(position-vec3(0.,.309,.031)); vFiber=mat3(modelViewMatrix)*fiberTangent; vComb=vec2(uv.x,1.0-uv.y); vDepth=fiberDepth;');
    if(filament){
      shader.uniforms.fiberViewportHeight=mat.userData.viewportHeight;
      shader.vertexShader='uniform float fiberViewportHeight; attribute float fiberRadius; varying vec2 vFiberFootprint;\n'+shader.vertexShader;
      shader.vertexShader=shader.vertexShader.replace('#include <project_vertex>',`#include <project_vertex>
        float pixelsPerMetre=.5*fiberViewportHeight*projectionMatrix[1][1]/gl_Position.w;
        float radiusPx=abs(fiberRadius)*pixelsPerMetre;
        vec2 axis=vec2(-vFiber.y,vFiber.x);
        axis/=max(length(axis),1e-6);
        // Cover every hardware MSAA sample in pixels evaluated by the box
        // filter. Otherwise raster coverage attenuates the same edge twice.
        float edgePx=sign(fiberRadius)*(radiusPx+1.25);
        gl_Position.xy+=axis*(edgePx/pixelsPerMetre)*vec2(projectionMatrix[0][0],projectionMatrix[1][1]);
        vFiberFootprint=vec2(edgePx,radiusPx);`);
      shader.fragmentShader='varying vec2 vFiberFootprint;\n'+shader.fragmentShader;
    }
    shader.fragmentShader='varying vec3 portraitPosition; uniform bool portraitLighting; varying vec3 vFiber; varying vec2 vComb; varying float vDepth;\n'+shader.fragmentShader;
    shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`
      vec3 T=normalize(vFiber), V=geometryViewDir;
      #ifdef HAIR_FILAMENT
        normal=normalize(V-T*dot(V,T)+.00001*normal);
        diffuseColor.a=clamp(min(2.0*vFiberFootprint.y,vFiberFootprint.y+.5-abs(vFiberFootprint.x)),0.0,1.0);
      #endif
      float s=vComb.x, t=vComb.y;
      float phase=6.28318*(s*360.0+.65*sin(s*39.0+7.0*t)+.30*sin(s*117.0-9.0*t));
      float fiber=sin(phase)*exp(-.20*pow(fwidth(phase),2.0));
      float clump=.5+.5*sin(6.28318*(s*53.0+.36*sin(s*29.0+t*5.0)));
      float dye=vColor.r*(.66+.47*clump+.17*fiber);
      // Exposed outer fibers lose more pigment towards their older ends.
      float tipLightening=1.0+(.39+.76*clump)*smoothstep(.46,.95,t);
      vec3 absorption=${glsl(pigment)}*dye*tipLightening;
      float skyVisibility=exp(-200.0*vDepth);
      outgoingLight=skyVisibility*absorption*reflectedLight.indirectDiffuse/max(diffuseColor.rgb,vec3(.01));
      if(portraitLighting){
        outgoingLight=skyVisibility*absorption*${portraitAmbient};
        ${portraitLamps.map(({position,radiance})=>`{
          vec3 toLamp=${glsl(position)}-portraitPosition;
          float range2=max(dot(toLamp,toLamp),.0001);
          ${evaluateLamp('toLamp*inversesqrt(range2)',glsl(radiance.map(c=>c*position.reduce((r,v)=>r+v*v,0)))+'/range2')}
        }`).join('\n')}
      }else{
        #if NUM_DIR_LIGHTS > 0
          for(int i=0;i<NUM_DIR_LIGHTS;++i){
            ${evaluateLamp('directionalLights[i].direction','directionalLights[i].color')}
          }
        #endif
      }
      #include <opaque_fragment>`);
  };
  // Canvas uses the same lobe parameters and actual light half-vectors. It
  // interpolates vertex radiance in its existing depth-buffered rasterizer.
  mat.userData.softwareColors=softwareColors;
  return mat;
}

// Canvas uses the same screen-space cylinder diameter and one-pixel box
// filter as WebGL. Return signed edge distances for coverage interpolation.
export function prepareSoftwareFibers(pairs,mesh,camera,mvp,screen,normals,width,height,eye){
  const g=mesh.geometry, radii=g.attributes.fiberRadius.array, tangents=g.attributes.fiberTangent.array;
  const edges=mesh.userData.softwareEdges??=new Float32Array(radii.length);
  const scale=.5*height*camera.projectionMatrix.elements[5],m=mvp.elements,world=mesh.matrixWorld.elements;
  for(const i of pairs){
    const j=i*3,k=i*4,tx=tangents[j],ty=tangents[j+1],tz=tangents[j+2];
    const dx=(m[0]*tx+m[4]*ty+m[8]*tz)*width,dy=-(m[1]*tx+m[5]*ty+m[9]*tz)*height;
    const extent=Math.abs(radii[i])*scale*screen[k+3]+.5,offset=extent/Math.max(1e-8,Math.hypot(dx,dy));
    screen[k]-=dy*offset;screen[k+1]+=dx*offset;
    screen[k+4]+=dy*offset;screen[k+5]-=dx*offset;
    edges[i]=-extent;edges[i+1]=extent;
    const x=world[0]*tx+world[4]*ty+world[8]*tz,y=world[1]*tx+world[5]*ty+world[9]*tz,z=world[2]*tx+world[6]*ty+world[10]*tz;
    const dot=x*eye.x+y*eye.y+z*eye.z;
    const nx=eye.x-dot*x,ny=eye.y-dot*y,nz=eye.z-dot*z,inv=1/Math.max(1e-6,Math.hypot(nx,ny,nz));
    normals[j]=normals[j+3]=nx*inv;normals[j+1]=normals[j+4]=ny*inv;normals[j+2]=normals[j+5]=nz*inv;
  }
  return edges;
}

function softwareColors(mesh,worldNormals,frame,camera){
  const geometry=mesh.geometry, tangent=geometry.attributes.fiberTangent.array;
  const tint=geometry.attributes.color.array,uv=geometry.attributes.uv.array,m=mesh.matrixWorld.elements;
  const depth=geometry.attributes.fiberDepth.array;
  const out=mesh.userData.fiberRadiance??=new Float32Array(tangent.length);
  const {eye}=frame;
  let {ambient,hemi,lights}=frame;
  const portrait=mesh.material[0].userData.portraitLighting.value;
  if(portrait){
    ambient=[portraitAmbient,portraitAmbient,portraitAmbient];
    hemi=[];
    const origin=portraitOrigin.clone().applyMatrix4(mesh.matrixWorld);
    const rotation=new THREE.Matrix3().setFromMatrix4(camera.matrixWorld);
    lights=portraitLamps.map(({position,radiance})=>{
      const light=new THREE.Vector3(...position);
      const distanceSquared=light.lengthSq();
      light.applyMatrix3(rotation).add(origin);
      return {x:light.x,y:light.y,z:light.z,r:radiance[0],g:radiance[1],b:radiance[2],intensity:.43*distanceSquared};
    });
  }
  const positions=geometry.attributes.position.array;
  for(let k=0;k<tangent.length;k+=3){
    const x=tangent[k],y=tangent[k+1],z=tangent[k+2];
    const tx=m[0]*x+m[4]*y+m[8]*z, ty=m[1]*x+m[5]*y+m[9]*z,tz=m[2]*x+m[6]*y+m[10]*z;
    let nx=worldNormals[k],ny=worldNormals[k+1],nz=worldNormals[k+2];
    if(nx*eye.x+ny*eye.y+nz*eye.z<0){nx=-nx;ny=-ny;nz=-nz;}
    const j=k/3*2,s=uv[j],t=1-uv[j+1];
    const clump=.5+.5*Math.sin(2*Math.PI*(s*53+.36*Math.sin(s*29+t*5)));
    const dye=tint[k]*(.66+.47*clump),rootLight=.52+.48*THREE.MathUtils.smoothstep(t,.006,.14);
    const albedo=dye*(1+(.39+.76*clump)*THREE.MathUtils.smoothstep(t,.46,.95));
    let r=ambient[0]*pigment[0]*albedo,g=ambient[1]*pigment[1]*albedo,b=ambient[2]*pigment[2]*albedo;
    for(const h of hemi){
      const w=(nx*h.x+ny*h.y+nz*h.z+1)*.5;
      r+=pigment[0]*albedo*h.intensity*(h.ground.r+(h.sky.r-h.ground.r)*w);
      g+=pigment[1]*albedo*h.intensity*(h.ground.g+(h.sky.g-h.ground.g)*w);
      b+=pigment[2]*albedo*h.intensity*(h.ground.b+(h.sky.b-h.ground.b)*w);
    }
    const skyVisibility=Math.exp(-200*depth[k/3]);
    r*=skyVisibility;g*=skyVisibility;b*=skyVisibility;
    for(const l of lights){
      let lx=l.x,ly=l.y,lz=l.z,hx=l.hx,hy=l.hy,hz=l.hz,intensity=l.intensity;
      if(portrait){
        const px=positions[k],py=positions[k+1],pz=positions[k+2];
        lx-=m[0]*px+m[4]*py+m[8]*pz+m[12];
        ly-=m[1]*px+m[5]*py+m[9]*pz+m[13];
        lz-=m[2]*px+m[6]*py+m[10]*pz+m[14];
        const r2=Math.max(.0001,lx*lx+ly*ly+lz*lz),inv=1/Math.sqrt(r2);
        lx*=inv;ly*=inv;lz*=inv;intensity/=r2;
        hx=lx+eye.x;hy=ly+eye.y;hz=lz+eye.z;
        const invH=1/Math.max(1e-8,Math.sqrt(hx*hx+hy*hy+hz*hz));
        hx*=invH;hy*=invH;hz*=invH;
      }
      const nh=nx*hx+ny*hy+nz*hz,nl=nx*lx+ny*ly+nz*lz,th=tx*hx+ty*hy+tz*hz;
      const wrap=Math.max(0,.28+.72*nl),cortex=Math.sqrt(Math.max(0,1-(tx*lx+ty*ly+tz*lz)**2));
      const mask=rootLight*THREE.MathUtils.smoothstep(nh,-.2,.76)*Math.max(0,.25+.75*nl);
      const tilt=.073+.055*clump;
      const fresnel=.046+.954*(1-Math.min(1,Math.max(0,lx*hx+ly*hy+lz*hz)))**5;
      const longitudinal=th-tilt*nh;
      const broad=Math.exp(-(18+12*clump)*longitudinal*longitudinal);
      const slope=.074*Math.sin(2*Math.PI*(s*92+.32*Math.sin(31*s+5*t)));
      const narrow=1.13001*Math.exp(-.5*(longitudinal-slope*nh)**2/0.002741);
      const R=(.96+.52*clump)*fresnel*(.43*broad+2.22*narrow),TRT=dye*Math.exp(-48*(th+.18*nh)**2);
      const chord=Math.max(0,-nl);
      const through=Math.exp(-1.8*chord*chord*(.22+.78*Math.min(1,depth[k/3]*3500)));
      const TT=through*Math.max(0,-(lx*eye.x+ly*eye.y+lz*eye.z))**3*cortex*(1-wrap);
      const strength=intensity/.43*Math.exp(-150*depth[k/3]/(.22+Math.abs(nl)));
      const base=albedo*wrap*(.28+.72*cortex);
      r+=l.r*strength*(pigment[0]*base+mask*(R+internal[0]*TRT)+transmission[0]*TT);
      g+=l.g*strength*(pigment[1]*base+mask*(R+internal[1]*TRT)+transmission[1]*TT);
      b+=l.b*strength*(pigment[2]*base+mask*(R+internal[2]*TRT)+transmission[2]*TT);
    }
    out[k]=r;out[k+1]=g;out[k+2]=b;
  }
  return out;
}
