import {RegionalSculpt,readSculptValues} from './vendor/RegionalSculpt.js';
import {loadBlinkAppearance} from './vendor/BlinkAppearance.js';
import {IdleMotion,restingIdle} from './vendor/IdleMotion.js';
import {HeadPoseRig,HeadFollowMotion,cameraHeadTarget,HEAD_LIMITS,normalizeHeadPose,pitchLimits} from './vendor/HeadPose.js';
import {mountSculptPanel} from './vendor/RegionalSculptPanel.js';
import {ReferenceExpressions,referenceNames,referenceMorphNames,referenceWeightAt,blinkWeightAt,mixReferenceWeights,referenceStrengthCaps} from './vendor/ReferenceExpressions.js?v=blink-brow-translation';
import * as THREE from './vendor/three.module.js';
import {applyPortraitShadow,blockerDistance,shadowDepthSpan} from './vendor/PortraitShadow.js';
import {shadeSkin} from './vendor/SkinMaterial.js';
import {OrbitControls} from './vendor/OrbitControls.js';
import {parseContainer, GNMHeadModel, fetchWithProgress} from './vendor/GNMModel.js';
import {SubdivisionSurface} from './vendor/SubdivisionSurface.js';
import {EyeAppearance,DEFAULT_EYE_OPTIONS,normalizeEyeOptions,hasProceduralCatchlight,EYE_CATCHLIGHT_GLB_POLICY} from './vendor/EyeAppearance.js?v=catchlights';
import {EyelashGeometry, DEFAULT_EYELASH_SETTINGS, EYELASH_MATERIAL, normalizeEyelashSettings} from './vendor/EyelashGeometry.js?v=approved-blink';
import {SymmetricDeformation} from './vendor/SymmetricDeformation.js?v=blink-bridge';
import {EyeGazeRig,GazeMotion,DEFAULT_GAZE,normalizeGaze,orthographicGaze,coordinatedGaze} from './vendor/EyeGaze.js?v=2026-12-03-head-follow';

// A real GNM mesh is evaluated here. The reference is only shown as an explicit
// comparison overlay; it is never used as a view-facing billboard.
const $ = id => document.getElementById(id);
const views = ['front','left45','left','back','right','right45'];
const names = ['正面','左前','左侧','背面','右侧 · 左侧镜像','右前 · 左前镜像'];
const shapeKeys = ['headWidth','headHeight','jawWidth','chinLength','noseProjection','eyeSize','earSize'];
const state = {
  regionalShape:{},
  shape:Object.fromEntries(shapeKeys.map(k=>[k,0])),
  expression:{smile:0,mouthOpen:0,blink:0},
  headPose:normalizeHeadPose(),headFollowCamera:false,idleEnabled:false,
  referenceWeights:{smileClosed:0,anger:0,pride:0,blink:0},
  eyes:{...DEFAULT_EYE_OPTIONS},
  gaze:{...DEFAULT_GAZE},
  lashes:{...DEFAULT_EYELASH_SETTINGS},
  hairPreview:{enabled:false,length:1,wind:0},
  settings:{exposure:1,roughness:.55,zoom:1},
  material:'skin',light:'side',view:'front',compare:false,rotate:false,quality:1,
};
const STORAGE = 'gnm-bald-reference-studio-v1';
const STORAGE_SCHEMA = 3;
const ARCHIVE_PREFIX = `${STORAGE}:archive:`;
let renderer, scene, camera, controls, model, fit, expressions, mesh, geometry;
let skinMaterials, referenceMaterials, clayMaterial, wires, refTexture, eyeTexture, restPositions, positions;
let skinNormalMap, skinRoughnessMap;
let blinkAppearance;
const restingFiberColor=new THREE.Color(EYELASH_MATERIAL.color);
const closedFiberColor=new THREE.Color(0x55392e);
let surface, coarsePositions, coarseColors, bindDisplacement, blinkCorrective;
let faceSymmetry=null, faceSymmetrySpec=null;
let regionalSculpt,sculptPanel;
let referenceRig,closedSmile,referenceBlinkField,referenceBrowMask,previewStart=null,previewWeight=1,previewBlink=1;
let headAssembly,hairSystem,hairLoading;
let headPoseRig,neckPositions,previewTurn=0,neckDirty=false;
const inverseHeadRotation=new THREE.Quaternion(),previousHeadRotation=new THREE.Quaternion();
const headFollowMotion=new HeadFollowMotion(),localSightline=new THREE.Vector3();
let headTargetInRange=true;
const idleMotion=new IdleMotion();
let idle=restingIdle,appliedHeadPose={yaw:0,pitch:0};
let idlePausedMs=0;
let lastCameraChange=-Infinity;
const manualUntil={head:0,gaze:0,expression:0,blink:0};
const heldControls=new Map();
const idleHeadOffset={yaw:0,pitch:0},priorIdleHeadOffset={yaw:0,pitch:0};
let eyeAppearance, lashGenerator, lashMesh, lashMaterial, referenceLashMaterial;
let gazeRig, gazeMotion=new GazeMotion(), lastGazeLabel=0;
const gazeDirection=new THREE.Vector3();
const corneaEuler=new THREE.Euler(0,0,0,'YXZ');
const corneaView=new THREE.Quaternion();
const corneaRotation=new THREE.Matrix4();
let eyesDirty=false, lashesDirty=false, exporting=false;
let sceneDirty=true, geometryDirty=true, lastFrame=0, viewportSquare=512;
let lightRig, directionalRig, hemisphere, ambient, keyLight, fillLight, rimLight, shadow, eyeCenters, irisCenters;
let ready=false, toastTimer, frameCount=0, frameStarted=performance.now();
let internalCameraChange=false, currentCamera, activePointers=0;
let fitRevision='', preferenceWriteBlocked=false, recoveredPreset=null, presetRecoveryNotice='';

function fitAsset(file){
  const revision=typeof fit?.modelRevision==='string'?fit.modelRevision:'';
  return `./assets/${file}${revision?`?v=${encodeURIComponent(revision)}`:''}`;
}

function toast(message) {
  $('toast').textContent=message;
  $('toast').classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>$('toast').classList.remove('visible'),3300);
}
function progress(value,message) {
  $('load-progress').value=value*100;
  $('load-message').textContent=message;
}
function markDirty(){sceneDirty=true;}
function select(selector,key,value) {
  document.querySelectorAll(selector).forEach(b=>{
    const active=b.dataset[key]===value;
    b.classList.toggle('active',active);
    b.setAttribute('aria-pressed',String(active));
  });
}
function persist(){
  if(!fitRevision||preferenceWriteBlocked)return;
  try {localStorage.setItem(STORAGE,JSON.stringify({schema:STORAGE_SCHEMA,fitRevision,regionalShape:state.regionalShape,shape:state.shape,expression:state.expression,headPose:state.headPose,headFollowCamera:state.headFollowCamera,idleEnabled:state.idleEnabled,referenceWeights:state.referenceWeights,eyes:state.eyes,gaze:state.gaze,lashes:state.lashes,hairPreview:state.hairPreview,settings:state.settings,material:state.material,light:state.light,quality:state.quality}));} catch{}
}
async function resolveFitRevision(){
  if(typeof fit.modelRevision==='string'&&fit.modelRevision.trim())return fit.modelRevision.trim();
  // Older assets predate modelRevision. Fingerprint the actual fitted geometry
  // and camera/expression inputs so their saved edits cannot leak into a new fit.
  const chunks=[new TextEncoder().encode(JSON.stringify({model:fit.model,identity:fit.identity,expression:fit.expression,cameras:fit.cameras,expressions})),
    new Uint8Array(model.template.buffer,model.template.byteOffset,model.template.byteLength)];
  if(blinkCorrective)chunks.push(new Uint8Array(blinkCorrective.buffer,blinkCorrective.byteOffset,blinkCorrective.byteLength));
  const bytes=new Uint8Array(chunks.reduce((n,chunk)=>n+chunk.byteLength,0));
  let offset=0;for(const chunk of chunks){bytes.set(chunk,offset);offset+=chunk.byteLength;}
  const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
  return `legacy-sha256:${Array.from(digest,b=>b.toString(16).padStart(2,'0')).join('')}`;
}
function archivePreset(saved){
  const archivedAt=new Date().toISOString();
  const archiveKey=`${ARCHIVE_PREFIX}${archivedAt}:${Math.random().toString(36).slice(2,8)}`;
  recoveredPreset={archiveKey,archivedAt,fitRevision:saved.fitRevision||null,replacedByFitRevision:fitRevision,preset:saved};
  try{
    localStorage.setItem(archiveKey,JSON.stringify(recoveredPreset));
    presetRecoveryNotice='已载入新版参考头雕；旧调整已保留，可随参数一起导出';
  }catch{
    // Keep the previous main record intact if there is no space for its backup.
    preferenceWriteBlocked=true;
    presetRecoveryNotice='已载入新版参考；旧参数未被覆盖，可导出参数备份';
  }
}
function restorePreferences(){
  let raw,saved;
  try{raw=localStorage.getItem(STORAGE);}catch{return;}
  if(!raw)return;
  try{saved=JSON.parse(raw);}catch{archivePreset({rawStorage:raw});return;}
  if(!saved||typeof saved!=='object'||Array.isArray(saved)){archivePreset({rawStorage:raw});return;}
  const restore=(group,key,min,max)=>{
    const value=saved[group]?.[key];
    if(typeof value==='number'&&Number.isFinite(value))state[group][key]=THREE.MathUtils.clamp(value,min,max);
  };
  restore('settings','exposure',.5,1.8);restore('settings','roughness',.25,1);
  if(['skin','clay','wire'].includes(saved.material))state.material=saved.material;
  if(['reference','studio','soft','side','balanced'].includes(saved.light))state.light=saved.light;
  if([0,1,2].includes(saved.quality))state.quality=saved.quality;
  if(saved.schema===STORAGE_SCHEMA&&saved.fitRevision===fitRevision){
    state.idleEnabled=saved.idleEnabled===true;
    state.hairPreview.enabled=saved.hairPreview?.enabled===true;
    restore('hairPreview','wind',-1.8,1.8);restore('hairPreview','length',.72,1.12);
    state.headPose=normalizeHeadPose(saved.headPose);
    state.headFollowCamera=saved.headFollowCamera===true;
    headFollowMotion.reset(state.headPose);
    state.regionalShape=readSculptValues(saved.regionalShape);
    for(const key of shapeKeys)restore('shape',key,-1,1);
    if(saved.referenceWeights){
      for(const key of referenceNames)restore('referenceWeights',key,0,1);
    }else if(referenceNames.includes(saved.referenceExpression?.name)){
      const {name,strength}=saved.referenceExpression;
      state.referenceWeights[name]=Number.isFinite(strength)?THREE.MathUtils.clamp(strength,0,1):0;
    }else if(Number.isFinite(saved.expression?.smile)){
      state.referenceWeights.smileClosed=THREE.MathUtils.clamp(saved.expression.smile,0,1);
    }
    restore('settings','zoom',.7,3);
    if(saved.eyes&&typeof saved.eyes==='object')state.eyes=normalizeEyeOptions(saved.eyes);
    if(saved.lashes&&typeof saved.lashes==='object')state.lashes=normalizeEyelashSettings(saved.lashes);
    if(saved.gaze&&typeof saved.gaze==='object')state.gaze=normalizeGaze(saved.gaze);
  }else archivePreset(saved);
}
function archivedPresets(){
  const records=new Map();
  try{
    for(let i=0;i<localStorage.length;i++){
      const key=localStorage.key(i);
      if(!key?.startsWith(ARCHIVE_PREFIX))continue;
      try{records.set(key,JSON.parse(localStorage.getItem(key)));}catch{}
    }
  }catch{}
  if(recoveredPreset)records.set(recoveredPreset.archiveKey,recoveredPreset);
  return Array.from(records.values());
}
function syncHeadControls(){
  const following=state.headFollowCamera,pose=following?headFollowMotion.pose:state.headPose;
  const limits=pitchLimits(pose.yaw);
  $('head-follow').checked=following;
  $('head-pitch').min=limits.min;$('head-pitch').max=limits.max;
  $('head-yaw').min=-HEAD_LIMITS.yaw;$('head-yaw').max=HEAD_LIMITS.yaw;
  for(const axis of ['yaw','pitch']){
    const input=$('head-'+axis),degrees=Math.round(pose[axis]);
    input.disabled=following;input.value=degrees;
    const direction=axis==='yaw'?(degrees<0?'向左':'向右'):(degrees<0?'低头':'抬头');
    const label=degrees?`${direction} ${Math.abs(degrees)}°`:'正中 0°';
    input.setAttribute('aria-valuetext',label);
    document.querySelector(`output[for="${input.id}"]`).value=label;
    input.style.setProperty('--range-progress',`${100*(degrees-input.min)/(input.max-input.min)}%`);
  }
  $('head-follow-info').hidden=!following;
  $('head-follow-info').textContent=headTargetInRange?'头部追随中':'镜头超出追视范围，头部回正';
}
function syncSliders(){
  syncHeadControls();
  document.querySelectorAll('input[type=range]:not([data-axis]):not([data-head])').forEach(input=>{
    const key=input.dataset.param||input.dataset.setting||input.dataset.eye||input.dataset.lash||input.dataset.gaze||input.dataset.hair;
    const group=input.dataset.param?state.shape:input.dataset.setting?state.settings:input.dataset.eye?state.eyes:input.dataset.lash?state.lashes:input.dataset.gaze?state.gaze:input.dataset.hair?state.hairPreview:null;
    if(group) input.value=group[key];
    const output=document.querySelector(`output[for="${input.id}"]`);
    if(output) output.value=input.dataset.gaze?`${group[key].toFixed(1)}°`
      :input.dataset.eye?.startsWith('catchlight')?`${Math.round(Number(input.value)*100)}%`:Number(input.value).toFixed(2);
    const fraction=(Number(input.value)-Number(input.min))/(Number(input.max)-Number(input.min));
    input.style.setProperty('--range-progress',`${fraction*100}%`);
  });
  select('.pupil-btn','pupil',state.eyes.pupilType);
  select('.catchlight-btn','catchlight',state.eyes.catchlightType);
  $('catchlight-controls').disabled=!hasProceduralCatchlight(state.eyes.catchlightType);
  syncReferenceControls();
  select('.iris-btn','iris',state.eyes.irisColor);
  $('lash-enabled').checked=state.lashes.enabled;
  $('lash-controls').setAttribute('aria-disabled',String(!state.lashes.enabled));
  document.querySelectorAll('[data-lash]').forEach(input=>input.disabled=!state.lashes.enabled);
  $('gaze-follow').checked=state.gaze.followCamera;
  $('idle-enabled').checked=state.idleEnabled;
  document.querySelectorAll('[data-gaze]').forEach(input=>input.disabled=state.gaze.followCamera);
  $('gaze-manual').setAttribute('aria-disabled',String(state.gaze.followCamera));
}
async function loadCompressedModel(){
  const data=await fetchWithProgress('./assets/gnm_head_web.bin.gz',p=>progress(p*.70,'载入 GNM 形状与表情数据'));
  if(!('DecompressionStream' in window)) throw new Error('此浏览器暂不支持模型解压，请使用新版 Chrome、Safari 或 Edge。');
  const uncompressed=await new Response(new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const {meta,sections}=parseContainer(uncompressed);
  return new GNMHeadModel(meta,sections);
}

async function initScene(){
  const viewport=$('viewport');
  try {
    const canvas=document.createElement('canvas');
    const options={antialias:true,alpha:true,powerPreference:'high-performance',preserveDrawingBuffer:true};
    const context=canvas.getContext('webgl2',options);
    if(!context)throw new Error('WebGL2 unavailable');
    renderer=new THREE.WebGLRenderer({...options,canvas,context});
    renderer.shadowMap.enabled=true;
    renderer.shadowMap.type=THREE.BasicShadowMap;
    renderer.shadowMap.autoUpdate=false;
  } catch {
    const {CanvasMeshRenderer}=await import('./vendor/SoftwareRenderer.js?v=skin-material');
    renderer=new CanvasMeshRenderer();
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
  renderer.outputColorSpace=THREE.SRGBColorSpace;
  renderer.toneMappingExposure=1;
  renderer.setClearColor(0xecedf0,0);
  renderer.domElement.setAttribute('aria-label','可旋转的 GNM 三维头雕');
  renderer.domElement.setAttribute('role','img');
  viewport.appendChild(renderer.domElement);
  scene=new THREE.Scene();
  headAssembly=new THREE.Group();scene.add(headAssembly);
  camera=new THREE.OrthographicCamera(-.2,.2,.2,-.2,.01,10);
  camera.position.set(0,.27,1.2);
  controls=new OrbitControls(camera,renderer.domElement);
  controls.target.set(0,.25,0);
  controls.enableDamping=true;
  controls.dampingFactor=.13;
  controls.minZoom=.45;
  controls.maxZoom=3.0;
  controls.enablePan=true;
  controls.rotateSpeed=.6;
  controls.zoomSpeed=.75;
  controls.autoRotateSpeed=1;
  controls.addEventListener('change',()=>{
    markDirty();
    lastCameraChange=performance.now();
    if(!internalCameraChange && state.compare) setCompare(false);
    if(!internalCameraChange && ready && $('view-name').textContent!=='自由视角'){
      $('view-name').textContent='自由视角';
      document.querySelectorAll('.view-btn').forEach(b=>{b.classList.remove('active');b.setAttribute('aria-pressed','false');});
    }
  });
  renderer.domElement.addEventListener('pointerdown',()=>activePointers++);
  window.addEventListener('pointerup',()=>activePointers=Math.max(0,activePointers-1));
  window.addEventListener('pointercancel',()=>activePointers=Math.max(0,activePointers-1));
  renderer.domElement.addEventListener('webglcontextlost',event=>{
    event.preventDefault(); ready=false;
    $('loading').style.display='flex';
    progress(0,'图形上下文已中断，请刷新页面恢复模型。');
  });
  ambient=new THREE.AmbientLight();
  hemisphere=new THREE.HemisphereLight();
  keyLight=new THREE.DirectionalLight();
  fillLight=new THREE.DirectionalLight();
  rimLight=new THREE.DirectionalLight();
  lightRig=new THREE.Group();
  lightRig.add(ambient,hemisphere);
  // Orbit the directional lamps about the bust so the depth maps cover it
  // from every view, including the back. Keep the hemisphere at the origin.
  directionalRig=new THREE.Group();
  directionalRig.position.set(0,.235,.04);
  directionalRig.add(keyLight,fillLight,rimLight,keyLight.target);
  fillLight.target=rimLight.target=keyLight.target;
  scene.add(lightRig,directionalRig);
  for(const light of [keyLight,fillLight]){
    const map=light.shadow;
    const size=renderer.isSoftwareRenderer?768:Math.min(2048,renderer.capabilities.maxTextureSize);
    map.mapSize.set(size,size);
    Object.assign(map.camera,{left:-.22,right:.22,top:.22,bottom:-.22,near:.3,far:.3+shadowDepthSpan});
    map.camera.updateProjectionMatrix();
    map.bias=-.00016;
    map.normalBias=.00035;
  }
  const canvas=document.createElement('canvas');canvas.width=128;canvas.height=128;
  const ctx=canvas.getContext('2d');
  const radial=ctx.createRadialGradient(64,64,1,64,64,64);
  radial.addColorStop(0,'rgba(42,48,60,.19)');radial.addColorStop(.6,'rgba(42,48,60,.07)');radial.addColorStop(1,'rgba(42,48,60,0)');
  ctx.fillStyle=radial;ctx.fillRect(0,0,128,128);
  shadow=new THREE.Mesh(new THREE.PlaneGeometry(.44,.3),new THREE.MeshBasicMaterial({map:new THREE.CanvasTexture(canvas),transparent:true,depthWrite:false}));
  shadow.rotation.x=-Math.PI/2;shadow.position.set(0,.061,0);
  scene.add(shadow);
  new ResizeObserver(resize).observe(viewport);
}

function paletteColors(){
  const palette=['#c9a79b','#e5dfd1','#a66463','#a66067','#b9aaa1','#635043','#171211'].map(c=>new THREE.Color(c));
  const colors=new Float32Array(model.numRenderVertices*3);
  for(let i=0;i<model.numRenderVertices;i++){
    const src=model.uvSource?model.uvSource[i]:i;
    const material=model.materialId[src];
    const c=palette[material].clone();
    if(material===5){
      const center=irisCenters[model.componentId[src]===1?0:1];
      const x=restPositions[src*3]-center[0],y=restPositions[src*3+1]-center[1];
      const a=Math.atan2(y,x),r=Math.hypot(x,y)/.0053;
      const fibers=.85+.10*Math.sin(a*41+Math.sin(r*23))+.08*Math.cos(a*97+r*49);
      c.multiplyScalar(fibers*(r>.86?.55:1));
    }
    c.toArray(colors,i*3);
  }
  return colors;
}

function makeMesh(){
  coarsePositions=new Float32Array(model.numRenderVertices*3);
  model.computeVertices(coarsePositions);
  restPositions=coarsePositions.slice();
  neckPositions=new Float32Array(coarsePositions.length);
  headPoseRig=new HeadPoseRig(model,restPositions,faceSymmetrySpec);
  regionalSculpt=new RegionalSculpt(model,restPositions,faceSymmetrySpec);
  referenceRig=new ReferenceExpressions(regionalSculpt,restPositions,closedSmile);
  referenceRig.browMask=referenceBrowMask;
  eyeCenters=[1,2].map(id=>{
    let count=0,center=[0,0,0];
    for(let i=0;i<model.numVertices;i++)if(model.componentId[i]===id){for(let j=0;j<3;j++)center[j]+=coarsePositions[i*3+j];count++;}
    return center.map(v=>v/count);
  });
  irisCenters=[1,2].map(id=>{
    let count=0,center=[0,0,0];
    for(let i=0;i<model.numVertices;i++)if(model.componentId[i]===id&&model.materialId[i]===6){for(let j=0;j<3;j++)center[j]+=coarsePositions[i*3+j];count++;}
    return center.map(v=>v/count);
  });
  surface=new SubdivisionSurface(model);
  gazeRig=new EyeGazeRig(model,restPositions);
  coarseColors=paletteColors();
  skinMaterials=Array.from({length:7},(_,i)=>i>=4?eyeAppearance.materials.studio:new THREE.MeshPhysicalMaterial({
    vertexColors:i!==0&&!(i>=4&&eyeTexture),map:i===0?refTexture:i>=4?eyeTexture:null,
    color:i===0?(refTexture?0xffffff:0xc9a79b):0xffffff,
    roughness:i===0?.55:i===4?.25:i===5?.4:.45,
    metalness:0,clearcoat:i>=4?.4:0,clearcoatRoughness:.15,
    specularIntensity:i===0?.22:.35,side:THREE.DoubleSide,
  }));
  // Skin and photo-mode eyes already contain reference illumination. Use
  // unlit photographic colors here; the mouth keeps its cavity lighting.
  referenceMaterials=skinMaterials.map((material,i)=>i===0?new THREE.MeshBasicMaterial({map:refTexture,color:0xffffff,side:THREE.DoubleSide,toneMapped:false}):i>=4?eyeAppearance.materials.reference:material);
  clayMaterial=new THREE.MeshStandardMaterial({color:0xc7cbd0,roughness:.76,metalness:0,side:THREE.DoubleSide});
  lashGenerator=new EyelashGeometry(model,restPositions,faceSymmetrySpec);
  lashMaterial=new THREE.MeshStandardMaterial({color:EYELASH_MATERIAL.color,roughness:EYELASH_MATERIAL.roughness,metalness:0,side:THREE.DoubleSide});
  referenceLashMaterial=new THREE.MeshBasicMaterial({color:EYELASH_MATERIAL.color,side:THREE.DoubleSide,toneMapped:false});
  for(const material of [...skinMaterials,clayMaterial,lashMaterial])material.onBeforeCompile=applyPortraitShadow;
  if(skinNormalMap){
    const skin=skinMaterials[0];
    skin.normalMap=skinNormalMap;
    skin.roughnessMap=skinRoughnessMap;
    skin.ior=1.42;
    skin.specularIntensity=.80;
    skin.onBeforeCompile=shadeSkin;
  }
  blinkAppearance.bind(skinMaterials[0]);
  blinkAppearance.bind(referenceMaterials[0]);
  lashGenerator.configure(state.lashes);
  rebuildSurface();
}

function imagePixels(image){
  const canvas=document.createElement('canvas');canvas.width=image.naturalWidth||image.width;canvas.height=image.naturalHeight||image.height;
  const context=canvas.getContext('2d',{willReadFrequently:true});
  context.drawImage(image,0,0);
  return context.getImageData(0,0,canvas.width,canvas.height);
}
function syncEyeAppearance(){
  if(!eyeAppearance)return;
  state.eyes=eyeAppearance.setOptions(state.eyes);
  eyesDirty=false;markDirty();
}
function catchlightBasis({yaw,pitch}){
  const radians=Math.PI/180;
  // Invert the same Y/X gaze rotation used for the eye mesh. The two eyes
  // share a reflection map under the workbench's parallel viewing rays.
  corneaEuler.set(-pitch*radians,yaw*radians,0);
  corneaView.setFromEuler(corneaEuler).premultiply(headAssembly.quaternion).invert().multiply(camera.quaternion);
  const m=corneaRotation.makeRotationFromQuaternion(corneaView).elements;
  return [m[0],m[1],m[2],m[4],m[5],m[6],m[8],m[9],m[10]];
}
function applyGazeSurface(){
  if(!gazeRig?.cache)return;
  gazeRig.applySurface(positions,geometry.attributes.normal.array,gazeMotion.snapshot());
  geometry.attributes.position.needsUpdate=true;geometry.attributes.normal.needsUpdate=true;
  if(renderer.shadowMap)renderer.shadowMap.needsUpdate=true;
  markDirty();
}
function captureGazeSurface(){
  gazeRig.capture(coarsePositions,surface.getTopology(state.quality),positions,geometry.attributes.normal.array);
  applyGazeSurface();
}
function updateGaze(time){
  if(!gazeRig||exporting)return;
  let target={...state.gaze,vergence:0},compensated=false;
  if(state.gaze.followCamera){
    localSightline.copy(gazeDirection).applyQuaternion(inverseHeadRotation);
    if(!state.headFollowCamera){
      target=orthographicGaze(localSightline);
      if(target.inRange&&(idle.headYaw||idle.headPitch||priorIdleHeadOffset.yaw||priorIdleHeadOffset.pitch)&&!previousHeadRotation.equals(inverseHeadRotation)){
        const prior=orthographicGaze(localSightline.copy(gazeDirection).applyQuaternion(previousHeadRotation));
        if(prior.inRange)compensated=gazeMotion.compensateHeadTurn(target.yaw-prior.yaw,target.pitch-prior.pitch);
      }
    }
    else if(!headTargetInRange)target={yaw:0,pitch:0,vergence:0,inRange:false};
    else{
      target=coordinatedGaze(localSightline);
      if(!previousHeadRotation.equals(inverseHeadRotation)){
        const prior=coordinatedGaze(localSightline.copy(gazeDirection).applyQuaternion(previousHeadRotation));
        compensated=gazeMotion.compensateHeadTurn(target.yaw-prior.yaw,target.pitch-prior.pitch);
      }
    }
  }else{
    // Keep the fixation anchored to the user's chosen head frame while
    // a small idle neck movement takes up part of the eye excursion.
    target.yaw-=idleHeadOffset.yaw;
    target.pitch-=idleHeadOffset.pitch;
    compensated=gazeMotion.compensateHeadTurn(priorIdleHeadOffset.yaw-idleHeadOffset.yaw,priorIdleHeadOffset.pitch-idleHeadOffset.pitch);
  }
  if(target.inRange!==false){
    target.yaw+=idle.gazeYaw;
    target.pitch+=idle.gazePitch;
  }
  if(gazeMotion.update(time/1000,target)||compensated)applyGazeSurface();
  if(time-lastGazeLabel>150){
    const p=gazeMotion.snapshot();
    let label=state.gaze.followCamera?'目光跟随中':'当前视线';
    if(target.inRange===false)label=p.yaw===0&&p.pitch===0?'镜头超出范围，目光已回正':'镜头超出范围，目光回正中';
    $('gaze-info').textContent=`${label} · 水平 ${p.yaw.toFixed(1)}° / 垂直 ${p.pitch.toFixed(1)}°`;
    lastGazeLabel=time;
  }
}
function updateLashes(reconfigure=false){
  if(!lashGenerator)return;
  if(reconfigure)lashGenerator.configure(state.lashes);
  if(!state.lashes.enabled){
    if(lashMesh)lashMesh.visible=false;
    lashesDirty=false;markDirty();return;
  }
  const data=lashGenerator.evaluate(coarsePositions);
  const current=lashMesh?.geometry;
  if(!current||current.attributes.position.array.length!==data.positions.length||reconfigure){
    const next=new THREE.BufferGeometry();
    next.setAttribute('position',new THREE.BufferAttribute(data.positions,3).setUsage(THREE.DynamicDrawUsage));
    next.setAttribute('normal',new THREE.BufferAttribute(data.normals,3).setUsage(THREE.DynamicDrawUsage));
    next.setIndex(new THREE.BufferAttribute(data.index,1));next.computeBoundingSphere();
    if(lashMesh){lashMesh.geometry=next;current?.dispose();}
    else{lashMesh=new THREE.Mesh(next,referenceLashMaterial);lashMesh.name='GNM_Eyelashes';lashMesh.userData={headAccessory:true,component:'eyelashes',scalpHair:false};headAssembly.add(lashMesh);}
  }else{
    current.attributes.position.array.set(data.positions);current.attributes.position.needsUpdate=true;
    current.attributes.normal.array.set(data.normals);current.attributes.normal.needsUpdate=true;
    current.computeBoundingSphere();
  }
  lashMesh.visible=true;
  lashMesh.receiveShadow=true;
  lashMesh.material=state.material==='skin'?(state.light==='reference'?referenceLashMaterial:lashMaterial):state.material==='wire'?lashMaterial:clayMaterial;
  lashMesh.userData.settings={...state.lashes};lashMesh.userData.lashCount=data.lashCount;
  lashesDirty=false;markDirty();
}

function focusEyes(){
  if(!ready||exporting)return;
  if(state.compare)setCompare(false);
  state.settings.zoom=2.5;
  setView('front');setMaterial('skin');syncSliders();persist();
  if($('inspector').classList.contains('open'))$('inspector-close').click();
  toast('眼部特写 · 重置视角可返回完整头部');
}

function focusChin(){
  if(!ready||exporting)return;
  if(state.compare)setCompare(false);
  state.settings.zoom=2;
  setView('front');
  internalCameraChange=true;controls.enableDamping=false;controls.update();
  // Inspect the actual underside at a reproducible sixty-degree elevation,
  // independently of the six calibrated photographic silhouette views.
  const target=new THREE.Vector3(0,.195,.075);
  const direction=new THREE.Vector3(0,-.86,.51).normalize();
  controls.target.copy(target);camera.position.copy(target).addScaledVector(direction,1.2);
  camera.up.set(0,1,0);camera.lookAt(target);controls.update();controls.saveState();
  resize();controls.enableDamping=true;internalCameraChange=false;
  select('.view-btn','view','chin-detail');$('view-name').textContent='下巴底面';
  syncSliders();persist();markDirty();toast('下巴底面 · 可切换白模检查曲面');
}

function focusJaw(){
  if(!ready||exporting)return;
  if(state.compare)setCompare(false);
  state.settings.zoom=2;
  setView('front');
  internalCameraChange=true;controls.enableDamping=false;controls.update();
  // A true frontal inspection avoids the small yaw/roll of the photo camera.
  const target=new THREE.Vector3(0,.245,.075);
  controls.target.copy(target);camera.position.copy(target).add(new THREE.Vector3(0,0,1.2));
  camera.up.set(0,1,0);camera.lookAt(target);controls.update();controls.saveState();
  resize();controls.enableDamping=true;internalCameraChange=false;
  setMaterial('clay');setLighting('balanced');
  select('.view-btn','view','jaw-symmetry');$('view-name').textContent='下颌正视';
  syncSliders();persist();markDirty();toast('下颌正视 · 左右均衡光');
}

const detailViews={
  'perioral-shading':{name:'唇周正面',target:[0,.232,.122],direction:[0,.12,1],scale:1800},
  'nose-front':{name:'鼻部正面',target:[0,.269,.128],direction:[0,.04,1],scale:3000},
  'nose-bottom':{name:'鼻部底面',target:[0,.262,.130],direction:[0,-.65,.76],scale:3000},
  'nose-bottom-left':{name:'鼻底左斜视',target:[0,.262,.130],direction:[.45,-.65,.61],scale:3000},
  'nose-bottom-right':{name:'鼻底右斜视',target:[0,.262,.130],direction:[-.45,-.65,.61],scale:3000},
  'ear-left':{name:'左耳特写',target:[.077,.275,.015],direction:[1,.04,.30],scale:1800},
  'ear-right':{name:'右耳特写',target:[-.077,.275,.015],direction:[-1,.04,.30],scale:1800},
  'ear-left-back':{name:'左耳背面',target:[.077,.275,.006],direction:[1,.08,-.70],scale:1800},
  'ear-right-back':{name:'右耳背面',target:[-.077,.275,.006],direction:[-1,.08,-.70],scale:1800},
};
function focusDetail(id){
  const detail=detailViews[id];
  if(!detail||!ready||exporting)return;
  if(state.compare)setCompare(false);
  state.settings.zoom=3;setView('front');
  internalCameraChange=true;controls.enableDamping=false;controls.update();
  const target=new THREE.Vector3(...detail.target),direction=new THREE.Vector3(...detail.direction).normalize();
  // Paired inspection poses reflect about the fitted symmetry plane, which
  // is slightly offset from the world origin. Use identical zoom and pitch.
  target.x+=fit.referencePolicy?.symmetryPlaneXMetres||0;
  currentCamera={...currentCamera,scale:detail.scale};
  controls.target.copy(target);camera.position.copy(target).addScaledVector(direction,1.2);
  camera.up.set(0,1,0);camera.lookAt(target);controls.update();controls.saveState();
  resize();controls.enableDamping=true;internalCameraChange=false;
  select('.view-btn','view',id);$('view-name').textContent=detail.name;
  syncSliders();persist();markDirty();toast(`${detail.name} · 可切换肤色与白模检查`);
}

function rebuildSurface(){
  const topology=surface.getTopology(state.quality);
  poseHead();
  const nextPositions=surface.evaluate(posedControls(),state.quality);
  const next=new THREE.BufferGeometry();
  next.setAttribute('position',new THREE.BufferAttribute(nextPositions,3).setUsage(THREE.DynamicDrawUsage));
  next.setAttribute('normal',new THREE.BufferAttribute(surface.computeNormals(nextPositions,state.quality),3).setUsage(THREE.DynamicDrawUsage));
  next.setAttribute('color',new THREE.BufferAttribute(surface.evaluateColors(coarseColors,state.quality),3));
  next.setAttribute('uv',new THREE.BufferAttribute(topology.uv,2));
  next.setIndex(new THREE.BufferAttribute(topology.index,1));
  for(const group of topology.groups)next.addGroup(group.start,group.count,group.materialIndex);
  next.computeBoundingSphere();
  const wireGeometry=new THREE.BufferGeometry();
  wireGeometry.setAttribute('position',next.getAttribute('position'));
  wireGeometry.setIndex(new THREE.BufferAttribute(surface.getWireIndex(state.quality),1));
  // Commit only after every new buffer has been allocated successfully.
  const previousGeometry=geometry,previousWire=wires?.geometry;
  if(mesh){mesh.geometry=next;}
  else{
    mesh=new THREE.Mesh(next,skinMaterials);mesh.name='GNM_Reference_Bald_Head';
    mesh.castShadow=mesh.receiveShadow=true;
    mesh.userData={model:'Google GNM Head 3.0',fitRevision,source:'https://github.com/google/GNM',hair:false,reference:fit.referenceFile||'reference.png',fitType:fit.fitMethod};
    headAssembly.add(mesh);
  }
  geometry=next;positions=nextPositions;
  mesh.userData.subdivision={method:'Catmull-Clark',level:state.quality,geometricVertices:topology.geometricVertexCount,triangles:topology.index.length/3};
  if(wires){wires.geometry=wireGeometry;}
  else{
    wires=new THREE.LineSegments(wireGeometry,new THREE.LineBasicMaterial({color:0x426276,transparent:true,opacity:.25,depthWrite:false}));
    headAssembly.add(wires);
  }
  previousGeometry?.dispose();previousWire?.dispose();
  wires.visible=state.material==='wire';
  const count=topology.index.length/3;
  $('mesh-info').textContent=`${topology.geometricVertexCount.toLocaleString()} 顶点 · ${count.toLocaleString()} 三角面`;
  $('quality-info').textContent=`${['原始曲面','一级细分','二级细分'][state.quality]} · ${(count/10000).toFixed(2)} 万三角面`;
  select('.quality-btn','quality',String(state.quality));
  fitHair();
  updateCavityLighting();updateLashes(true);captureGazeSurface();geometryDirty=false;markDirty();
}

async function setQuality(level){
  if(!ready||level===state.quality||![0,1,2].includes(level))return;
  document.querySelectorAll('.quality-btn').forEach(b=>b.disabled=true);
  toast('正在更新曲面精度…');
  await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
  const previous=state.quality;
  try{state.quality=level;rebuildSurface();persist();toast(`已切换至${['原始曲面','精细曲面','超精曲面'][level]}，导出使用当前精度`);}
  catch(error){state.quality=previous;console.error(error);toast(`切换失败：${error.message}`);}
  finally{document.querySelectorAll('.quality-btn').forEach(b=>b.disabled=false);}
}

function composeExpression(values){
  const base=fit.expression||new Array(model.expressionDim).fill(0);
  const result=Float32Array.from(base);
  for(let k=0;k<model.expressionDim;k++){
    if(k<200){
      const target=k<100?expressions.blinkLeft[k]:expressions.blinkRight[k];
      result[k]+=values.blink*1.35*(target-base[k]);
    }else if(k<350){
      result[k]+=values.smile*.70*(expressions.smile[k]-base[k]);
      result[k]+=values.mouthOpen*.75*(expressions.mouthOpen[k]-base[k]);
    }
  }
  return result;
}

const gaussian=(v,center,sigma)=>Math.exp(-(((v-center)/sigma)**2));
function sculpt(out,expressionValues=state.expression,referenceWeights=null){
  const p=state.shape;
  const rimWeight=referenceWeights?.blink||0;
  for(let i=0;i<model.numRenderVertices;i++){
    const src=model.uvSource?model.uvSource[i]:i;
    const component=model.componentId[src], region=model.regionId[src];
    let x=out[i*3],y=out[i*3+1],z=out[i*3+2];
    const rx=restPositions[i*3],ry=restPositions[i*3+1],rz=restPositions[i*3+2];
    // Iris size is calibrated in its texture. Preserve the native eyeball
    // surface so the iris does not push the globe through the fitted lids.
    if(component===0&&(region===6||region===7)&&expressionValues.blink>0){
      const center=irisCenters[rx>0?0:1];
      const local=gaussian(rx,center[0],.013)*gaussian(ry,center[1],.009);
      y-=Math.sign(ry-center[1])*.0013*local*expressionValues.blink;
    }
    if(blinkCorrective&&expressionValues.blink>0){
      const b=expressionValues.blink;
      x+=b*blinkCorrective[src*3];y+=b*blinkCorrective[src*3+1];z+=b*blinkCorrective[src*3+2];
    }
    if(rimWeight && referenceBlinkField){
      x+=rimWeight*referenceBlinkField[src*3];
      y+=rimWeight*referenceBlinkField[src*3+1];
      z+=rimWeight*referenceBlinkField[src*3+2];
    }
    const signedBrow=rimWeight && referenceRig?.browMask?.[src];
    if(signedBrow){
      // Rigid brow displacement at the GIF peak: 0.11 mm outward, 0.065 mm down.
      // Blend only outside the visible brow and its subdivision support.
      const mask=Math.abs(signedBrow)/127;
      x+=mask*(rx+Math.sign(signedBrow)*.00011*rimWeight-x);
      y+=mask*(ry-.000065*rimWeight-y);
      z+=mask*(rz-z);
    }
    // The fitted GNM eye controls also displace the nasal bridge. Remove
    // both lid and brow displacement before applying any independent sculpt.
    if(rimWeight && component===0){
      const midline=Math.abs(rx-faceSymmetry.planeXMetres);
      const bridge=(1-THREE.MathUtils.smoothstep(midline,.012,.018))*
        THREE.MathUtils.smoothstep(rz,.077,.096)*THREE.MathUtils.smoothstep(ry,.245,.262)*
        (1-THREE.MathUtils.smoothstep(ry,.323,.340));
      x+=bridge*(rx-x);y+=bridge*(ry-y);z+=bridge*(rz-z);
    }
    const headMask=THREE.MathUtils.smoothstep(ry,.16,.28);
    x*=1+p.headWidth*.085*headMask;
    y+=p.headHeight*.020*THREE.MathUtils.smoothstep(ry,.31,.40);
    x*=1+p.jawWidth*.15*gaussian(ry,.215,.047)*THREE.MathUtils.smoothstep(rz,0,.09);
    y-=p.chinLength*.012*gaussian(ry,.18,.034)*gaussian(rx,0,.045)*THREE.MathUtils.smoothstep(rz,.04,.08);
    if(component===0 && region===10)z+=p.noseProjection*.012*gaussian(rx,0,.028);
    const eye=eyeCenters[rx>0?0:1];
    const eyeMask=(component===1||component===2)?1:gaussian(rx,eye[0],.023)*gaussian(ry,eye[1],.018)*THREE.MathUtils.smoothstep(rz,.06,.11);
    if(eyeMask>.001){const f=1+p.eyeSize*.10*eyeMask;x=eye[0]+(x-eye[0])*f;y=eye[1]+(y-eye[1])*f;z=eye[2]+(z-eye[2])*f;}
    if(component===0){
      const ear=gaussian(Math.abs(rx),.077,.020)*gaussian(ry,.278,.042)*(1-THREE.MathUtils.smoothstep(rz,.02,.06));
      x+=Math.sign(rx)*p.earSize*.008*ear;
      y+=(ry-.278)*p.earSize*.16*ear;
    }
    out[i*3]=x;out[i*3+1]=y;out[i*3+2]=z;
  }
  if(referenceWeights){
    for(const [name,weight] of Object.entries(referenceWeights)){
      if(name!=='blink')referenceRig.apply(out,name,weight);
    }
  }
  faceSymmetry?.apply(out,restPositions);
  if(state.regionalShape && Object.keys(state.regionalShape).length) regionalSculpt.apply(out,state.regionalShape);
}
function poseReference(out,weights){
  const expression={...state.expression,blink:weights.blink??0};
  if(expression.blink){
    model.setExpressionVector(composeExpression(expression));
    model.computeVertices(out);
  }else out.set(restPositions);
  sculpt(out,expression,weights);
}
function currentReferenceWeights(){
  const values={...state.referenceWeights};
  if(previewStart===null){
    if(referenceNames.every(key=>!values[key])){
      values.smileClosed=idle.smileClosed;
      values.anger=idle.anger;
      values.pride=idle.pride;
    }
    if(!values.blink)values.blink=idle.blink;
  }
  return mixReferenceWeights(values,previewWeight,previewBlink);
}
function poseHead(){
  const weights=currentReferenceWeights();
  poseReference(coarsePositions,weights);
  blinkAppearance.weight.value=THREE.MathUtils.smoothstep(weights.blink,0,1);
  lashMaterial.color.lerpColors(restingFiberColor,closedFiberColor,blinkAppearance.weight.value);
  referenceLashMaterial.color.copy(lashMaterial.color);
}
function posedControls(){
  const pose=state.headFollowCamera?headFollowMotion.pose:state.headPose;
  const baseYaw=THREE.MathUtils.clamp(pose.yaw+previewTurn,-HEAD_LIMITS.yaw,HEAD_LIMITS.yaw);
  const gain=state.headFollowCamera ? .35 : 1;
  const yaw=THREE.MathUtils.clamp(baseYaw+gain*idle.headYaw,-HEAD_LIMITS.yaw,HEAD_LIMITS.yaw);
  const {min,max}=pitchLimits(yaw);
  const pitch=THREE.MathUtils.clamp(pose.pitch+gain*idle.headPitch,min,max);
  const baseLimits=pitchLimits(baseYaw);
  idleHeadOffset.yaw=yaw-baseYaw;
  idleHeadOffset.pitch=pitch-THREE.MathUtils.clamp(pose.pitch,baseLimits.min,baseLimits.max);
  appliedHeadPose={yaw,pitch};
  headPoseRig.setPose(appliedHeadPose);
  headAssembly.position.setFromMatrixPosition(headPoseRig.frame);
  headAssembly.quaternion.copy(headPoseRig.rotation);
  inverseHeadRotation.copy(headPoseRig.rotation).invert();
  neckDirty=false;
  return headPoseRig.inHeadFrame(coarsePositions,neckPositions);
}
function updateNeckSurface(faceChanged=false){
  surface.evaluate(posedControls(),state.quality,positions);
  geometry.attributes.position.needsUpdate=true;
  surface.computeNormals(positions,state.quality,geometry.attributes.normal.array);geometry.attributes.normal.needsUpdate=true;
  geometry.computeBoundingSphere();
  if(hairSystem?.mesh.visible)hairSystem.shadow.fit(geometry);
  // The globes stay rigid in skull space during a neck-only movement.
  if(faceChanged)captureGazeSurface();else applyGazeSurface();
  markDirty();
}
function updateGeometry(){
  poseHead();
  updateNeckSurface(true);
  fitHair();
  updateCavityLighting();
  updateLashes(lashesDirty);
  geometryDirty=false;markDirty();
}
function updateCavityLighting(){
  const cavityLight=THREE.MathUtils.smoothstep(state.expression.mouthOpen+state.expression.smile*.45,0,.65);
  for(const i of [1,2,3])skinMaterials[i].color.setScalar(.10+.90*cavityLight);
}

function normalizeCamera(spec,index){
  const yaw=(spec?.yaw??[0,40,90,180,-90,-35][index]);
  const yawRad=Math.abs(yaw)>Math.PI*2?yaw*Math.PI/180:yaw;
  const c=Math.cos(yawRad),s=Math.sin(yawRad);
  return {
    R:spec?.R||spec?.rotation||[[c,0,-s],[0,1,0],[s,0,c]],
    scale:spec?.scale??spec?.s??1450,
    tx:spec?.tx??256,ty:spec?.ty??625,
  };
}
function getViewCamera(index){
  const data=fit.cameras;
  let spec=Array.isArray(data)?data[index]:data?.[views[index]];
  return normalizeCamera(spec,index);
}
function setView(id){
  if(!ready)return;
  const index=views.indexOf(id);if(index<0)return;
  state.view=id;state.rotate=false;controls.autoRotate=false;
  $('rotate-toggle').setAttribute('aria-pressed','false');$('rotate-toggle').classList.remove('active');
  currentCamera=getViewCamera(index);
  const {R,scale,tx,ty}=currentCamera;
  const rows=Array.isArray(R[0])?R:[R.slice(0,3),R.slice(3,6),R.slice(6,9)];
  const right=new THREE.Vector3(...rows[0]),up=new THREE.Vector3(...rows[1]),forward=new THREE.Vector3(...rows[2]);
  // Measured reference coordinates index pixel centers 0..511. The visual
  // center of the 512px image is therefore index255.5, not index256.
  const target=right.clone().multiplyScalar((255.5-tx)/scale).addScaledVector(up,(ty-255.5)/scale);
  internalCameraChange=true;
  controls.enableDamping=false;
  // Drain a previous drag on the previous pose, before assigning the calibrated
  // camera. Otherwise OrbitControls applies the remaining delta to this preset.
  controls.update();
  controls.target.copy(target);
  camera.position.copy(target).addScaledVector(forward,1.2);
  camera.up.copy(up);camera.lookAt(target);
  camera.zoom=state.settings.zoom;
  controls.update();controls.saveState();
  controls.enableDamping=true;
  resize();
  internalCameraChange=false;
  select('.view-btn','view',id);$('view-name').textContent=names[index];
  const x=(index%3)*50,y=index<3?0:100;
  $('reference-overlay').style.backgroundPosition=`${x}% ${y}%`;
  markDirty();
}
function resize(){
  if(!renderer)return;
  const {width,height}=$('viewport').getBoundingClientRect();if(!width||!height)return;
  renderer.setSize(width,height,false);
  viewportSquare=Math.min(width*1.35,height*.94);
  const scale=currentCamera?.scale||1450;
  const unitPerPixel=512/(viewportSquare*scale);
  camera.left=-width*unitPerPixel/2;camera.right=width*unitPerPixel/2;
  camera.top=height*unitPerPixel/2;camera.bottom=-height*unitPerPixel/2;
  camera.updateProjectionMatrix();
  const overlay=$('reference-overlay');
  Object.assign(overlay.style,{width:`${viewportSquare*camera.zoom}px`,height:`${viewportSquare*camera.zoom}px`,left:'50%',top:'50%',transform:'translate(-50%,-50%)',backgroundSize:'300% 200%'});
  markDirty();
}
function setMaterial(value){
  state.material=value;
  syncAppearance();
  select('.material-btn','material',value);markDirty();persist();
}
function syncAppearance(){
  if(mesh){mesh.material=state.material==='skin'?(state.light==='reference'?referenceMaterials:skinMaterials):clayMaterial;wires.visible=state.material==='wire';}
  if(lashMesh)lashMesh.material=state.material==='skin'?(state.light==='reference'?referenceLashMaterial:lashMaterial):state.material==='wire'?lashMaterial:clayMaterial;
  const photo=state.light==='reference'&&state.material==='skin';
  keyLight.castShadow=!photo;
  fillLight.castShadow=state.light==='balanced';
  if(renderer.shadowMap)renderer.shadowMap.needsUpdate=true;
  if(hairSystem)hairSystem.portraitLighting.value=state.light==='reference';
  $('setting-exposure').disabled=photo;
  $('setting-roughness').disabled=photo;
}
// The broad source controls diffuse modelling. The weaker directional lamps
// supply highlights and edge separation on the skin, eyes and hair.
const portraitLights={
  studio:   {direction:[-.65,.65,.85], ground:0x989898, broad:2.12, key:1.04, fill:.44, rim:.48, spread:.24},
  soft:     {direction:[-.30,.55,1.0], ground:0xcacaca, broad:2.64, key:.48, fill:.13, rim:.20, spread:.45},
  side:     {direction:[-1,.40,.46],   ground:0x969696, broad:2.28, key:1.4, fill:.42, rim:.42, spread:.14},
  balanced: {direction:[0,.45,1.0],    ground:0xb4b4b4, broad:2.25, key:.58, fill:.58, rim:.30, spread:.26},
};
function setLighting(value){
  state.light=value;
  // Filter width in metres keeps the penumbra consistent across backends.
  for(const light of [keyLight,fillLight]){
    const map=light.shadow;
    map.radius=blockerDistance*(portraitLights[value]?.spread??.24)*map.mapSize.x/(map.camera.right-map.camera.left);
  }
  fillLight.position.set(.6,.38,.6);
  rimLight.position.set(.2,.55,-.7);
  if(value==='reference'){
    renderer.toneMapping=THREE.ACESFilmicToneMapping;
    ambient.intensity=1.25;
    hemisphere.color.set(0xe4e9f5);hemisphere.groundColor.set(0x8c817a);
    hemisphere.position.set(0,1,0);hemisphere.intensity=.65;
    keyLight.color.set(0xfff3eb);keyLight.position.set(-.45,.75,1);
    fillLight.color.set(0xe1eaff);
    keyLight.intensity=2;fillLight.intensity=.9;rimLight.intensity=1.6;
  }else{
    const rig=portraitLights[value];
    // The sRGB atlas already carries the photograph's contrast. Apply the
    // light and exposure in linear space, then encode to sRGB only once.
    renderer.toneMapping=THREE.LinearToneMapping;
    ambient.intensity=0;
    hemisphere.color.set(0xffffff);hemisphere.groundColor.set(rig.ground);
    hemisphere.position.fromArray(rig.direction);hemisphere.intensity=rig.broad;
    keyLight.color.set(0xffffff);fillLight.color.set(0xffffff);
    keyLight.position.fromArray(rig.direction);
    if(value==='balanced'){
      keyLight.position.set(-.65,.55,.8);fillLight.position.set(.65,.55,.8);
      rimLight.position.x=0;
    }
    keyLight.intensity=rig.key;fillLight.intensity=rig.fill;rimLight.intensity=rig.rim;
  }
  syncAppearance();select('.light-btn','light',value);markDirty();persist();
}
function setCompare(value){
  state.compare=value;
  if(value){
    state.settings.zoom=1;syncSliders();setView(state.view);
    $('reference-overlay').style.opacity=$('compare-opacity').value;
    toast('参考叠加已开启；拖动视图可返回自由旋转');
  }
  $('reference-overlay').style.display=value?'block':'none';
  $('compare-toggle').classList.toggle('active',value);$('compare-toggle').setAttribute('aria-pressed',String(value));
  shadow.visible=!value;
  markDirty();
}

function download(data,name,type){
  const blob=data instanceof Blob?data:new Blob([data],{type});
  const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download=name;link.click();
  setTimeout(()=>URL.revokeObjectURL(url),30000);return blob.size;
}
function joinFloatBuffers(first,second){
  const result=new Float32Array(first.length+second.length);result.set(first);result.set(second,first.length);return result;
}
function appendLashGeometry(headGeometry,lashData,materialIndex){
  const headCount=headGeometry.attributes.position.count,lashCount=lashData.positions.length/3;
  for(const [name,attribute] of Object.entries(headGeometry.attributes)){
    let added=name==='position'?lashData.positions:name==='normal'?lashData.normals:new Float32Array(lashCount*attribute.itemSize);
    if(name==='color')added.fill(1);
    headGeometry.setAttribute(name,new THREE.BufferAttribute(joinFloatBuffers(attribute.array,added),attribute.itemSize));
  }
  const headIndex=headGeometry.index.array,index=new Uint32Array(headIndex.length+lashData.index.length);
  index.set(headIndex);
  for(let i=0;i<lashData.index.length;i++)index[headIndex.length+i]=lashData.index[i]+headCount;
  headGeometry.setIndex(new THREE.BufferAttribute(index,1));
  headGeometry.addGroup(headIndex.length,lashData.index.length,materialIndex);
}
function prepareExportVertexColors(exportGeometry,materials){
  // glTF always multiplies COLOR_0 into baseColor. Three's vertexColors=false
  // is a shader setting and is not preserved by GLTFExporter. Neutralize the
  // unused colors for textured skin, eyes and lashes; keep oral vertex colors.
  const color=exportGeometry.getAttribute('color'),index=exportGeometry.index;
  if(!color)return;
  for(const group of exportGeometry.groups){
    if(materials[group.materialIndex]?.vertexColors)continue;
    for(let i=group.start;i<group.start+group.count;i++){
      const vertex=index?index.getX(i):i;color.setXYZ(vertex,1,1,1);
    }
  }
}
async function exportGLB(){
  if(!ready||exporting)return;
  if(!state.idleEnabled)stopReferencePreview();
  exporting=true;
  const freezeTime=performance.now();
  const button=$('export-obj');button.disabled=true;$('export-settings').disabled=true;$('inspector').inert=true;
  toast('正在生成包含眼部、睫毛与表情的 GLB…');
  let exportedGeometry,exportedMaterials,catchlightSnapshot,blinkSnapshot;
  try{
    if(eyesDirty)syncEyeAppearance();
    if(previewTurn&&!state.idleEnabled){previewTurn=0;neckDirty=true;}
    if(geometryDirty)updateGeometry();else if(neckDirty)updateNeckSurface();
    if(lashesDirty)updateLashes(true);
    const gazePose=gazeMotion.snapshot();
    const weights=currentReferenceWeights(),exportHeadPose={...appliedHeadPose};
    const gazeExport=gazeRig.exportState(state.gaze,gazePose);
    const exportLight=state.light;
    const reflectionBasis=catchlightBasis(gazePose);
    catchlightSnapshot=eyeAppearance.snapshotCatchlight(exportLight,reflectionBasis);
    const {GLTFExporter}=await import('./vendor/GLTFExporter.js');
    exportedGeometry=geometry.clone();
    const temp=restPositions.slice(),neutral={smile:0,mouthOpen:0,blink:0};
    sculpt(temp,neutral);
    const includeLashes=state.lashes.enabled&&lashGenerator.getTopology().vertexCount>0;
    const neutralLashes=includeLashes?lashGenerator.evaluate(temp):null;
    gazeRig.applyNative(temp,gazePose);
    const neutralPositions=surface.evaluate(headPoseRig.inHeadFrame(temp,temp),state.quality);
    exportedGeometry.setAttribute('position',new THREE.BufferAttribute(neutralPositions,3));
    exportedGeometry.setAttribute('normal',new THREE.BufferAttribute(surface.computeNormals(neutralPositions,state.quality),3));
    if(neutralLashes)appendLashGeometry(exportedGeometry,neutralLashes,skinMaterials.length);
    const targets=[],normalTargets=[];
    for(const name of referenceMorphNames){
      poseReference(temp,{[name]:1});
      const targetLashes=includeLashes?lashGenerator.evaluate(temp):null;
      gazeRig.applyNative(temp,gazePose);
      const targetPositions=surface.evaluate(headPoseRig.inHeadFrame(temp,temp),state.quality);
      const attr=new THREE.BufferAttribute(targetLashes?joinFloatBuffers(targetPositions,targetLashes.positions):targetPositions,3);attr.name=name;targets.push(attr);
      const targetNormals=surface.computeNormals(targetPositions,state.quality);
      const normalAttr=new THREE.BufferAttribute(targetLashes?joinFloatBuffers(targetNormals,targetLashes.normals):targetNormals,3);normalAttr.name=name;normalTargets.push(normalAttr);
    }
    exportedGeometry.morphAttributes.position=targets;
    exportedGeometry.morphAttributes.normal=normalTargets;
    exportedGeometry.morphTargetsRelative=false;
    blinkSnapshot=blinkAppearance.snapshot();
    exportedMaterials=(exportLight==='reference'?referenceMaterials:skinMaterials).map((material,index)=>{
      const copy=material.clone();
      if(blinkSnapshot&&index===0)copy.map=blinkSnapshot;
      if(catchlightSnapshot&&index>=4){
        if(exportLight==='reference')copy.map=catchlightSnapshot;
        else copy.emissiveMap=catchlightSnapshot;
      }
      return copy;
    });
    if(includeLashes)exportedMaterials.push((exportLight==='reference'?referenceLashMaterial:lashMaterial).clone());
    prepareExportVertexColors(exportedGeometry,exportedMaterials);
    const exported=new THREE.Mesh(exportedGeometry,exportedMaterials);
    exported.name='GNM_Bald_Reference';exported.userData={...mesh.userData,regionalShape:{...state.regionalShape},eyes:eyeAppearance.exportState(),gaze:gazeExport,profileDetailRefinement:fit.profileDetailRefinement,earNoseRefinement:fit.earNoseRefinement,headRefinement:fit.headRefinement,eyelashes:{...lashGenerator.getMetadata(),enabled:includeLashes,sharedHeadMorphWeights:true},totalTriangles:exportedGeometry.index.count/3,fit:fit.metrics||fit.summary||{},profileValidation:fit.profileValidation,jawSymmetry:fit.jawSymmetry,anatomyRefinement:fit.anatomyRefinement,profileContourRefinement:fit.profileContourRefinement,symmetricRefinement:fit.symmetricRefinement,surfaceCleanup:fit.surfaceCleanup,detailRefinement:fit.detailRefinement,faceRefinement:fit.faceRefinement,faceAnimationSymmetry:faceSymmetrySpec,referencePolicy:fit.referencePolicy,reference:fit.referenceFile||'reference.png',cavityLighting:'Material brightness is a snapshot of the current expression; browser cavity-light compensation is not a GLB animation.',license:'Apache-2.0; retain upstream notices for GNM and XR Blocks'};
    exported.userData.blinkAppearance={weight:blinkAppearance.weight.value,material:'snapshot of the current eyelid colour',lashes:'shared head morph weights'};
    exported.userData.skinAppearanceProvenance=fit.skinAppearanceProvenance;
    if(catchlightSnapshot)exported.userData.eyeCatchlight={basis:reflectionBasis,glbPolicy:EYE_CATCHLIGHT_GLB_POLICY};
    exported.userData.referenceStrengthCaps=referenceStrengthCaps;
    exported.userData.referenceBrowMaskFile='reference-brow-mask.bin';
    exported.userData.headPose={...state.headPose};
    exported.userData.headFollowCamera=state.headFollowCamera;
    exported.userData.appliedHeadPose=exportHeadPose;
    exported.userData.idleEnabled=state.idleEnabled;
    exported.position.copy(headAssembly.position);
    exported.quaternion.copy(headAssembly.quaternion);
    exported.updateMorphTargets();
    exported.morphTargetInfluences=referenceMorphNames.map(name=>weights[name]);
    const output=await new GLTFExporter().parseAsync(exported,{binary:true,onlyVisible:true});
    const bytes=download(output,'GNM-bald-head.glb','model/gltf-binary');
    geometryDirty=true;toast(`已导出 GLB · ${(bytes/1048576).toFixed(1)} MB · ${referenceNames.length} 个表情、2 个眉部校正形态`);
  }catch(error){console.error(error);toast(`导出失败：${error.message}`);}
  finally{
    const paused=performance.now()-freezeTime;
    idlePausedMs+=paused;
    if(previewStart!==null)previewStart+=paused;
    exportedGeometry?.dispose();exportedMaterials?.forEach(material=>material.dispose());catchlightSnapshot?.dispose();blinkSnapshot?.dispose();exporting=false;
    button.disabled=false;$('export-settings').disabled=false;
    $('inspector').inert=window.matchMedia('(max-width:980px)').matches&&!$('inspector').classList.contains('open');geometryDirty=true;
  }
}
function exportSettings(){
  if(!ready||exporting)return;
  if(!state.idleEnabled)stopReferencePreview();
  if(geometryDirty)updateGeometry();else if(neckDirty)updateNeckSurface();
  if(eyesDirty)syncEyeAppearance();
  if(lashesDirty)updateLashes(true);
  const basePose=state.headFollowCamera?headFollowMotion.pose:state.headPose;
  const exportPose=!state.idleEnabled&&previewTurn ? basePose : appliedHeadPose;
  const data={
    format:'gnm-bald-studio',version:3,model:'GNM Head 3.0',fitRevision,referenceStrengthCaps,
    skinAppearanceProvenance:fit.skinAppearanceProvenance,
    identity:Array.from(model.identity),baseExpression:fit.expression||[],
    blinkAppearance:{file:'blink-closed-lids.json',weight:blinkAppearance.weight.value},
    expressionPresetsFile:'expressions.json',closedSmileFile:'reference-smile.bin',referenceBlinkFile:'reference-blink-rim.bin',referenceBrowMaskFile:'reference-brow-mask.bin',cameras:fit.cameras,
    cameraConvention:fit.cameraConvention,referenceTilePixels:512,
    eyeTextureFile:fit.eyeTextureFile,eyeStudioTextureFile:fit.eyeStudioTextureFile,eyeAppearanceFile:fit.eyeAppearanceFile,
    eyeAppearance:eyeAppearance.exportState(),eyeGaze:gazeRig.exportState(state.gaze,gazeMotion.snapshot()),profileDetailRefinement:fit.profileDetailRefinement,earNoseRefinement:fit.earNoseRefinement,headRefinement:fit.headRefinement,eyelashGeometry:lashGenerator.getMetadata(),
    bindDisplacement:bindDisplacement?{
      units:'meters',applyBefore:'identity, expression and skinning; add to original GNM template',
      values:Array.from(bindDisplacement),
    }:null,
    blinkCorrective:blinkCorrective?{units:'meters',weight:'referenceMorphWeights.blink',applyAfter:'base GNM blink and lid closure; before local shape sliders',values:Array.from(blinkCorrective)}:null,
    ...state,appliedHeadPose:{...exportPose},referenceMorphWeights:currentReferenceWeights(),subdivision:mesh.userData.subdivision,
    fit:fit.aggregateMetrics||fit.metrics||fit.summary||{},surfaceMetrics:fit.surfaceMetrics,profileValidation:fit.profileValidation,jawSymmetry:fit.jawSymmetry,anatomyRefinement:fit.anatomyRefinement,profileContourRefinement:fit.profileContourRefinement,oralClearance:fit.oralClearance,
    reference:fit.referenceFile||'reference.png',referencePolicy:fit.referencePolicy,symmetricRefinement:fit.symmetricRefinement,surfaceCleanup:fit.surfaceCleanup,detailRefinement:fit.detailRefinement,faceRefinement:fit.faceRefinement,faceAnimationSymmetry:faceSymmetrySpec,source:'https://github.com/google/GNM',hasHair:false,hasScalpHair:false,hasEyelashes:state.lashes.enabled,
    archivedPresets:archivedPresets(),
  };
  download(JSON.stringify(data,null,2),'GNM-head-settings.json','application/json');toast('当前头型、表情和灯光参数已保存');
}
function setupInspectorTabs(){
  const tabs=Array.from($('inspector').querySelectorAll('[role=tab]'));
  function selectTab(selected){
    for(const tab of tabs){
      const active=tab===selected;
      tab.setAttribute('aria-selected',String(active));
      tab.tabIndex=active?0:-1;
      $(tab.getAttribute('aria-controls')).hidden=!active;
    }
  }
  tabs.forEach((tab,index)=>{
    tab.addEventListener('click',()=>selectTab(tab));
    tab.addEventListener('keydown',event=>{
      const next={ArrowLeft:(index+tabs.length-1)%tabs.length,ArrowRight:(index+1)%tabs.length,Home:0,End:tabs.length-1}[event.key];
      if(next===undefined)return;
      event.preventDefault();selectTab(tabs[next]);tabs[next].focus();
    });
  });
}

function syncReferenceControls(){
  const active=referenceNames.filter(name=>state.referenceWeights[name]>0);
  select('[data-pose]','pose',active.length>1?'mixed':active[0]??'neutral');
  for(const slider of document.querySelectorAll('[data-pose-weight]')){
    slider.value=Math.round(100*state.referenceWeights[slider.dataset.poseWeight]);
    const percent=slider.value+'%';
    slider.style.setProperty('--range-progress',percent);
    slider.setAttribute('aria-valuetext',percent);
    document.querySelector(`output[for="${slider.id}"]`).value=percent;
  }
  const play=$('pose-play');
  play.disabled=!active.length;
  play.textContent=previewStart===null?'循环预览':'停止预览';
  play.setAttribute('aria-pressed',String(previewStart!==null));
}
function stopReferencePreview(){
  if(previewStart===null)return;
  previewStart=null;previewWeight=1;previewBlink=1;geometryDirty=true;
  syncReferenceControls();
}
function chooseReference(name){
  deferIdle('expression');
  deferIdle('blink');
  stopReferencePreview();
  for(const key of referenceNames)state.referenceWeights[key]=key===name?1:0;
  syncSliders();geometryDirty=true;persist();
  $('model-status').textContent=name?'表情预览 · 本地保存':'已回到中立表情';
}
function setupUI(){
  $('idle-enabled').addEventListener('change',()=>{
    state.idleEnabled=$('idle-enabled').checked;
    persist();
  });
  const idleChannel=input=>input.dataset.head?'head':input.dataset.gaze?'gaze':
    input.dataset.poseWeight==='blink'?'blink':input.dataset.poseWeight?'expression':null;
  for(const input of document.querySelectorAll('[data-head],[data-gaze],[data-pose-weight]')){
    input.addEventListener('pointerdown',event=>{
      const channel=idleChannel(input);
      heldControls.set(event.pointerId,channel);
      deferIdle(channel);
    });
    input.addEventListener('input',()=>deferIdle(idleChannel(input)));
  }
  const release=event=>{
    const channel=heldControls.get(event.pointerId);
    if(channel)deferIdle(channel);
    heldControls.delete(event.pointerId);
  };
  window.addEventListener('pointerup',release);
  window.addEventListener('pointercancel',release);
  window.addEventListener('blur',()=>heldControls.clear());
  for(const id of ['hair-toggle','hair-enabled'])$(id)?.addEventListener('click',()=>{
    if(ready&&!exporting)setHairEnabled(!state.hairPreview.enabled);
  });
  $('hair-gust')?.addEventListener('click',()=>{if(hairSystem?.mesh.visible)hairSystem.gust();});
  $('hair-turn')?.addEventListener('click',()=>{
    if(hairSystem?.mesh.visible){if(state.compare)setCompare(false);hairSystem.turn();}
  });
  setupInspectorTabs();
  sculptPanel=mountSculptPanel($('regional-sculpt'),()=>state.regionalShape,values=>{
    if(!ready||exporting)return;
    state.regionalShape=values;
    geometryDirty=true;markDirty();persist();
  });
  document.querySelectorAll('.view-btn').forEach(b=>b.addEventListener('click',()=>setView(b.dataset.view)));
  document.querySelectorAll('.material-btn').forEach(b=>b.addEventListener('click',()=>setMaterial(b.dataset.material)));
  document.querySelectorAll('.light-btn').forEach(b=>b.addEventListener('click',()=>setLighting(b.dataset.light)));
  document.querySelectorAll('.quality-btn').forEach(b=>b.addEventListener('click',()=>setQuality(Number(b.dataset.quality))));
  document.querySelectorAll('.pupil-btn').forEach(b=>b.addEventListener('click',()=>{
    if(!ready||exporting)return;
    state.eyes.pupilType=b.dataset.pupil;
    if(state.eyes.pupilType==='reference')state.eyes.pupilScale=1;
    eyesDirty=true;syncSliders();setMaterial('skin');persist();$('model-status').textContent='眼部外观已调整 · 本地保存';
  }));
  document.querySelectorAll('.catchlight-btn').forEach(button=>button.addEventListener('click',()=>{
    if(!ready||exporting)return;
    state.eyes.catchlightType=button.dataset.catchlight;
    eyesDirty=true;syncSliders();setMaterial('skin');
    $('model-status').textContent='眼神光已调整 · 本地保存';
  }));
  document.querySelectorAll('.iris-btn').forEach(b=>b.addEventListener('click',()=>{
    if(!ready||exporting)return;
    state.eyes.irisColor=b.dataset.iris;eyesDirty=true;syncSliders();setMaterial('skin');persist();$('model-status').textContent='眼部外观已调整 · 本地保存';
  }));
  $('lash-enabled').addEventListener('change',()=>{
    if(!ready||exporting)return;
    state.lashes.enabled=$('lash-enabled').checked;lashesDirty=true;syncSliders();persist();
  });
  $('reset-eyes').addEventListener('click',()=>{
    if(!ready||exporting)return;
    state.eyes={...DEFAULT_EYE_OPTIONS};
    state.lashes={...DEFAULT_EYELASH_SETTINGS};eyesDirty=true;lashesDirty=true;
    syncSliders();setMaterial('skin');persist();toast('已还原照片眼部与默认睫毛');
  });
  $('gaze-follow').addEventListener('change',()=>{
    if(!ready||exporting)return;
    deferIdle('gaze');
    state.gaze.followCamera=$('gaze-follow').checked;syncSliders();persist();
    toast(state.gaze.followCamera?'目光将短暂停顿，再快速跟随镜头':'已回到手动视线');
  });
  $('head-follow').addEventListener('change',()=>{
    if(!ready||exporting)return;
    deferIdle('head');deferIdle('gaze');
    state.headFollowCamera=$('head-follow').checked;
    if(state.headFollowCamera){
      headFollowMotion.reset(state.headPose);
      state.gaze.followCamera=true;
    }
    neckDirty=true;syncSliders();persist();
  });
  $('head-center').addEventListener('click',()=>{
    if(!ready||exporting)return;
    deferIdle('head');
    state.headFollowCamera=false;state.headPose=normalizeHeadPose();neckDirty=true;
    syncSliders();persist();$('model-status').textContent='头部已回正 · 本地保存';
  });
  $('gaze-center').addEventListener('click',()=>{
    if(!ready||exporting)return;
    deferIdle('gaze');
    state.gaze={...DEFAULT_GAZE};syncSliders();persist();toast('目光正在回正');
  });
  document.addEventListener('visibilitychange',()=>{
    heldControls.clear();idleMotion.reset();
    gazeMotion.suspend();headFollowMotion.reset(headFollowMotion.pose);lastFrame=performance.now();
  });
  $('focus-eyes').addEventListener('click',focusEyes);
  $('focus-chin').addEventListener('click',focusChin);
  $('focus-jaw').addEventListener('click',focusJaw);
  document.querySelectorAll('[data-detail-view]').forEach(button=>button.addEventListener('click',()=>focusDetail(button.dataset.detailView)));
  document.querySelectorAll('input[type=range]:not([data-axis])').forEach(input=>input.addEventListener('input',()=>{
    if(!ready||exporting)return;
    const val=Number(input.value);
    if(input.dataset.hair){
      state.hairPreview[input.dataset.hair]=val;
      if(input.dataset.hair==='length')fitHair();
      if(hairSystem)hairSystem.groom.activeFor=3;
    }
    if(input.dataset.param){state.shape[input.dataset.param]=val;geometryDirty=true;$('model-status').textContent='头型已调整 · 本地保存';}
    if(input.dataset.poseWeight){
      state.referenceWeights[input.dataset.poseWeight]=val/100;
      if(referenceNames.every(name=>!state.referenceWeights[name]))stopReferencePreview();
      geometryDirty=true;
      $('model-status').textContent='表情组合 · 本地保存';
    }
    if(input.dataset.eye){
      state.eyes[input.dataset.eye]=val;
      if(input.dataset.eye==='pupilScale'&&state.eyes.pupilType==='reference')state.eyes.pupilType='round';
      eyesDirty=true;setMaterial('skin');$('model-status').textContent='眼部外观已调整 · 本地保存';
    }
    if(input.dataset.head){
      state.headPose=normalizeHeadPose({...state.headPose,[input.dataset.head]:val});
      neckDirty=true;$('model-status').textContent='头部朝向已调整 · 本地保存';
    }
    if(input.dataset.gaze){
      state.gaze=normalizeGaze({...state.gaze,[input.dataset.gaze]:val});
      $('model-status').textContent='视线已调整 · 本地保存';
    }
    if(input.dataset.lash){state.lashes[input.dataset.lash]=val;lashesDirty=true;$('model-status').textContent='睫毛已调整 · 本地保存';}
    if(input.dataset.setting){
      state.settings[input.dataset.setting]=val;
      renderer.toneMappingExposure=state.settings.exposure;
      if(skinMaterials)skinMaterials[0].roughness=state.settings.roughness;
      if(input.dataset.setting==='zoom'){
        internalCameraChange=true;camera.zoom=val;camera.updateProjectionMatrix();resize();controls.update();internalCameraChange=false;
      }
    }
    if(input.id==='compare-opacity')$('reference-overlay').style.opacity=String(val);
    syncSliders();markDirty();persist();
  }));
  $('rotate-toggle').addEventListener('click',()=>{
    if(!ready)return;
    if(state.compare)setCompare(false);
    state.rotate=!state.rotate;controls.autoRotate=state.rotate;
    $('rotate-toggle').classList.toggle('active',state.rotate);$('rotate-toggle').setAttribute('aria-pressed',String(state.rotate));markDirty();
  });
  $('compare-toggle').addEventListener('click',()=>ready&&setCompare(!state.compare));
  $('reset-view').addEventListener('click',()=>{state.settings.zoom=1;syncSliders();setView('front');persist();});
  $('reset-shape').addEventListener('click',()=>{
    state.regionalShape={};sculptPanel.clearHistory();
    for(const key of shapeKeys)state.shape[key]=0;
    syncSliders();geometryDirty=true;persist();$('model-status').textContent='参考头型已还原';toast('已还原参考头型');
  });
  document.querySelectorAll('[data-pose]').forEach(button=>button.addEventListener('click',()=>{
    if(ready&&!exporting)chooseReference(button.dataset.pose==='neutral'?null:button.dataset.pose);
  }));
  $('pose-play').addEventListener('click',()=>{
    if(!ready||exporting)return;
    if(previewStart!==null){stopReferencePreview();return;}
    previewStart=performance.now();previewWeight=0;previewBlink=0;geometryDirty=true;
    syncReferenceControls();
  });
  $('export-obj').addEventListener('click',exportGLB);
  $('export-settings').addEventListener('click',exportSettings);
  const narrow=window.matchMedia('(max-width:980px)');
  const updateInspectorAccess=()=>{$('inspector').inert=exporting||(narrow.matches&&!$('inspector').classList.contains('open'));};
  const toggleInspector=open=>{
    $('inspector').classList.toggle('open',open);
    $('inspector-toggle').setAttribute('aria-expanded',String(open));updateInspectorAccess();
    if(narrow.matches){
      if(open)$('inspector').querySelector('[role=tab][aria-selected=true]').focus();
      else $('inspector-toggle').focus();
    }
  };
  narrow.addEventListener('change',updateInspectorAccess);updateInspectorAccess();
  $('inspector-toggle').addEventListener('click',()=>toggleInspector(!$('inspector').classList.contains('open')));
  $('inspector-close')?.addEventListener('click',()=>toggleInspector(false));
  document.addEventListener('keydown',event=>{
    if(event.key==='Escape'){
      if(state.compare)setCompare(false);
      if($('inspector').classList.contains('open'))toggleInspector(false);
      return;
    }
    if(event.target.matches('input,textarea,select'))return;
    if(event.key==='r')setView('front');
    if(/^[1-6]$/.test(event.key))setView(views[Number(event.key)-1]);
  });
  syncSliders();
}

let fittedHairShape=null;
function fitHair(){
  if(!hairSystem?.mesh.visible)return;
  hairSystem.shadow.fit(geometry);
  const key=JSON.stringify([state.shape,state.regionalShape,state.hairPreview.length]);
  if(key===fittedHairShape)return;
  // Guides and collisions use the sculpted skull in its neutral expression.
  // The parent already supplies head rotation and the groom owns its dynamics.
  const skull=restPositions.slice();
  sculpt(skull,{smile:0,mouthOpen:0,blink:0});
  hairSystem.fit(skull,state.hairPreview.length);
  fittedHairShape=key;
}
function syncHairControls(){
  if(!$('hair-toggle')||!$('hair-enabled'))return;
  const enabled=state.hairPreview.enabled;
  $('hair-toggle').disabled=!ready;
  $('hair-toggle').setAttribute('aria-pressed',String(enabled));
  $('hair-enabled').checked=enabled;
  $('hair-enabled').disabled=!ready;
  for(const input of document.querySelectorAll('[data-hair],#hair-turn,#hair-gust'))input.disabled=!enabled||!hairSystem;
}
async function setHairEnabled(enabled){
  state.hairPreview.enabled=enabled;
  syncHairControls();persist();
  if(!enabled){
    if(hairSystem)hairSystem.mesh.visible=false;
    previewTurn=0;neckDirty=true;markDirty();return;
  }
  if(!hairSystem){
    if(hairLoading)return;
    hairLoading=true;
    try{
      const [{HairSystem},offsets,comb]=await Promise.all([
        import('./vendor/HairSystem.js'),
        fetch('./assets/center-part-offsets.bin').then(r=>{if(!r.ok)throw new Error('无法载入发型曲线');return r.arrayBuffer();}),
        fetch('./assets/center-part-comb.bin').then(r=>{if(!r.ok)throw new Error('无法载入分区发流');return r.arrayBuffer();})
      ]);
      if(!state.hairPreview.enabled)return;
      hairSystem=new HairSystem(model,restPositions,faceSymmetrySpec?.planeXMetres??0,new Float32Array(offsets),new Int16Array(comb));
      hairSystem.portraitLighting.value=state.light==='reference';
      headAssembly.add(hairSystem.mesh);
    }catch(error){
      state.hairPreview.enabled=false;persist();console.error(error);toast('发型加载失败，可再次点击中分披发重试');return;
    }finally{hairLoading=false;syncHairControls();}
  }
  hairSystem.mesh.visible=true;
  fitHair();hairSystem.reset();markDirty();
}

function deferIdle(channel){
  manualUntil[channel]=performance.now()+2000;
}
function updateIdle(time){
  if(!state.idleEnabled&&!idleMotion.enabled&&!idleMotion.fade&&idle===restingIdle)return;
  const blocked={};
  for(const channel of Object.keys(manualUntil))blocked[channel]=time<manualUntil[channel];
  for(const channel of heldControls.values())blocked[channel]=true;
  const cameraMoving=time-lastCameraChange<350;
  const weights=state.referenceWeights;
  blocked.head ||= state.headFollowCamera&&(!headTargetInRange||cameraMoving);
  blocked.gaze ||= state.gaze.followCamera&&(cameraMoving||(state.headFollowCamera&&!headTargetInRange));
  blocked.expression ||= Boolean(previewStart!==null||weights.smileClosed||weights.anger||weights.pride||weights.blink);
  blocked.blink ||= Boolean(previewStart!==null||weights.blink);
  const next=idleMotion.sample((time-idlePausedMs)/1000,state.idleEnabled&&!state.compare,blocked);
  if(next.headYaw!==idle.headYaw||next.headPitch!==idle.headPitch)neckDirty=true;
  if(referenceNames.some(name=>next[name]!==idle[name]))geometryDirty=true;
  idle=next;
}
function frame(time){
  requestAnimationFrame(frame);
  if(!ready || document.hidden || exporting)return;
  const delta=Math.min((time-lastFrame)/1000,.05);lastFrame=time;
  if(previewStart!==null){
    const elapsed=Math.max(0,time-previewStart);
    const hasExpression=state.referenceWeights.smileClosed||state.referenceWeights.anger||state.referenceWeights.pride;
    const weight=hasExpression?referenceWeightAt(elapsed):0;
    const blink=state.referenceWeights.blink?blinkWeightAt(elapsed):0;
    if(weight!==previewWeight||blink!==previewBlink){previewWeight=weight;previewBlink=blink;geometryDirty=true;}
  }
  if(eyesDirty)syncEyeAppearance();
  controls.update(delta);
  previousHeadRotation.copy(inverseHeadRotation);
  Object.assign(priorIdleHeadOffset,idleHeadOffset);
  camera.getWorldDirection(gazeDirection).negate();
  if(state.headFollowCamera&&!exporting){
    const target=cameraHeadTarget(gazeDirection),changedRange=headTargetInRange!==target.inRange;
    headTargetInRange=target.inRange;
    if(headFollowMotion.update(time/1000,target))neckDirty=true;
    if(neckDirty||changedRange)syncHeadControls();
  }
  if(hairSystem?.mesh.visible&&!exporting){
    const yaw=THREE.MathUtils.radToDeg(hairSystem.advanceTurn(delta));
    if(previewTurn!==yaw){previewTurn=yaw;neckDirty=true;}
  }
  updateIdle(time);
  if(geometryDirty)updateGeometry();
  else{
    if(neckDirty)updateNeckSurface();
    if(lashesDirty)updateLashes(true);
  }
  if(hairSystem?.mesh.visible){
    const body=headPoseRig.active?neckPositions:coarsePositions;
    if(hairSystem.update(delta,state.hairPreview.wind,headPoseRig.frame,body))markDirty();
  }
  updateGaze(time);
  if(sceneDirty){
    lightRig.quaternion.copy(camera.quaternion);
    // The head is the only shadow caster. Zoom and pan change the view
    // projection, while the directional lights follow only its rotation.
    if(renderer.shadowMap&&!directionalRig.quaternion.equals(camera.quaternion))renderer.shadowMap.needsUpdate=true;
    directionalRig.quaternion.copy(camera.quaternion);
    if(state.material==='skin')eyeAppearance.updateCatchlight(catchlightBasis(gazeMotion.snapshot()));
    renderer.render(scene,camera);sceneDirty=false;frameCount++;
  }
  if(time-frameStarted>1500){
    const fps=frameCount*1000/(time-frameStarted);
    $('fps').textContent=(state.rotate||activePointers||(hairSystem?.mesh.visible&&hairSystem.groom.activeFor>0))?`${Math.round(fps)} FPS`:renderer.isSoftwareRenderer?'兼容渲染':'';
    frameStarted=time;frameCount=0;
  }
}

async function start(){
  try{
    await initScene();setupUI();
    state.quality=renderer.isSoftwareRenderer||window.matchMedia('(max-width:980px)').matches?1:2;
    const fitResponse=fetch('./assets/fitted.json',{cache:'no-cache'}).then(r=>{if(!r.ok)throw new Error('拟合数据尚未准备完成');return r.json();});
    const loadField=async (file,ArrayType=Float32Array)=>{
      const response=await fetch('./assets/'+file);
      if(!response.ok)throw new Error('无法载入表情形态 '+file);
      return new ArrayType(await response.arrayBuffer());
    };
    [model,fit,expressions,closedSmile,referenceBlinkField,referenceBrowMask]=await Promise.all([
      loadCompressedModel(),fitResponse,fetch('./assets/expressions.json').then(r=>r.json()),
      loadField('reference-smile.bin'),loadField('reference-blink-rim.bin'),loadField('reference-brow-mask.bin',Int8Array),
    ]);
    if(referenceBlinkField.length!==model.numVertices*3 || referenceBrowMask.length!==model.numVertices)throw new Error('眨眼形态与模型拓扑不匹配');
    document.documentElement.style.setProperty('--reference-image',`url("${fitAsset(fit.referenceFile||'reference.png')}")`);
    progress(.74,'还原参考头型与镜像视角');
    await model.loadUvs('./assets/gnm_head_uvs.bin');
    if(fit.displacementFile){
      const response=await fetch(fitAsset(fit.displacementFile));if(!response.ok)throw new Error('无法载入形状修正数据');
      const displacement=new Float32Array(await response.arrayBuffer());
      if(displacement.length!==model.template.length)throw new Error('形状修正与模型拓扑不匹配');
      bindDisplacement=displacement;
      // Applied in bind space, preserving GNM's expression and joint pipeline.
      model.template=Float32Array.from(model.template,(v,i)=>v+displacement[i]);
    }
    model.setIdentityVector(fit.identity);
    model.setExpressionVector(fit.expression||new Float32Array(model.expressionDim));
    if(fit.faceSymmetryFile){
      const response=await fetch(fitAsset(fit.faceSymmetryFile));
      if(!response.ok)throw new Error('无法载入脸部对称数据');
      faceSymmetrySpec=await response.json();
      faceSymmetry=new SymmetricDeformation(model,faceSymmetrySpec);
    }
    if(fit.blinkCorrectiveFile){
      const response=await fetch(fitAsset(fit.blinkCorrectiveFile));
      if(!response.ok)throw new Error('无法载入眼睑修正数据');
      blinkCorrective=new Float32Array(await response.arrayBuffer());
      if(blinkCorrective.length!==model.numVertices*3)throw new Error('眼睑修正与模型拓扑不匹配');
    }
    fitRevision=await resolveFitRevision();
    progress(.86,'载入参考肤色与表面细节');
    const loader=new THREE.TextureLoader(), appearance=fit.skinAppearanceProvenance;
    const textureFiles=[fit.textureFile||'skin-reference.jpg'];
    if(appearance?.normalFile&&appearance.roughnessFile)textureFiles.push(appearance.normalFile,appearance.roughnessFile);
    [refTexture,skinNormalMap,skinRoughnessMap]=await Promise.all(textureFiles.map(file=>loader.loadAsync(fitAsset(file))));
    refTexture.colorSpace=THREE.SRGBColorSpace;
    for(const texture of [refTexture,skinNormalMap,skinRoughnessMap]){
      if(texture)texture.anisotropy=Math.min(8,renderer.capabilities.getMaxAnisotropy());
    }
    blinkAppearance=await loadBlinkAppearance(refTexture,fitAsset);
    const imageLoader=new THREE.ImageLoader();
    const [referenceEyeImage,studioEyeImage,eyeMetadata]=await Promise.all([
      imageLoader.loadAsync(fitAsset(fit.eyeTextureFile||'eye-reference.png')),
      imageLoader.loadAsync(fitAsset(fit.eyeStudioTextureFile||fit.eyeTextureFile||'eye-reference.png')),
      fetch(fitAsset(fit.eyeAppearanceFile||'eye-reference.json')).then(r=>{if(!r.ok)throw new Error('无法载入眼部数据');return r.json();}),
    ]);
    eyeAppearance=new EyeAppearance({referencePixels:imagePixels(referenceEyeImage),studioPixels:imagePixels(studioEyeImage),metadata:eyeMetadata,anisotropy:refTexture.anisotropy});
    eyeAppearance.drawCatchlightPreviews(document.querySelectorAll('.catchlight-btn'));
    eyeTexture=eyeAppearance.textures.reference;
    restorePreferences();sculptPanel.refresh();
    const inspection=new URLSearchParams(location.search).get('inspect');
    if(inspection==='profile-shading'||inspection==='perioral-shading'){
      state.view=inspection==='profile-shading'?'left':'front';
      state.material=inspection==='profile-shading'?'clay':'skin';
      state.light='side';
      state.hairPreview.enabled=false;
    }
    syncEyeAppearance();
    progress(.95,'生成高精度曲面');
    await new Promise(resolve=>requestAnimationFrame(resolve));
    makeMesh();
    ready=true;setMaterial(state.material);setLighting(state.light);syncSliders();
    syncHairControls();if(state.hairPreview.enabled)setHairEnabled(true);
    renderer.toneMappingExposure=state.settings.exposure;skinMaterials[0].roughness=state.settings.roughness;
    if(inspection==='perioral-shading')focusDetail(inspection);
    else setView(state.view);
    const hasLocalEdits=state.headFollowCamera||state.headPose.yaw||state.headPose.pitch||Object.values(state.referenceWeights).some(value=>value>0)||Object.keys(state.regionalShape).length>0||[...Object.values(state.shape),...Object.values(state.expression)].some(value=>value!==0);
    $('model-status').textContent=hasLocalEdits?'本地头型与表情已恢复':'参考头雕已载入';
    $('loading').style.display='none';
    progress(1,'就绪');
    if(presetRecoveryNotice)toast(presetRecoveryNotice);
    requestAnimationFrame(frame);
  }catch(error){
    console.error(error);
    $('model-status').textContent='模型加载未完成';
    progress(0,error.message||'加载失败，请刷新重试');
    const retry=document.createElement('button');retry.className='button button-primary';retry.textContent='重新加载';retry.onclick=()=>location.reload();$('loading').appendChild(retry);
  }
}
start();
