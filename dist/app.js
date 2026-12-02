import {RegionalSculpt,readSculptValues} from './vendor/RegionalSculpt.js';
import {mountSculptPanel} from './vendor/RegionalSculptPanel.js';
import {ReferenceExpressions,referenceNames,referenceWeightAt,mixReferenceWeights} from './vendor/ReferenceExpressions.js';
import * as THREE from './vendor/three.module.js';
import {OrbitControls} from './vendor/OrbitControls.js';
import {parseContainer, GNMHeadModel, fetchWithProgress} from './vendor/GNMModel.js';
import {SubdivisionSurface} from './vendor/SubdivisionSurface.js';
import {EyeAppearance} from './vendor/EyeAppearance.js?v=12';
import {EyelashGeometry, DEFAULT_EYELASH_SETTINGS, EYELASH_MATERIAL, normalizeEyelashSettings} from './vendor/EyelashGeometry.js?v=13';
import {SymmetricDeformation} from './vendor/SymmetricDeformation.js?v=13';
import {EyeGazeRig,GazeMotion,DEFAULT_GAZE,normalizeGaze,orthographicGaze} from './vendor/EyeGaze.js?v=2026-12-03-tracking-range';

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
  referenceWeights:{smileClosed:0,anger:0,pride:0},
  eyes:{pupilType:'reference',pupilScale:1,irisColor:'reference'},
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
let surface, coarsePositions, coarseColors, bindDisplacement, blinkCorrective;
let faceSymmetry=null, faceSymmetrySpec=null;
let regionalSculpt,sculptPanel;
let referenceRig,closedSmile,previewStart=null,previewWeight=1;
let headAssembly,hairSystem,hairLoading;
let eyeAppearance, lashGenerator, lashMesh, lashMaterial, referenceLashMaterial;
let gazeRig, gazeMotion=new GazeMotion(), lastGazeLabel=0;
const gazeDirection=new THREE.Vector3();
let eyesDirty=false, lashesDirty=false, exporting=false;
let sceneDirty=true, geometryDirty=true, lastFrame=0, viewportSquare=512;
let hemisphere, ambient, keyLight, fillLight, rimLight, shadow, eyeCenters, irisCenters;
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
  try {localStorage.setItem(STORAGE,JSON.stringify({schema:STORAGE_SCHEMA,fitRevision,regionalShape:state.regionalShape,shape:state.shape,expression:state.expression,referenceWeights:state.referenceWeights,eyes:state.eyes,gaze:state.gaze,lashes:state.lashes,hairPreview:state.hairPreview,settings:state.settings,material:state.material,light:state.light,quality:state.quality}));} catch{}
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
    state.hairPreview.enabled=saved.hairPreview?.enabled===true;
    restore('hairPreview','wind',-1.8,1.8);restore('hairPreview','length',.72,1.12);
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
    if(saved.eyes&&typeof saved.eyes==='object'){
      if(['reference','round','vertical','horizontal'].includes(saved.eyes.pupilType))state.eyes.pupilType=saved.eyes.pupilType;
      if(saved.eyes.irisColor==='reference'||/^#[0-9a-f]{6}$/i.test(saved.eyes.irisColor||''))state.eyes.irisColor=saved.eyes.irisColor;
      restore('eyes','pupilScale',.6,1.6);
      if(state.eyes.pupilType==='reference')state.eyes.pupilScale=1;
    }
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
function syncSliders(){
  document.querySelectorAll('input[type=range]:not([data-axis])').forEach(input=>{
    const key=input.dataset.param||input.dataset.setting||input.dataset.eye||input.dataset.lash||input.dataset.gaze||input.dataset.hair;
    const group=input.dataset.param?state.shape:input.dataset.setting?state.settings:input.dataset.eye?state.eyes:input.dataset.lash?state.lashes:input.dataset.gaze?state.gaze:input.dataset.hair?state.hairPreview:null;
    if(group) input.value=group[key];
    const output=document.querySelector(`output[for="${input.id}"]`);
    if(output) output.value=input.dataset.gaze?`${Number(input.value).toFixed(1)}°`:Number(input.value).toFixed(2);
    const fraction=(Number(input.value)-Number(input.min))/(Number(input.max)-Number(input.min));
    input.style.setProperty('--range-progress',`${fraction*100}%`);
  });
  select('.pupil-btn','pupil',state.eyes.pupilType);
  syncReferenceControls();
  select('.iris-btn','iris',state.eyes.irisColor);
  $('lash-enabled').checked=state.lashes.enabled;
  $('lash-controls').setAttribute('aria-disabled',String(!state.lashes.enabled));
  document.querySelectorAll('[data-lash]').forEach(input=>input.disabled=!state.lashes.enabled);
  $('gaze-follow').checked=state.gaze.followCamera;
  document.querySelectorAll('[data-gaze]').forEach(input=>input.disabled=state.gaze.followCamera);
  $('gaze-manual').setAttribute('aria-disabled',String(state.gaze.followCamera));
}
function syncFitSummary(){
  const symmetry=fit.jawSymmetry;
  if(fit.comparisonFile==='cheek-perioral.json'){
    $('fit-info').textContent='面颊与口周精修';
    $('fit-info').title='在原侧光下修顺眼下至面颊、唇周至下巴的曲面过渡。';
    $('fit-contour').textContent='面部曲面 · 双侧对称';
    $('fit-contour').title='切换正面与左前白模，查看颊部及唇下沟的起伏。';
    return;
  }
  if(fit.headRefinement?.version===29){
    $('fit-info').textContent='正面颈侧轮廓精修';
    $('fit-info').title='按正面原图修整两侧颈缘的宽度和弧线。';
    $('fit-contour').textContent='正面颈缘 · 双侧镜像';
    $('fit-contour').title='在正面白模下查看下颌下方至颈根的轮廓。';
    return;
  }
  if(fit.headRefinement?.version===28){
    $('fit-info').textContent='鼻孔孔缘精修';
    $('fit-info').title='底视图查看双侧鼻孔圆弧。';
    $('fit-contour').textContent='底视椭圆 · 侧面孔角收窄';
    $('fit-contour').title='侧面查看靠脸一端的开口，底面查看鼻小柱两侧的弧线。';
    return;
  }
  if(fit.headRefinement?.version===27){
    $('fit-info').textContent='前颈至胸口侧影';
    $('fit-info').title='按左侧原图修顺喉部中央与颈根前缘。';
    $('fit-contour').textContent='左侧轮廓 · 平顺前颈';
    $('fit-contour').title='切换左侧视角查看前颈弧线与胸口转折。';
    return;
  }
  if(fit.headRefinement?.version===26){
    $('fit-info').textContent='颈部与上胸精修';
    $('fit-info').title='按四个固定视角调整颈根宽度、前颈位置和皮肤色调。';
    $('fit-contour').textContent='颈肩轮廓 · 上胸肤色';
    $('fit-contour').title='侧面查看前颈到上胸的过渡，正面查看颈根与锁骨区。';
    return;
  }
  if(fit.headRefinement?.version===23){
    $('fit-info').textContent='鼻孔后缘精修';
    $('fit-info').title='双侧鼻孔靠脸的一端向鼻尖方向收短。';
    $('fit-contour').textContent='侧面开口收短 · 双侧镜像';
    $('fit-contour').title='切换左侧或右侧视角查看鼻孔后端。';
    return;
  }
  if([22,24].includes(fit.headRefinement?.version)){
    $('fit-info').textContent='耳下颊缘与侧颈精修';
    $('fit-info').title='按正面照片修整耳垂与面颊的交接，平顺耳下方的侧颈隆起。';
    $('fit-contour').textContent='正面轮廓 · 侧颈曲面';
    $('fit-contour').title='正面查看耳下转折，切换左侧或耳背视角，用白模侧光观察颈部过渡。';
    return;
  }
  if(fit.headRefinement?.version===21){
    $('fit-info').textContent='鼻孔侧面精修';
    $('fit-info').title='局部收顺鼻孔后缘，并调整浅层内壁的明暗过渡。';
    $('fit-contour').textContent='双侧镜像 · 鼻翼轮廓保留';
    $('fit-contour').title='切换左侧、左前及右侧视图可查看孔缘。';
    return;
  }
  if(fit.headRefinement?.version===20){
    $('fit-info').textContent='耳下至下巴 · 下颌线精修';
    $('fit-info').title='依据正面、左前和左侧照片，修整下颌角到下巴的过渡。';
    $('fit-contour').textContent='左前与侧面 · 双侧镜像';
    $('fit-contour').title='切换左前、左侧和侧光白模，可查看耳下颌缘与颈部的转折。';
    return;
  }
  if(fit.headRefinement?.version===19){
    $('fit-info').textContent='正面下颌线精修';
    $('fit-info').title='按正面照片对齐嘴角下方至下巴两侧的轮廓。';
    $('fit-contour').textContent='双侧镜像 · 下巴圆弧过渡';
    $('fit-contour').title='切换正面白模与侧光，可查看颌缘向下巴过渡的曲线。';
    return;
  }
  if(fit.headRefinement?.version>=18){
    $('fit-info').textContent='侧面眼位校准 · 内眼角精修';
    $('fit-info').title='依据原左侧照片校准双眼位置，修顺内眼角过渡，并同步调整闭眼时的连接。';
    $('fit-contour').textContent='鼻孔轮廓精修 · 双侧镜像';
    $('fit-contour').title='保留鼻梁、鼻尖和鼻翼外形，收顺鼻孔开口及鼻底过渡；可切换白模与鼻底斜视检查。';
    return;
  }
  if(fit.headRefinement?.version>=17){
    $('fit-info').textContent='正面耳垂连接 · 双侧曲线同步';
    $('fit-info').title='依据正面照片收顺耳垂底部回接头部的凹口，保留耳垂厚度和连续过渡，双耳保持镜像。';
    $('fit-contour').textContent='耳根转折精修 · 真实网格';
    $('fit-contour').title='可切换正面白模和左右耳特写，检查耳垂底部弧线与耳根附着曲线。';
    return;
  }
  if(fit.headRefinement){
    $('fit-info').textContent='耳旁与眼白修复 · 耳垂曲线精修';
    $('fit-info').title='修顺耳旁头皮色带和眼白杂色；依正面图调整下耳垂与头部的连接曲线，左右保持镜像。';
    $('fit-contour').textContent='正面耳垂 · 停顿后快速追视';
    $('fit-contour').title='从正面和左右耳特写检查耳垂过渡；查看眼部并开启目光跟随镜头，观察短暂停留后快速转眼的节奏。';
    return;
  }
  if(fit.earNoseRefinement){
    $('fit-info').textContent='耳廓明暗对齐 · 耳根与鼻翼精修';
    $('fit-info').title='耳部肤色和明暗与真实耳廓曲面重新对应，圆顺耳垂至脸部的连接以及鼻孔口缘；双侧保持镜像。';
    $('fit-contour').textContent='耳部侧面与背面 · 鼻底白模检查';
    $('fit-contour').title='皮肤、白模、表情与导出共用同一几何；可从耳部特写、耳背和鼻底斜视查看连接过渡。';
    return;
  }
  if(fit.profileDetailRefinement){
    $('fit-info').textContent='侧面精修 · 对称颈肩 · 自然视线';
    $('fit-info').title='以原左侧照片精修鼻唇、下巴到颈部及双耳真实轮廓；眼球位置与颈肩形态同步校准。';
    $('fit-contour').textContent='白模查看几何 · 眼部可调视线';
    $('fit-contour').title='视线在有限转角内平缓运动，跟随镜头带有短暂延迟；左右脸保持同一镜像几何约束。';
    return;
  }
  if(fit.faceRefinement){
    $('fit-info').textContent='左前轮廓拟合 · 全脸对称平顺';
    $('fit-info').title='以左前照片约束脸型，平顺额头、颞部、脸颊和下颌的异常凹凸；两侧眼睑、嘴唇和眼球同步镜像。';
    $('fit-contour').textContent='白模检查全脸 · 侧光检查曲面';
    $('fit-contour').title='同一真实网格用于肤色、白模、表情与导出；眼睑、唇线及鼻孔保留自然折线。';
    return;
  }
  if(fit.detailRefinement){
    $('fit-info').textContent='下巴与耳缘精修 · 眼部匹配';
    $('fit-info').title='下巴肤色连续衔接，耳朵上缘按同一侧镜像；虹膜、眼白和睫毛依据原正面参考图校准。';
    $('fit-contour').textContent='查看眼部、耳部特写与下巴底面';
    $('fit-contour').title='所有视角共用同一网格与贴图。可切换肤色、白模，或在表情面板查看眉眼和嘴角的动作。';
    return;
  }
  if(fit.surfaceCleanup){
    $('fit-info').textContent='双耳镜像 · 耳后与鼻底精修';
    $('fit-info').title='耳廓、耳背和耳根采用成对镜像曲面；清理耳后与鼻孔的旧贴图轮廓，修整颌下肤色过渡。';
    $('fit-contour').textContent='可检查耳背、下巴底面与鼻底斜视';
    $('fit-contour').title='下方快捷视角使用固定观察距离与俯仰角。左右检查视角关于模型对称平面镜像；肤色与白模可分别检查贴图和真实曲面。';
    return;
  }
  if(fit.symmetricRefinement){
    const refinement=fit.symmetricRefinement;
    $('fit-info').textContent='下巴精修 · 鼻耳对称';
    $('fit-info').title='下巴依据左侧参考精修；鼻部核心左右对称；耳朵以正面照片画面左耳为标准。';
    const error=refinement.leftChinContourRMSEPx;
    $('fit-contour').textContent=Number.isFinite(error)?`左侧下巴轮廓 ${error.toFixed(2)} px · 右侧及右前采用镜像参考`:'右侧与右前参考均来自左侧镜像';
    $('fit-contour').title='在 512 × 512 原左侧照片的固定轮廓样本上测量。右侧镜像不作为独立照片重复计权；数值不是全图像素误差，手工调整后不会自动重算。';
    return;
  }
  if(fit.profileContourRefinement){
    const profile=fit.profileContourRefinement.targetedProfile;
    $('fit-info').textContent='左侧轮廓精修 · 左右同步';
    $('fit-info').title='依据左侧 90° 照片精修下巴、颌下与颈部衔接，左右两侧同步调整；可切换白模及下颌正视检查。';
    $('fit-contour').textContent=`左侧下脸 ${profile.leftRMSE.toFixed(2)} px · 对称误差 ${symmetry.pairedSurfaceRmseMm.toFixed(2)} mm`;
    $('fit-contour').title=`${profile.definition}。对称误差沿用固定下颌区域与面积权重，数值对应中性参考头型；手工调整后不会自动重算。`;
    return;
  }
  if(fit.anatomyRefinement){
    $('fit-info').textContent='耳鼻精修 · 曲面与局部肤色';
    $('fit-info').title='耳垂与耳内褶皱、鼻孔边缘与内壁经过局部修整；可用下方特写按钮切换肤色和白模检查。';
    $('fit-contour').textContent=`下颌局部对称误差：${symmetry.pairedSurfaceRmseMm.toFixed(2)} mm`;
    $('fit-contour').title=`${symmetry.metricDefinition}。数值对应中性参考头型，手工调整后不会自动重算。`;
    return;
  }
  if(symmetry){
    $('fit-info').textContent='下颌镜像 · 以正视图左侧为基准';
    $('fit-info').title='采用正视图中画面左侧的下颌轮廓，镜像到右侧，并平滑衔接下巴中线、脸颊和颈部。';
    $('fit-contour').textContent=`下颌局部对称误差：${symmetry.pairedSurfaceRmseMm.toFixed(2)} mm`;
    $('fit-contour').title=`${symmetry.metricDefinition}。数值对应中性参考头型的二级曲面，手工调整后不会自动重算；它不是全脸对称误差或照片拟合误差。`;
    return;
  }
  const local=fit.profileValidation;
  if(local?.jawNeck&&local?.lipSeam){
    $('fit-info').textContent=`颏颈轮廓：左 ${local.jawNeck.leftRMSE.toFixed(2)} / 右 ${local.jawNeck.rightRMSE.toFixed(2)} px`;
    $('fit-info').title=`${local.referenceTilePixels} × ${local.referenceTilePixels} 参考图，${local.surfaceLevel===2?'二级':'一级'}曲面。${local.jawNeck.definition}。数值对应中性参考头型，手工调整后不会自动重算。`;
    $('fit-contour').textContent=`唇缝纵向：最差视角 ${local.lipSeam.worstViewRMSE.toFixed(2)} px`;
    $('fit-contour').title=`正面、左右侧面和两个斜侧面分别测量唇缝，再取五个视角 RMSE 的最大值。${local.lipSeam.definition}。完整各视角结果随参数导出。`;
    return;
  }
  const metric=Array.isArray(fit.metrics)?Math.sqrt(fit.metrics.reduce((sum,m)=>sum+(m.landmark_rmse_px**2)*m.count,0)/fit.metrics.reduce((sum,m)=>sum+m.count,0)):(fit.metrics?.landmark_rmse_px??fit.metrics?.landmarkRmsePx??fit.landmark_rmse_px);
  const count=fit.aggregateMetrics?.landmark_count;
  $('fit-info').textContent=typeof metric==='number'?`预设关键点误差 ${metric.toFixed(2)} px${count?` · ${count} 点`:''}`:'六视角形状拟合 · 参考图纹理';
  $('fit-info').title='512 × 512 参考下，一级曲面固定标注集的重投影均方根误差。数值对应初始参考预设，手工调整后不会自动重算。二级曲面的独立结果保存在参数文件中；它不是全图像素误差。';
  const contour=fit.aggregateMetrics?.silhouette_rmse_px;
  $('fit-contour').textContent=typeof contour==='number'?`轮廓误差 ${contour.toFixed(2)} px · 512 px 参考`:'六视角联合求解 · 共享头型参数';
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
  } catch {
    const {CanvasMeshRenderer}=await import('./vendor/SoftwareRenderer.js');
    renderer=new CanvasMeshRenderer();
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
  renderer.outputColorSpace=THREE.SRGBColorSpace;
  renderer.toneMapping=THREE.ACESFilmicToneMapping;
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
    if(!internalCameraChange && state.compare) setCompare(false);
    if(!internalCameraChange && ready){
      $('view-name').textContent='自由视角';
      document.querySelectorAll('.view-btn').forEach(b=>{b.classList.remove('active');b.setAttribute('aria-pressed','false');});
    }
  });
  renderer.domElement.addEventListener('pointerdown',()=>activePointers++);
  window.addEventListener('pointerup',()=>activePointers=Math.max(0,activePointers-1));
  renderer.domElement.addEventListener('webglcontextlost',event=>{
    event.preventDefault(); ready=false;
    $('loading').style.display='flex';
    progress(0,'图形上下文已中断，请刷新页面恢复模型。');
  });
  ambient=new THREE.AmbientLight(0xffffff,1.25);
  hemisphere=new THREE.HemisphereLight(0xe4e9f5,0x8c817a,.65);
  keyLight=new THREE.DirectionalLight(0xfff3eb,2.0);
  keyLight.position.set(-.45,.75,1.0);
  fillLight=new THREE.DirectionalLight(0xe1eaff,.9);
  fillLight.position.set(.6,.38,.6);
  rimLight=new THREE.DirectionalLight(0xffffff,1.6);
  rimLight.position.set(.2,.55,-.7);
  scene.add(ambient,hemisphere,keyLight,fillLight,rimLight);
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
  regionalSculpt=new RegionalSculpt(model,restPositions,faceSymmetrySpec);
  referenceRig=new ReferenceExpressions(regionalSculpt,restPositions,closedSmile);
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
function applyGazeSurface(){
  if(!gazeRig?.cache)return;
  gazeRig.applySurface(positions,geometry.attributes.normal.array,gazeMotion.snapshot());
  geometry.attributes.position.needsUpdate=true;geometry.attributes.normal.needsUpdate=true;
  markDirty();
}
function captureGazeSurface(){
  gazeRig.capture(coarsePositions,surface.getTopology(state.quality),positions,geometry.attributes.normal.array);
  applyGazeSurface();
}
function updateGaze(time){
  if(!gazeRig||exporting)return;
  const target=state.gaze.followCamera
    ?orthographicGaze(camera.getWorldDirection(gazeDirection).negate())
    :{...state.gaze,vergence:0};
  if(gazeMotion.update(time/1000,target))applyGazeSurface();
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
    $('eye-info').textContent='瞳孔与虹膜设置随模型导出；立体睫毛已关闭。';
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
  lashMesh.material=state.material==='skin'?(state.light==='reference'?referenceLashMaterial:lashMaterial):state.material==='wire'?lashMaterial:clayMaterial;
  lashMesh.userData.settings={...state.lashes};lashMesh.userData.lashCount=data.lashCount;
  $('eye-info').textContent=`${data.lashCount} 根立体睫毛 · 随眼睑运动，与模型一起导出。`;
  lashesDirty=false;markDirty();
}

function focusEyes(){
  if(!ready||exporting)return;
  if(state.compare)setCompare(false);
  state.settings.zoom=2.5;
  setView('front');setMaterial('skin');syncSliders();persist();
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
  const nextPositions=surface.evaluate(coarsePositions,state.quality);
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
function sculpt(out,expressionValues=state.expression,referenceWeights=null,envelope=1){
  const p=state.shape;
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
  if(referenceWeights && envelope){
    for(const [name,weight] of Object.entries(referenceWeights))referenceRig.apply(out,name,weight*envelope);
  }
  faceSymmetry?.apply(out,restPositions);
  if(state.regionalShape && Object.keys(state.regionalShape).length) regionalSculpt.apply(out,state.regionalShape);
}
function poseHead(){
  coarsePositions.set(restPositions);
  sculpt(coarsePositions,state.expression,mixReferenceWeights(state.referenceWeights),previewWeight);
}
function updateGeometry(){
  poseHead();
  fitHair();
  surface.evaluate(coarsePositions,state.quality,positions);
  geometry.attributes.position.needsUpdate=true;
  surface.computeNormals(positions,state.quality,geometry.attributes.normal.array);geometry.attributes.normal.needsUpdate=true;
  geometry.computeBoundingSphere();
  updateCavityLighting();
  updateLashes(lashesDirty);
  captureGazeSurface();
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
  if(hairSystem)hairSystem.portraitLighting.value=state.light==='reference';
  $('setting-exposure').disabled=photo;
  $('setting-roughness').disabled=photo;
}
function setLighting(value){
  state.light=value;
  keyLight.color.set(0xfff3eb);fillLight.color.set(0xe1eaff);
  fillLight.position.set(.6,.38,.6);rimLight.position.set(.2,.55,-.7);
  if(value==='balanced'){
    ambient.intensity=1.25;hemisphere.intensity=.65;keyLight.intensity=1.5;fillLight.intensity=1.5;rimLight.intensity=.8;
    keyLight.color.set(0xffffff);fillLight.color.set(0xffffff);
    keyLight.position.set(-.65,.55,.8);fillLight.position.set(.65,.55,.8);rimLight.position.set(0,.55,-.7);
  } else if(value==='soft'){
    ambient.intensity=1.65;hemisphere.intensity=.45;keyLight.intensity=1.25;fillLight.intensity=.85;rimLight.intensity=.8;
    keyLight.position.set(-.45,.7,1.0);
  } else if(value==='side'){
    ambient.intensity=.45;hemisphere.intensity=.35;keyLight.intensity=3.0;fillLight.intensity=.15;rimLight.intensity=1.3;
    keyLight.position.set(-1,.55,.4);
  } else {
    ambient.intensity=1.25;hemisphere.intensity=.65;keyLight.intensity=2;fillLight.intensity=.9;rimLight.intensity=1.6;
    keyLight.position.set(-.45,.75,1.0);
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
  stopReferencePreview();
  exporting=true;
  const button=$('export-obj');button.disabled=true;$('export-settings').disabled=true;$('inspector').inert=true;
  toast('正在生成包含眼部、睫毛与表情的 GLB…');
  let exportedGeometry,exportedMaterials;
  try{
    if(eyesDirty)syncEyeAppearance();
    if(geometryDirty)updateGeometry();
    if(lashesDirty)updateLashes(true);
    const gazePose=gazeMotion.snapshot();
    const gazeExport=gazeRig.exportState(state.gaze,gazePose);
    const {GLTFExporter}=await import('./vendor/GLTFExporter.js');
    exportedGeometry=geometry.clone();
    const temp=restPositions.slice(),neutral={smile:0,mouthOpen:0,blink:0};
    sculpt(temp,neutral);
    const includeLashes=state.lashes.enabled&&lashGenerator.getTopology().vertexCount>0;
    const neutralLashes=includeLashes?lashGenerator.evaluate(temp):null;
    gazeRig.applyNative(temp,gazePose);
    const neutralPositions=surface.evaluate(temp,state.quality);
    exportedGeometry.setAttribute('position',new THREE.BufferAttribute(neutralPositions,3));
    exportedGeometry.setAttribute('normal',new THREE.BufferAttribute(surface.computeNormals(neutralPositions,state.quality),3));
    if(neutralLashes)appendLashGeometry(exportedGeometry,neutralLashes,skinMaterials.length);
    const targets=[],normalTargets=[];
    for(const name of referenceNames){
      temp.set(restPositions);
      sculpt(temp,neutral,{[name]:1});
      const targetLashes=includeLashes?lashGenerator.evaluate(temp):null;
      gazeRig.applyNative(temp,gazePose);
      const targetPositions=surface.evaluate(temp,state.quality);
      const attr=new THREE.BufferAttribute(targetLashes?joinFloatBuffers(targetPositions,targetLashes.positions):targetPositions,3);attr.name=name;targets.push(attr);
      const targetNormals=surface.computeNormals(targetPositions,state.quality);
      const normalAttr=new THREE.BufferAttribute(targetLashes?joinFloatBuffers(targetNormals,targetLashes.normals):targetNormals,3);normalAttr.name=name;normalTargets.push(normalAttr);
    }
    exportedGeometry.morphAttributes.position=targets;
    exportedGeometry.morphAttributes.normal=normalTargets;
    exportedGeometry.morphTargetsRelative=false;
    exportedMaterials=(state.light==='reference'?referenceMaterials:skinMaterials).map(material=>material.clone());
    if(includeLashes)exportedMaterials.push((state.light==='reference'?referenceLashMaterial:lashMaterial).clone());
    prepareExportVertexColors(exportedGeometry,exportedMaterials);
    const exported=new THREE.Mesh(exportedGeometry,exportedMaterials);
    exported.name='GNM_Bald_Reference';exported.userData={...mesh.userData,regionalShape:{...state.regionalShape},eyes:eyeAppearance.exportState(),gaze:gazeExport,profileDetailRefinement:fit.profileDetailRefinement,earNoseRefinement:fit.earNoseRefinement,headRefinement:fit.headRefinement,eyelashes:{...lashGenerator.getMetadata(),enabled:includeLashes,sharedHeadMorphWeights:true},totalTriangles:exportedGeometry.index.count/3,fit:fit.metrics||fit.summary||{},profileValidation:fit.profileValidation,jawSymmetry:fit.jawSymmetry,anatomyRefinement:fit.anatomyRefinement,profileContourRefinement:fit.profileContourRefinement,symmetricRefinement:fit.symmetricRefinement,surfaceCleanup:fit.surfaceCleanup,detailRefinement:fit.detailRefinement,faceRefinement:fit.faceRefinement,faceAnimationSymmetry:faceSymmetrySpec,referencePolicy:fit.referencePolicy,reference:fit.referenceFile||'reference.png',cavityLighting:'Material brightness is a snapshot of the current expression; browser cavity-light compensation is not a GLB animation.',license:'Apache-2.0; retain upstream notices for GNM and XR Blocks'};
    exported.updateMorphTargets();
    const weights=mixReferenceWeights(state.referenceWeights);
    exported.morphTargetInfluences=referenceNames.map(name=>weights[name]);
    const output=await new GLTFExporter().parseAsync(exported,{binary:true,onlyVisible:true});
    const bytes=download(output,'GNM-bald-head.glb','model/gltf-binary');
    geometryDirty=true;toast(`已导出 GLB · ${(bytes/1048576).toFixed(1)} MB · ${referenceNames.length} 个表情形态`);
  }catch(error){console.error(error);toast(`导出失败：${error.message}`);}
  finally{
    exportedGeometry?.dispose();exportedMaterials?.forEach(material=>material.dispose());exporting=false;
    button.disabled=false;$('export-settings').disabled=false;
    $('inspector').inert=window.matchMedia('(max-width:980px)').matches&&!$('inspector').classList.contains('open');geometryDirty=true;
  }
}
function exportSettings(){
  if(!ready)return;
  stopReferencePreview();
  if(eyesDirty)syncEyeAppearance();
  if(lashesDirty)updateLashes(true);
  const data={
    format:'gnm-bald-studio',version:3,model:'GNM Head 3.0',fitRevision,
    identity:Array.from(model.identity),baseExpression:fit.expression||[],
    expressionPresetsFile:'expressions.json',closedSmileFile:'reference-smile.bin',cameras:fit.cameras,
    cameraConvention:fit.cameraConvention,referenceTilePixels:512,
    eyeTextureFile:fit.eyeTextureFile,eyeStudioTextureFile:fit.eyeStudioTextureFile,eyeAppearanceFile:fit.eyeAppearanceFile,
    eyeAppearance:eyeAppearance.exportState(),eyeGaze:gazeRig.exportState(state.gaze,gazeMotion.snapshot()),profileDetailRefinement:fit.profileDetailRefinement,earNoseRefinement:fit.earNoseRefinement,headRefinement:fit.headRefinement,eyelashGeometry:lashGenerator.getMetadata(),
    bindDisplacement:bindDisplacement?{
      units:'meters',applyBefore:'identity, expression and skinning; add to original GNM template',
      values:Array.from(bindDisplacement),
    }:null,
    blinkCorrective:blinkCorrective?{units:'meters',weight:'expression.blink',applyAfter:'base GNM blink and lid closure; before local shape sliders',values:Array.from(blinkCorrective)}:null,
    ...state,referenceMorphWeights:mixReferenceWeights(state.referenceWeights),subdivision:mesh.userData.subdivision,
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
  previewStart=null;previewWeight=1;geometryDirty=true;
  syncReferenceControls();
}
function chooseReference(name){
  stopReferencePreview();
  for(const key of referenceNames)state.referenceWeights[key]=key===name?1:0;
  syncSliders();geometryDirty=true;persist();
  $('model-status').textContent=name?'表情预览 · 本地保存':'已回到中立表情';
}
function setupUI(){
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
    state.eyes={pupilType:'reference',pupilScale:1,irisColor:'reference'};
    state.lashes={...DEFAULT_EYELASH_SETTINGS};state.gaze={...DEFAULT_GAZE};eyesDirty=true;lashesDirty=true;
    syncSliders();setMaterial('skin');persist();toast('已还原照片眼部与默认睫毛');
  });
  $('gaze-follow').addEventListener('change',()=>{
    if(!ready||exporting)return;
    state.gaze.followCamera=$('gaze-follow').checked;syncSliders();persist();
    toast(state.gaze.followCamera?'目光将短暂停顿，再快速跟随镜头':'已回到手动视线');
  });
  $('gaze-center').addEventListener('click',()=>{
    if(!ready||exporting)return;
    state.gaze={...DEFAULT_GAZE};syncSliders();persist();toast('目光正在回正');
  });
  document.addEventListener('visibilitychange',()=>{gazeMotion.suspend();lastFrame=performance.now();});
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
      if(state.eyes.pupilType==='reference')state.eyes.pupilType='round';
      eyesDirty=true;setMaterial('skin');$('model-status').textContent='眼部外观已调整 · 本地保存';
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
    previewStart=performance.now();previewWeight=0;geometryDirty=true;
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

function fitHair(){
  if(hairSystem?.mesh.visible)hairSystem.fit(coarsePositions,state.hairPreview.length);
}
function syncHairControls(){
  if(!$('hair-toggle')||!$('hair-enabled'))return;
  const enabled=state.hairPreview.enabled;
  $('hair-toggle').disabled=!ready;
  $('hair-toggle').setAttribute('aria-pressed',String(enabled));
  $('hair-enabled').checked=enabled;
  $('hair-enabled').disabled=!ready;
  for(const input of document.querySelectorAll('[data-hair],#hair-turn,#hair-gust'))input.disabled=!enabled||!hairSystem;
  $('hair-badge').textContent=enabled?'中分披发':'无发';
}
async function setHairEnabled(enabled){
  state.hairPreview.enabled=enabled;
  syncHairControls();persist();
  if(!enabled){
    if(hairSystem)hairSystem.mesh.visible=false;
    headAssembly.rotation.y=0;markDirty();return;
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

function frame(time){
  requestAnimationFrame(frame);
  if(!ready || document.hidden)return;
  const delta=Math.min((time-lastFrame)/1000,.05);lastFrame=time;
  if(previewStart!==null){
    const weight=referenceWeightAt(Math.max(0,time-previewStart));
    if(weight!==previewWeight){previewWeight=weight;geometryDirty=true;}
  }
  if(eyesDirty)syncEyeAppearance();
  if(geometryDirty)updateGeometry();else if(lashesDirty)updateLashes(true);
  controls.update(delta);
  if(hairSystem?.mesh.visible){
    if(hairSystem.update(delta,state.hairPreview.wind))markDirty();
    if(headAssembly.rotation.y!==hairSystem.yaw){headAssembly.rotation.y=hairSystem.yaw;markDirty();}
  }
  updateGaze(time);
  if(sceneDirty||state.rotate||activePointers){
    renderer.render(scene,camera);sceneDirty=false;frameCount++;
  }
  if(time-frameStarted>1500){
    const fps=frameCount*1000/(time-frameStarted);
    $('fps').textContent=(state.rotate||activePointers||(hairSystem?.mesh.visible&&hairSystem.groom.activeFor>0))?`${Math.round(fps)} FPS`:renderer.isSoftwareRenderer?'兼容渲染':'按需渲染';
    frameStarted=time;frameCount=0;
  }
}

async function start(){
  try{
    await initScene();setupUI();
    state.quality=renderer.isSoftwareRenderer||window.matchMedia('(max-width:980px)').matches?1:2;
    const fitResponse=fetch('./assets/fitted.json',{cache:'no-cache'}).then(r=>{if(!r.ok)throw new Error('拟合数据尚未准备完成');return r.json();});
    [model,fit,expressions,closedSmile]=await Promise.all([
      loadCompressedModel(),fitResponse,fetch('./assets/expressions.json').then(r=>r.json()),
      fetch('./assets/reference-smile.bin').then(async response=>{
        if(!response.ok)throw new Error('无法载入闭唇微笑形态');
        return new Float32Array(await response.arrayBuffer());
      }),
    ]);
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
    refTexture=await new THREE.TextureLoader().loadAsync(fitAsset(fit.textureFile||'skin-reference.jpg'));
    refTexture.colorSpace=THREE.SRGBColorSpace;refTexture.anisotropy=Math.min(8,renderer.capabilities.getMaxAnisotropy());
    const imageLoader=new THREE.ImageLoader();
    const [referenceEyeImage,studioEyeImage,eyeMetadata]=await Promise.all([
      imageLoader.loadAsync(fitAsset(fit.eyeTextureFile||'eye-reference.png')),
      imageLoader.loadAsync(fitAsset(fit.eyeStudioTextureFile||fit.eyeTextureFile||'eye-reference.png')),
      fetch(fitAsset(fit.eyeAppearanceFile||'eye-reference.json')).then(r=>{if(!r.ok)throw new Error('无法载入眼部数据');return r.json();}),
    ]);
    eyeAppearance=new EyeAppearance({referencePixels:imagePixels(referenceEyeImage),studioPixels:imagePixels(studioEyeImage),metadata:eyeMetadata,anisotropy:refTexture.anisotropy});
    eyeTexture=eyeAppearance.textures.reference;
    restorePreferences();sculptPanel.refresh();
    syncEyeAppearance();
    progress(.95,'生成高精度曲面');
    await new Promise(resolve=>requestAnimationFrame(resolve));
    makeMesh();
    ready=true;setMaterial(state.material);setLighting(state.light);syncSliders();
    syncHairControls();if(state.hairPreview.enabled)setHairEnabled(true);
    renderer.toneMappingExposure=state.settings.exposure;skinMaterials[0].roughness=state.settings.roughness;
    setView('front');
    const hasLocalEdits=Object.values(state.referenceWeights).some(value=>value>0)||Object.keys(state.regionalShape).length>0||[...Object.values(state.shape),...Object.values(state.expression)].some(value=>value!==0);
    $('model-status').textContent=hasLocalEdits?'本地头型与表情已恢复':'参考头雕已载入';
    syncFitSummary();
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
