import * as THREE from './three.module.js';
import {HairGroom, follicleBinder, GUIDE_INTERVALS, PIN, STEPS} from './HairGroom.js';

import {hairMaterial, prepareSoftwareFibers} from './HairOptics.js';
import {HairDensity} from './HairDensity.js';
import {HairScalpShadow} from './HairScalpShadow.js';

const {lerp,clamp,smoothstep}=THREE.MathUtils;
const rows=64;

function seededRandom(seed=17821) {
  return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
}

// Render strands share the sparse physical guides. Store their interpolation
// weights once; neither subdivision level nor render-UV duplicates enter the bind.
function buildCards(comb) {
  if(comb.length!==2*65*65)throw new Error('分区发流数据与引导曲线不匹配');
  const vertices=[],uv=[],color=[],depth=[],indices=[],fiberIndices=[],fiberRadius=[],pairs=[],centers=[],random=seededRandom();
  const patches=[],edgeIndices=[],coverage=[],follicles=[];
  function strip(columns,segments,point) {
    const filament=columns===1;
    if(!filament)patches.push({start:vertices.length,columns,rows:segments});
    const triangles=filament?fiberIndices:indices;
    const radius=.000036+.000012*(.5+.5*Math.sin(vertices.length*1.234));
    for(let j=0;j<=segments;j++)for(let i=0;i<=columns;i++){
      if(filament&&i===1){
        const d=vertices.length,v=vertices[d-1];
        vertices.push(v);uv.push(v.texU,1-v.t);color.push(v.tint,v.tint,v.tint);
        depth.push(depth[d-1]);fiberRadius.push(-fiberRadius[d-1]);
        coverage.push(coverage[d-1]);
        if(j)triangles.push(d-3,d-1,d-2,d-2,d-1,d);
        continue;
      }
      // Both raster edges of a filament belong to one physical centerline.
      const v=point(filament?.5:i/columns,j/segments);
      if(!filament&&!v.measuredSweep){
        // The solid mass starts behind the first few rows of follicles.
        // Individual rooted locks span the interval onto the forehead.
        const edge=1-smoothstep(v.u,0,.14);
        v.u+=edge*(.029+.007*Math.sin(83*v.t)+.003*Math.cos(159*v.t))*(1-smoothstep(v.t,.37,.47));
      }
      // Roots first grow towards the crown, then arch out into the long sweep.
      // Reparameterize the same bound scalp surface along this comb direction.
      const rootSweep=.135*(1-Math.exp(-v.t/.060))*Math.exp(-((v.t-.07)**2)/.040);
      if(!v.measuredSweep&&!v.temple){
        const x=clamp(v.u,0,1)*64,y=clamp(v.t,0,1)*64;
        const a=Math.min(63,Math.floor(x)),b=Math.min(63,Math.floor(y));
        const k=(v.side>0?65*65:0)+65*a+b;
        const flow=lerp(lerp(comb[k],comb[k+65],x-a),lerp(comb[k+1],comb[k+66],x-a),y-b)/32768;
        const spring=rootSweep*smoothstep(v.u,0,.085)*(1-smoothstep(v.u,.55,.97));
        v.u+=.80*flow+.32*spring;
      }
      const gu=clamp(v.u,-.075,1)*GUIDE_INTERVALS, gv=clamp(v.t,0,1)*STEPS;
      const column=clamp(Math.floor(gu),0,GUIDE_INTERVALS-1);
      v.guide=(v.side>0?GUIDE_INTERVALS+1:0)+column;
      // Join the two rear banks along the same moving centerline.
      v.rearBlend=.5*smoothstep(v.u,.94,1);
      v.w=gu-column; v.row=Math.min(STEPS-1,Math.floor(gv)); v.h=gv-v.row;
      const id=vertices.length, stride=columns+1;
      if(filament&&j===0&&(v.follicle||v.temple||v.partRoot))follicles.push(id);
      if(!filament||i===0)centers.push(id);
      if(filament && i===0)pairs.push(id);
      fiberRadius.push(filament?(i===0?-1:1)*radius*(v.fineness??1)*(1-.94*smoothstep(j/segments,v.taperStart??.65,1)):0);
      v.before=j?id-stride:id; v.after=j<segments?id+stride:id;
      vertices.push(v);
      const partFade=smoothstep(v.t,.003,.024);
      const frontFade=smoothstep(v.u,.026,.071)*(1-smoothstep(v.t,.35,.49))+smoothstep(v.t,.35,.49);
      const along=j/segments;
      if(filament){
        // Transmitted background remains visible through isolated, fine fibers.
        // Optical opacity is independent of their projected diameter.
        const isolated=v.fineness!=null || v.temple;
        const root=(v.follicle||v.partRoot||v.temple)?lerp(.38,1,smoothstep(along,0,.27)):1;
        coverage.push(root*(v.follicle?.73:isolated?.68:1));
      }else{
        const root=lerp(.24,1,Math.min(frontFade,lerp(partFade,1,smoothstep(v.u,.49,.80))));
        coverage.push(root*(v.tipCoverage??1));
      }
      uv.push(v.texU,1-v.t);
      color.push(v.tint,v.tint,v.tint);
      // Optical path under the outer fibers, in meters. Raised flyaways have
      // little overburden, while overlapping locks shelter the dense core.
      v.isLock=columns>1;
      const packing=columns===1?.00016:columns===3?.0011:.00072;
      depth.push(Math.max(0,packing-v.lift*.64));
      if(i&&j){
        const d=vertices.length-1,b=d-columns-1;
        const group=Math.min(coverage[b-1],coverage[b],coverage[d-1],coverage[d])<.999?edgeIndices:triangles;
        group.push(b-1,d-1,b,b,d-1,d);
      }
    }
  }
  for(const side of [-1,1]){
    // Continuous underlayer closes the silhouette between parted locks.
    for(let k=0;k<100;k++){
      const lane=(k+.5)/100;
      const end=.971+.006*Math.sin(28*lane+side)+.010*random(),drift=random()-.5;
      strip(3,rows,(w,h)=>{
        const taper=smoothstep(h,.925,1);
        const band=(k+lerp(w,.5+.16*drift,taper))/100;
        const fringe=.012+.004*Math.sin(46*h)+.002*Math.sin(113*h+1);
        const u=lerp(fringe,1,band);
        const emerge=(.0043+.0016*Math.sin(67*u+.7*Math.sin(19*u)))*(1-smoothstep(u,.53,.83));
        const t=lerp(emerge,1,h)*(1-(1-end)*smoothstep(h,.85,1));
        const flow=u+.005*Math.sin(9*t+31*u)*Math.sin(Math.PI*u)*t;
        const groove=(.00048*Math.sin(136*flow)+.00025*Math.sin(277*flow+2))*Math.sin(Math.PI*t);
        return {side,u:flow,t,texU:u,lift:groove,dx:0,dy:0,dz:0,tint:.85,
          tipCoverage:1-.86*smoothstep(h,.951,1)};
      });
    }
    // Overlapping surface locks lift away from the base toward their ends.
    for(let k=0;k<78;k++){
      const center=(k+.5)/78,phase=random()*Math.PI*2,shade=.80+.38*random();
      const finish=.966+.027*random()+.005*Math.sin(28*center+side),wid=.006+.005*random();
      const start=.015+.10*random();
      strip(4,44,(w,h)=>{
        const t=lerp(start,finish,h);
        const spread=smoothstep(h,0,.16)*(1-.91*smoothstep(h,.85,1));
        const nearRoot=Math.exp(-((t-.145)**2)/.017)*Math.sin(Math.PI*Math.min(1,h/.29));
        const partFan=1-smoothstep(center,.58,.95);
        const sweep=.030*Math.sin(18*center+.6*Math.sin(phase))*nearRoot*partFan;
        const u=clamp(center+(w-.5)*2*wid*spread+.004*Math.sin(7*t+phase)*Math.sin(Math.PI*h)+sweep,.0005,.9995);
        const ridge=Math.sin(Math.PI*w);
        const lift=(.00022+.0007*ridge)*Math.sin(Math.PI*h)
          +nearRoot*partFan*(.00025+.0019*ridge)*(.64+.36*Math.sin(phase+t*14));
        return {side,u,t,texU:center+(w-.5)*wid*2,dx:0,dy:0,dz:0,lift,tint:shade,
          tipCoverage:1-.85*smoothstep(h,.91,1)};
      });
    }
    // A shallow overlapping band combs the front locks over the ear. Its
    // fibers cross the underlying downward flow and gather behind the helix.
    // They share the posed scalp cage and the active guides at the free end.
    const tuckRandom=seededRandom();
    // Observed lower, middle and upper paths in the left-profile and
    // three-quarter photographs. Each pair is a coordinate on the 3-D groom.
    // The two final knots carry the gathered lengths beneath the rear locks.
    const sweepKnots=[
      [.062,.007, .179,.022, .258,.020], [0,.105, .056,.111, .207,.139],
      [.004,.194, .056,.203, .183,.221], [.020,.280, .081,.291, .191,.293],
      [.066,.371, .129,.370, .216,.356], [.101,.456, .194,.443, .265,.414],
      [.308,.474, .350,.457, .379,.447], [.469,.488, .479,.473, .501,.457],
      [.594,.539, .620,.525, .644,.507], [.659,.639, .684,.625, .694,.606]
    ];
    function tuck(lane,h,across,phase){
      const along=h*(sweepKnots.length-1),k=Math.min(Math.floor(along),sweepKnots.length-2);
      const mix=along-k,bank=clamp(lane+across,0,1)*2,slot=bank<1?0:2,blend=bank-slot/2;
      function sample(j,axis){
        const row=sweepKnots[clamp(j,0,sweepKnots.length-1)];
        return lerp(row[slot+axis],row[slot+2+axis],blend);
      }
      function coordinate(axis){
        const a=sample(k-1,axis),b=sample(k,axis),c=sample(k+1,axis),d=sample(k+2,axis);
        return b+.5*mix*(c-a+mix*(2*a-5*b+4*c-d+mix*(3*(b-c)+d-a)));
      }
      const arch=Math.sin(Math.PI*h),feather=Math.sin(Math.PI*lane)**.65;
      const combBand=Math.sin(17*lane+1.3*Math.sin(7*lane)+4*h);
      const u=coordinate(0)+(.005*Math.sin(5*h+phase)+.012*combBand)*arch;
      const t=coordinate(1)+(.003*Math.sin(9*h+phase)-.005*combBand)*arch;
      // The sweep slips underneath the occipital veil. Submerge each lane at
      // a different point so its exposed crest does not end in a bright bar.
      const gather=smoothstep(h,.57+.045*lane,.83+.035*lane);
      const lift=arch*(-.0004+feather*(.0022+.0031*(.5+.5*combBand)**2))-.007*gather;
      return {side,u,t,texU:.08+.27*(lane+across),lift,dx:0,dy:0,dz:0,measuredSweep:true};
    }
    for(let k=0;k<24;k++){
      const lane=(k+.5)/24,phase=5*lane+1.3*tuckRandom(),shade=.80+.22*tuckRandom();
      strip(4,48,(w,h)=>{
        const across=(w-.5)*.068*smoothstep(h,0,.12)*(1-.95*smoothstep(h,.78,1));
        const v=tuck(lane,h,across,phase);
        v.lift+=.00095*Math.sin(Math.PI*w)*Math.sin(Math.PI*h);
        v.tint=shade;
        return v;
      });
    }
    for(let k=0;k<260;k++){
      const lane=tuckRandom(),phase=5*lane+1.3*tuckRandom(),start=.075*tuckRandom(),finish=.78+.21*tuckRandom();
      const shade=.75+.40*tuckRandom();
      strip(1,32,(w,h)=>{
        const v=tuck(lane,lerp(start,finish,h),(w-.5)*.0009,phase);
        v.lift+=.00054*Math.sin(Math.PI*h);
        v.tint=shade;
        return v;
      });
    }
    // A few short groups escape the sweep above the ear before curling
    // back into it. This opens the tight silhouette while exposing the helix.
    const loopRandom=seededRandom(side>0?9183:2317);
    for(let k=0;k<11;k++){
      const lane=(k+loopRandom())/11,phase=5*lane+loopRandom();
      const start=.24+.10*loopRandom(),end=.67+.15*loopRandom();
      const height=.002+.0044*loopRandom(),wave=.6+loopRandom();
      for(let n=0;n<7;n++){
        const spread=(n+loopRandom())/7-.5,amplitude=height*(.77+.40*loopRandom());
        const tint=.76+.38*loopRandom();
        strip(1,24,(w,h)=>{
          const arch=Math.sin(Math.PI*h),along=lerp(start,end,h);
          const v=tuck(lane,along,.027*spread,phase);
          v.lift+=amplitude*arch**1.4;
          v.dx=side*(amplitude*.50*arch+.0005*(w-.5));
          v.dy=.0016*arch*Math.cos(5*h+wave);v.dz=.0015*arch*Math.sin(5*h+wave);
          v.tint=tint;v.softness=.39*arch;v.fineness=.82;
          return v;
        });
      }
    }
    // Occipital fibers fan out from a rear crown whorl and fall over the
    // tucked side locks. The narrow rooted and tip ends fade under neighbors.
    const crownRandom=seededRandom(side>0?17821:23981);
    function rearLock(lane,t,width,across,phase){
      const opened=smoothstep(t,.012,.55);
      const root=.72+.275*lane;
      const u=lerp(root,.42+.577*lane,opened)
        +(.009*Math.sin(6*t+phase)+.003*Math.sin(17*t+phase))*Math.sin(Math.PI*t)
        +across*width;
      const crown=Math.sin(Math.PI*Math.min(1,t/.62));
      const envelope=smoothstep(t,.003,.13)*(1-smoothstep(t,.86,1));
      const feather=smoothstep(lane,0,.12)*(1-smoothstep(lane,.93,1));
      const ridge=.5+.5*Math.cos(phase+5*t);
      return {side,u,t,texU:lane+across*width,lift:envelope*(feather*
        (.0014+.0018*crown+.0011*ridge+.00065*(1-4*across*across))-.00025),
        dx:0,dy:0,dz:0,softness:.07*t*t};
    }
    for(let k=0;k<31;k++){
      const lane=(k+.5)/31,phase=1.1*Math.sin(18*lane)+.5*crownRandom();
      const finish=.90+.095*crownRandom(),shade=.80+.22*crownRandom();
      strip(4,48,(w,h)=>{
        const t=.003+finish*h;
        const width=.026*smoothstep(h,0,.12)*(1-.94*smoothstep(h,.79,1));
        return {...rearLock(lane,t,width,w-.5,phase),tint:shade};
      });
    }
    for(let k=0;k<340;k++){
      const lane=crownRandom(),phase=1.1*Math.sin(18*lane)+.6*crownRandom();
      const start=.006+.17*crownRandom(),finish=.61+.38*crownRandom();
      const width=.00038+.0008*crownRandom(),shade=.70+.48*crownRandom();
      strip(1,26,(w,h)=>{
        const v=rearLock(lane,lerp(start,finish,h),(1-.97*h*h)*width,w-.5,phase);
        v.lift+=.00065*Math.sin(Math.PI*h);
        v.tint=shade;
        return v;
      });
    }
    // Individual crown flyaways rise above the bank, turn over, and rejoin
    // the neighboring lock. Their rest shape and wind lever vary per fiber.
    for(let k=0;k<85;k++){
      const u0=.08+.82*crownRandom(),start=.016+.13*crownRandom();
      const span=.09+.23*crownRandom(),width=.00040+.00065*crownRandom();
      const height=.0018+.005*crownRandom(),drift=(crownRandom()-.5)*.085;
      const shade=.66+.43*crownRandom();
      strip(1,19,(w,h)=>{
        const arch=Math.sin(Math.PI*h);
        const u=u0+drift*h+.012*arch+(w-.5)*width*(1-.95*h*h);
        return {side,u,t:start+span*h,texU:u,lift:.0006+height*arch,
          dx:0,dy:0,dz:0,tint:shade,softness:.3*arch+.1*h*h,fineness:.52};
      });
    }
    // Several neighboring hairs leave a follicle region together. They turn
    // up at the crown, separate near the apex and settle back onto the bank.
    // Correlated arches preserve small locks at portrait viewing distances.
    for(let k=0;k<30;k++){
      const seed=.06+.76*(k+crownRandom())/30, phase=2*Math.PI*crownRandom();
      const end=.080+.13*crownRandom(),height=(.0021+.0048*crownRandom())*(1-.52*smoothstep(seed,.54,.81));
      const lean=.028+.060*crownRandom(),count=9+Math.floor(7*crownRandom());
      for(let n=0;n<count;n++){
        const lane=(n+crownRandom())/count-.5,start=.006*crownRandom(),tip=.85+.15*crownRandom();
        const uneven=.80+.36*crownRandom(),tint=.77+.31*crownRandom();
        strip(1,20,(w,h)=>{
          const along=tip*h,arch=Math.sin(Math.PI*along),spread=1+.55*arch;
          const u=seed+lean*arch+.014*lane*spread+.005*Math.sin(phase+7*along)*arch;
          return {side,u:u+.0007*(w-.5),t:start+end*along,texU:u,tint,
            lift:height*uneven*arch**1.2+.00038*Math.sin(3*phase+5*along)*arch,
            dx:-side*.00065*(1-h),dy:0,dz:-.0023*arch,softness:.19*arch,fineness:.86};
        });
      }
    }
    // Multiple hairs emerge near one another, fan out along the forehead
    // and turn into the first layer. Scatter the roots in both directions.
    // Their actual diameter sets the transition from skin to dense hair.
    const edgeRandom=seededRandom(side>0?7201:5413);
    for(let k=0;k<112;k++){
      const lane=(k+edgeRandom())/112*.44;
      const hairline=-.026+.010*Math.sin(36*lane)+.008*Math.sin(139*lane);
      const span=.036+.039*edgeRandom(),sweep=.012+.024*edgeRandom();
      for(let n=0;n<9;n++){
        const origin=hairline+.063*edgeRandom(),root=lane+.006*(edgeRandom()-.5);
        const arc=.00030+.0012*edgeRandom(),tint=.67+.47*edgeRandom();
        const recession=.0008+.0032*edgeRandom()**1.4;
        strip(1,12,(w,h)=>{
          const u=origin+span*h+.002*Math.sin(Math.PI*h)+(w-.5)*.0006;
          const drop=recession*(1-h)**2;
          return {side,u,t:root+sweep*h,texU:u,lift:.00055+arc*Math.sin(Math.PI*h),
            dx:0,dy:-drop,dz:drop*.88,tint,fineness:.65+.16*h,measuredSweep:true,follicle:true};
        });
      }
    }
    // Detached wisps silhouette the temples and shoulders. Neighboring arcs
    // leave the lock together before gravity draws their loose ends down.
    for(let k=0;k<42;k++){
      const seed=.02+.62*edgeRandom(),start=.08+.45*edgeRandom(),phase=6.28*edgeRandom();
      const span=.16+.23*edgeRandom(),bow=.0015+.0037*edgeRandom();
      for(let n=0;n<3;n++){
        const lane=seed+.006*edgeRandom(),height=bow*(.78+.40*edgeRandom()),tint=.66+.38*edgeRandom();
        strip(1,28,(w,h)=>{
          const arc=Math.sin(Math.PI*h),u=lane+.024*arc*Math.sin(phase+3*h)+(w-.5)*.0006;
          return {side,u,t:start+span*h,texU:u,lift:.0007+height*arc,
            dx:side*.0007*arc,dy:-.0011*h*h,dz:.0009*Math.sin(phase+4*h)*arc,
            tint,fineness:.69,softness:.53*arc+.20*h*h};
        });
      }
    }
    // Short, individually rooted hairs graduate the hairline into the temple.
    // Negative u extrapolates just across the combed edge onto the forehead.
    for(let k=0;k<600;k++){
      const start=.455*random(),span=.014+.065*random(),origin=-.003-.017*random();
      const width=.0006+.00085*random(),shade=.61+.55*random();
      strip(1,12,(w,h)=>{
        const u=lerp(origin,.018,h*h)+(w-.5)*width*Math.sin(Math.PI*(.07+.89*h));
        return {side,u,t:start+span*h,texU:u,lift:-.0005*(1-h)+.0006*Math.sin(Math.PI*h),
          dx:0,dy:0,dz:0,tint:shade,softness:.06*h*h,fineness:.70,follicle:true};
      });
    }
    // Fine roots on both banks bridge the transition to the denser panels.
    const roots=seededRandom(side>0?2917:6321);
    // Crown return hairs spring above the part, then merge into one bank.
    // Shared bend with a spread of apex heights gives the silhouette small
    // interrupted arcs at portrait distance.
    for(let k=0;k<44;k++){
      const center=.16+.62*(k+roots())/44,phase=roots()*Math.PI*2;
      const height=.0028+.0055*roots(),sweep=.042+.073*roots(),span=.06+.12*roots();
      for(let n=0;n<8;n++){
        const lane=(n+roots())/8-.5,reach=span*(.85+.28*roots()),shade=.86+.40*roots();
        strip(1,20,(w,h)=>{
          const crest=Math.sin(Math.PI*h),u=center+.010*lane+sweep*crest+.012*Math.sin(phase+3*h)*h;
          return {side,u,t:.001+reach*h,texU:u,dx:-side*.001*(1-h)**2,
            dy:0,dz:0,lift:height*(1+.3*lane)*crest**1.1,partRoot:true,
            softness:.23*crest,tint:shade,fineness:.80};
        });
      }
    }
    for(let k=0;k<98;k++){
      const center=(k+roots())/98*.91,phase=roots()*Math.PI*2;
      const overlap=.00055+.0018*roots(),rise=.0015+.0027*roots();
      const sweep=.008+.027*roots(),span=.055+.079*roots();
      for(let n=0;n<10;n++){
        const lane=roots()-.5,origin=center+.009*lane,root=.0028*roots();
        const length=span*(.8+.34*roots()),shade=.67+.33*roots();
        strip(1,14,(w,h)=>{
          const arch=Math.sin(Math.PI*h),fan=sweep*arch*(1-.55*h);
          const u=clamp(origin+fan+.007*lane*h+.004*Math.sin(phase+5*h)*arch,0,1);
          return {side,u,t:root+length*h,texU:u,tint:shade,
            lift:.00015+rise*(1+.20*lane)*arch,
            dx:-side*overlap*(1-h)**2,dy:0,dz:0,softness:.045*arch,partRoot:true};
        });
      }
    }
    // The preauricular fan has a broad dark attachment above the helix and
    // splits into short, tapered hair in front of the ear. Its roots follow
    // different triangles along the actual temporal hairline.
    for(let k=0;k<500;k++){
      const lane=(k+random())/500,loose=random()<.19;
      const rootT=loose?.172+.182*lane:.225+.224*lane;
      const end=loose?.51+.51*random():.13+.59*Math.sin(Math.PI*lane)**.6*random();
      const curl=(random()-.5)*.011;
      const destination=loose?.348+.018*(random()-.5):.329+.066*lane+.016*(random()-.5);
      const width=.00040+.00057*random(), shade=.58+.43*random();
      const sweep=.002*(random()-.5);
      strip(1,18,(w,h)=>{
        const fall=h*end,converge=smoothstep(fall,0,.72);
        const fan=destination+(lane-.5)*lerp(.059,.012,smoothstep(fall,.22,.93))+.011*smoothstep(fall,.70,1);
        const t=lerp(rootT,fan,converge)+curl*Math.sin(Math.PI*fall)+(w-.5)*width*(1-.97*h*h);
        const u=.009*(1-h)+.0015*Math.sin(Math.PI*h);
        return {side,u,t,texU:u,lift:.00065+.0007*Math.sin(Math.PI*h),
          dx:-side*.0033*fall,dy:-.0395*fall**1.25,
          dz:sweep*fall+.0049*smoothstep(fall,.30,.84)+.0029*Math.exp(-((fall-.65)**2)/.0625)*fall,
          softness:.41*fall*fall,temple:true,tint:shade};
      });
    }
    // Loose tapered fibers break the hairline, edge and hem. A small group
    // leaves the temple before the tuck and falls in front of the ear.
    for(let k=0;k<150;k++){
      const temple=k<26, edge=k<77;
      const u=edge?.026*random():random();
      const start=temple?.22+.085*random():random()*.49;
      const finish=temple?.322+.055*random():Math.min(1,start+.20+.66*random());
      const width=(temple?.00021:.00009)+.00023*random(),phase=random()*6.28;
      const loose=.001+.0045*random(),drop=temple?.018+.038*random():.005*random();
      const shade=.68+.52*random();
      strip(1,24,(w,h)=>{
        const t=lerp(start,finish,h),swell=Math.sin(Math.PI*h),tip=h*h;
        const offset=width*(w-.5)*Math.max(.05,1-h);
        return {side,u,t,texU:clamp(u+.04*(w-.5),0,1),tint:shade,
          lift:loose*(swell+.33*tip), dx:side*(offset+.0009*Math.sin(6*h+phase)*swell+(temple?.003:0)*tip),
          dy:-drop*tip+offset,dz:(edge?.0035:0)*swell+(temple?.006:0)*tip+offset,
          softness:temple?.8*tip:swell*swell*.65+tip*.25,fineness:temple?.78:.56};
      });
    }
    // Four loose lengths traced outside the dark mass in the frontal photo.
    // Knots hold a longitudinal guide coordinate and lateral separation in
    // millimeters. The hidden portions run back under the combed bank.
    const outlines=side<0?[
      {lane:.155,count:16,drop:0,knots:[[.386,-6.2],[.425,-1.9],[.503,1.3],[.585,1.4],[.639,.9],
        [.691,1.3],[.737,2.4],[.786,5.9],[.836,9.6],[.886,10.8],[.935,8.3],[.974,3.3]]},
      {lane:.160,count:5,drop:0,knots:[[.46,-2.8],[.55,-2.4],[.61,-1.7],[.671,2.0],[.713,3.6],
        [.76,7.3],[.81,11.6],[.847,13.2],[.91,14.7],[.973,12.3],[.989,13.4]]}
    ]:[
      {lane:.036,count:11,drop:.0029,knots:[[.29,-3.7],[.33,-.3],[.38,10.1],[.521,6.3],[.59,11.6],
        [.637,12],[.688,14.8],[.74,14.1],[.787,13.7],[.821,15.3],[.863,15.1],[.908,14.8],[.964,10.9],[1,10.8]]},
      {lane:.070,count:4,drop:.005,knots:[[.47,-3.5],[.55,-.7],[.608,4.6],[.667,11.3],[.711,12.4],
        [.756,15.3],[.814,18.1],[.861,19.4],[.901,19.3],[.954,18.4],[1,21]]}
    ];
    const outlineRandom=seededRandom(side>0?4967:9811);
    for(const bundle of outlines){
      const path=new THREE.SplineCurve(bundle.knots.map(([t,mm])=>new THREE.Vector2(t,mm)));
      const neighbors=bundle.count>8?bundle.count*(side>0?3:1):0;
      for(let k=0;k<bundle.count+neighbors;k++){
        const spread=(k%bundle.count+outlineRandom())/bundle.count-.5,phase=outlineRandom()*2*Math.PI;
        const bank=k<bundle.count?1:k<2*bundle.count?(k%3?.52:.74):.16+.24*outlineRandom();
        const end=.985+.015*outlineRandom(),shade=.70+.30*outlineRandom();
        strip(1,62,(w,h)=>{
          const p=path.getPoint(h*end),t=clamp(p.x,0,1),arc=Math.sin(Math.PI*h);
          const u=bundle.lane+.16*(1-smoothstep(t,.32,.55));
          const opening=.5+.5*Math.cos(13*h+6*bundle.lane);
          const scatter=spread*(.00043+.00135*arc*opening)+(.00018+.00047*(1-bank))*Math.sin(9*h+phase)*arc;
          const spacing=bank+.12*(1-bank)*Math.sin(phase+4*h)*arc;
          return {side,u,t,texU:u,tint:shade,lift:.00032,dx:side*(.001*p.y*spacing+scatter),
            dy:-bundle.drop*smoothstep(h,.88,1),dz:.00065*spread+.0005*arc,
            fineness:.76,taperStart:.95,softness:.28*h*h,measuredSweep:true};
        });
      }
    }
    // Individual tapered ribbons follow neighboring comb curves. Vary their
    // growth interval, curvature, pigmentation and lift in meters. Clusters
    // share a guide's bend while their tips have independent rest trajectories.
    // Fine point-cut ends continue beyond the thinning inner layer. Neighboring
    // fibers share a lock, then separate as they reach different lengths.
    const endRandom=seededRandom(side>0?7419:1357);
    for(let k=0;k<90;k++){
      const lane=(k+.5)/90,phase=endRandom()*2*Math.PI;
      const reach=.974+.014*endRandom()+.006*Math.sin(28*lane+side);
      for(let n=0;n<11;n++){
        const offset=(n+endRandom())/11-.5,finish=Math.min(1,reach+.018*endRandom());
        const tint=.76+.28*endRandom(),start=.77+.06*endRandom();
        strip(1,14,(w,h)=>{
          const fan=.011+.014*h*h, u=clamp(lane+offset*fan+.004*Math.sin(phase+3*h),0,1);
          return {side,u,t:lerp(start,finish,h),texU:u,tint,lift:.00045+.0007*Math.sin(Math.PI*h),
            dx:0,dy:0,dz:0,fineness:.87,taperStart:.54};
        });
      }
    }
    for(let k=0;k<90;k++){
      const lane=(k+random())/90,start=.008+.44*random(),phase=random()*2*Math.PI;
      const end=Math.min(1,start+.36+.51*random()),wave=.005+.010*random();
      const height=.0013+.0024*random(),shade=.79+.27*random();
      for(let n=0;n<8;n++){
        const offset=(n+random())/8-.5,root=start+.035*random();
        const length=(end-root)*(.85+.15*random()),tint=shade*(.88+.24*random());
        strip(1,28,(w,h)=>{
          const t=root+h*length,arch=Math.sin(Math.PI*h);
          const width=.008+.015*Math.cos(phase+5*h)**2+.015*h*h;
          const u=clamp(lane+offset*width+wave*Math.sin(phase+6*h)*arch,0,1);
          return {side,u,t,texU:u,lift:(.0003+height*(1-.9*offset*offset))*arch,
            dx:0,dy:0,dz:0,tint,softness:.18*arch+(.12+.1*offset)*h*h};
        });
      }
    }
  }
  // Measure the overlying locks in groom coordinates. A raised wisp receives
  // light above the envelope. A fiber running under a tuck has a longer path
  // through other fibers, including after the shared guides bend in the wind.
  const acrossBins=112, alongBins=64, stride=acrossBins+1;
  const envelopes=[new Float32Array(stride*(alongBins+1)),new Float32Array(stride*(alongBins+1))];
  for(const v of vertices){
    if(!v.isLock)continue;
    const envelope=envelopes[Number(v.side>0)];
    const u=clamp(Math.floor(v.u*acrossBins),0,acrossBins-1), t=clamp(Math.floor(v.t*alongBins),0,alongBins-1);
    const index=t*stride+u;
    for(const k of [index,index+1,index+stride,index+stride+1])envelope[k]=Math.max(envelope[k],v.lift);
  }
  for(let i=0;i<vertices.length;i++){
    const v=vertices[i],envelope=envelopes[Number(v.side>0)];
    const u=clamp(v.u,0,1)*acrossBins,t=clamp(v.t,0,1)*alongBins;
    const x=Math.min(Math.floor(u),acrossBins-1),y=Math.min(Math.floor(t),alongBins-1),k=y*stride+x;
    const height=lerp(lerp(envelope[k],envelope[k+1],u-x),lerp(envelope[k+stride],envelope[k+stride+1],u-x),t-y);
    depth[i]+=.72*Math.max(0,height-v.lift);
    depth[i]*=1-.55*smoothstep(v.t,.48,.92);
  }
  const geometry=new THREE.BufferGeometry();
  const position=new THREE.BufferAttribute(new Float32Array(vertices.length*3),3);
  geometry.setAttribute('position',position.setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute('fiberTangent',new THREE.BufferAttribute(new Float32Array(vertices.length*3),3).setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));
  geometry.setAttribute('color',new THREE.Float32BufferAttribute(color,3));
  geometry.setAttribute('fiberDepth',new THREE.Float32BufferAttribute(depth,1));
  geometry.setAttribute('rootCoverage',new THREE.Float32BufferAttribute(coverage,1));
  geometry.setAttribute('fiberRadius',new THREE.Float32BufferAttribute(fiberRadius,1));
  geometry.setIndex(indices.concat(edgeIndices,fiberIndices));
  geometry.addGroup(0,indices.length,0);
  geometry.addGroup(indices.length,edgeIndices.length,2);
  geometry.addGroup(indices.length+edgeIndices.length,fiberIndices.length,1);
  return {vertices,geometry,patches,follicles,pairs:Uint32Array.from(pairs),centers:Uint32Array.from(centers)};
}

const point=new THREE.Vector3(), other=new THREE.Vector3(), radial=new THREE.Vector3(), seam=new THREE.Vector3();
const identityFrame=new THREE.Matrix4();
function sampleDelta(deltas,offset,h,out){
  return out.set(deltas[offset]+deltas[offset+3]*h,deltas[offset+1]+deltas[offset+4]*h,deltas[offset+2]+deltas[offset+5]*h);
}
// Keep only the bindings used by animation in contiguous arrays. The richer
// authoring records are still used when fitting the haircut to a new skull.
function motionBindings(vertices,ids){
  const guide=new Uint8Array(ids.length),row=new Uint8Array(ids.length),templeSide=new Int8Array(ids.length);
  const weights=new Float64Array(ids.length*4);
  for(let k=0;k<ids.length;k++){
    const v=vertices[ids[k]],j=4*k;
    guide[k]=v.guide;row[k]=v.row;templeSide[k]=v.temple?v.side:0;
    weights[j]=v.w;weights[j+1]=v.h;weights[j+2]=v.rearBlend;weights[j+3]=v.softness||0;
  }
  return {ids,guide,row,templeSide,weights};
}

function tangentBindings(vertices,centers){
  const offsets=new Uint32Array(centers.length*3);
  for(let k=0;k<centers.length;k++){
    const i=centers[k],j=k*3;
    offsets[j]=3*i;offsets[j+1]=3*vertices[i].before;offsets[j+2]=3*vertices[i].after;
  }
  return offsets;
}

function movingCardNormals(triangles,vertices,motionIds,count){
  const moving=new Uint8Array(count),affected=new Uint8Array(count);
  for(const i of motionIds)moving[i]=1;
  for(let k=0;k<triangles.length;k+=3){
    const a=triangles[k],b=triangles[k+1],c=triangles[k+2];
    if(moving[a]||moving[b]||moving[c])affected[a]=affected[b]=affected[c]=1;
  }
  // A boundary normal also receives contributions from stationary triangles.
  // Retain those faces in their original accumulation order.
  const faces=[];
  for(let k=0;k<triangles.length;k+=3){
    const a=triangles[k],b=triangles[k+1],c=triangles[k+2];
    if(affected[a]||affected[b]||affected[c])faces.push(a,b,c);
  }
  return {affected,triangles:Uint32Array.from(faces),vertices:vertices.filter(i=>affected[i])};
}

function curve(points,row,h,target) {
  // Cubic Hermite interpolation with centered finite-difference tangents.
  const a=points[Math.max(row-1,0)], b=points[row], c=points[row+1], d=points[Math.min(STEPS,row+2)];
  const h2=h*h, h3=h2*h;
  return target.copy(b).multiplyScalar(1-2.5*h2+1.5*h3)
    .addScaledVector(c,.5*h+2*h2-1.5*h3).addScaledVector(a,-.5*h+h2-.5*h3)
    .addScaledVector(d,-.5*h2+.5*h3);
}

export class HairSystem {
  constructor(model,neutral,centerX,offsets,comb) {
    this.groom=new HairGroom(model,neutral,centerX,offsets);
    this.centerX=centerX;
    const {vertices,geometry,patches,pairs,centers,follicles}=buildCards(comb);
    this.model=model;
    this.follicles=follicles;
    this.density=new HairDensity(patches);
    this.vertices=vertices;
    this.filamentPairs=pairs;
    this.centers=centers;
    const moves=v=>v.row>=PIN||v.softness>0;
    this.motion=motionBindings(vertices,centers.filter(i=>moves(vertices[i])));
    this.allTangents=tangentBindings(vertices,centers);
    this.movingTangents=tangentBindings(vertices,centers.filter(i=>moves(vertices[vertices[i].before])||moves(vertices[vertices[i].after])));
    // Card normals depend only on the opaque triangles. Filaments are shaded
    // as cylinders using the view and tangent, including in the CPU renderer.
    this.cardIndices=geometry.index.array.subarray(0,geometry.groups[2].start);
    this.cardVertices=centers.filter(i=>vertices[i].isLock);
    this.movingNormals=movingCardNormals(this.cardIndices,this.cardVertices,this.motion.ids,vertices.length);
    geometry.setAttribute('normal',new THREE.BufferAttribute(new Float32Array(vertices.length*3),3).setUsage(THREE.DynamicDrawUsage));
    this.base=new Float32Array(vertices.length*3);
    this.portraitLighting={value:false};
    const cards=hairMaterial(this.portraitLighting,false,this.density),fibers=hairMaterial(this.portraitLighting,true,this.density);
    const edge=hairMaterial(this.portraitLighting,false,this.density,true);
    this.mesh=new THREE.Mesh(geometry,[cards,fibers,edge]);
    this.rootDensity=new HairDensity([],128,80);
    this.shadow=new HairScalpShadow(this.density,this.rootDensity);
    this.mesh.add(this.shadow);
    this.mesh.userData.softwareScalpShadow=()=>this.shadow;
    const bufferSize=new THREE.Vector2();
    this.mesh.onBeforeRender=(renderer,scene,camera,geometry,material)=>{
      material.userData.viewToGroom.multiplyMatrices(camera.matrixWorldInverse,this.mesh.matrixWorld).invert();
      if(material===fibers)fibers.userData.viewportHeight.value=renderer.getDrawingBufferSize(bufferSize).y;
    };
    this.mesh.userData.projectFibers=(...args)=>prepareSoftwareFibers(pairs,...args);
    this.mesh.name='GNM_CenterPart_Groom';this.mesh.userData.headAccessory=true;
    this.mesh.frustumCulled=false;
    this.deltas=new Float64Array(this.groom.guides.length*STEPS*6);
    this.wispDeltas=new Float64Array(this.groom.guides.length*6);
    this.turnTime=Infinity; this.gustTime=Infinity; this.yaw=0;
    this.lastHeadFrame=new THREE.Matrix4();
    this.frameChange=new THREE.Matrix4();
    this.inverseRotation=new THREE.Quaternion();
  }

  fit(positions,length) {
    this.groom.fit(positions,length);
    this.colliderDirty=true;
    const guides=this.groom.guides;
    for(const i of this.centers){
      const v=this.vertices[i];
      curve(guides[v.guide].rest,v.row,v.h,point);
      curve(guides[v.guide+1].rest,v.row,v.h,other);
      point.lerp(other,v.w);
      if(v.rearBlend){
        const own=v.side>0?guides.length-1:GUIDE_INTERVALS;
        const opposite=v.side>0?GUIDE_INTERVALS:guides.length-1;
        curve(guides[opposite].rest,v.row,v.h,seam);
        curve(guides[own].rest,v.row,v.h,other);
        point.addScaledVector(seam.sub(other),v.rearBlend);
      }
      radial.set(point.x-this.centerX,Math.max(0,point.y-.309),point.z-.031).normalize();
      // Springy roots stand away from the skull in small coherent locks.
      // The envelope closes at the hairline and gradually relaxes at the tuck.
      const ridge=.5+.5*Math.cos(59*v.u+.8*Math.sin(12*v.u)+6*v.t);
      const rootLoft=(.00045+.00155*ridge**2)*Math.sin(Math.PI*Math.min(1,v.t/.36))*
        smoothstep(v.u,.002,.20)*(1-smoothstep(v.u,.78,.98));
      const part=1-smoothstep(v.u,.60,.88);
      const rise=v.t/.055;
      const rootArch=(.0024+.0038*ridge)*rise*Math.exp(1-rise)*part;
      const leftGuide=guides[v.guide],rightGuide=guides[v.guide+1];
      const rootHeight=lerp((leftGuide.shellPins??leftGuide.pins)[0].lift,(rightGuide.shellPins??rightGuide.pins)[0].lift,v.w);
      const rootContact=.75*rootHeight*Math.exp(-((v.t/.022)**2))*part;
      const lengthWeight=smoothstep(v.t,.43,.68);
      const wave=.00135*Math.sin(18*v.t+19*v.u+1.25*Math.sin(31*v.u))
        +.00070*Math.sin(31*v.t+61*v.u);
      point.addScaledVector(radial,v.lift+rootLoft+rootArch-rootContact+lengthWeight*wave);
      point.x+=(.00063*Math.sin(26*v.u)+.00034*Math.sin(52*v.u+2.1)+.00017*Math.sin(115*v.u))*Math.exp(-((v.t/.065)**2))*part;
      const bank=Math.exp(-((v.t/.018)**2))*(1-smoothstep(v.u,.43,.75));
      const aperture=.00085+.00045*Math.sin(31*v.u+.8*Math.sin(14*v.u));
      point.x+=v.side*aperture*(v.partRoot?.74:1)*bank;
      // The two banks overlap at the crown and turn backwards out of the part.
      const crown=smoothstep(v.u,.29,.67)*(1-smoothstep(v.t,.012,.10));
      point.x+=.0021*Math.sin(17*v.u)*crown;
      point.z-=(.0034+.0026*ridge)*rise*Math.exp(1-rise)*part;
      point.x+=v.dx; point.y+=v.dy; point.z+=v.dz;
      // Sweep upward and behind the top of the ear. The influence fades
      // before the temple roots and the freely hanging posterior lengths.
      const overEar=Math.exp(-((v.t-.423)**2)/.0062)*(1-smoothstep(v.u,.045,.22));
      point.y+=.0069*overEar;point.z-=.0035*overEar;
      point.y-=.0018*Math.exp(-((v.t/.06)**2+(v.u/.11)**2));
      // The photographed hairline rises sooner at one temple. Move the
      // growing bank tangentially along the forehead, including its baby hair.
      const fringe=(1-smoothstep(v.u,.009,.16))*Math.exp(-((v.t-.137)**2)/.0054);
      const temple=v.side<0?.0039*Math.exp(-((v.t-.204)**2)/.00075)*(1-smoothstep(v.u,.01,.12)):0;
      const peak=Math.exp(-((v.t/.012)**2+(v.u/.07)**2));
      const hairlineDrop=v.side*.00355*fringe+temple+.0016*peak;
      point.y-=hairlineDrop;point.z+=.33*hairlineDrop;
      point.x-=.0013*peak;
      if(v.row>PIN)this.groom.collider.limit(point);
      point.toArray(this.base,i*3);
      if(!v.isLock){
        point.toArray(this.base,3*i+3);
        const normals=this.mesh.geometry.attributes.normal.array;
        radial.toArray(normals,3*i);radial.toArray(normals,3*i+3);
      }
    }
    if(!this.folliclePins){
      const bind=follicleBinder(this.model,positions);
      this.folliclePins=this.follicles.map(i=>bind(point.fromArray(this.base,3*i)));
    }
    const skinPoint=new THREE.Vector3(),normal=new THREE.Vector3();
    const scalpCenter=new THREE.Vector3(this.centerX,.309,.031);
    this.follicles.forEach((root,k)=>{
      const pin=this.folliclePins[k];
      if(!pin)return;
      const [a,b,c]=pin.ids,w=pin.weights;
      point.fromArray(positions,3*a).multiplyScalar(w.x)
        .addScaledVector(other.fromArray(positions,3*b),w.y)
        .addScaledVector(other.fromArray(positions,3*c),w.z);
      const original=other.fromArray(this.base,3*root);
      const displacement=seam.subVectors(point,original);
      skinPoint.copy(point);
      THREE.Triangle.getNormal(other.fromArray(positions,3*a),
        radial.fromArray(positions,3*b),point.fromArray(positions,3*c),normal);
      if(normal.dot(other.copy(skinPoint).sub(scalpCenter))<0)normal.negate();
      let arc=0,i=root;
      while(arc<.009){
        const next=this.vertices[i].after;
        const here=point.fromArray(this.base,3*i);
        const segment=next===i?0:here.distanceTo(other.fromArray(this.base,3*next));
        const contact=1-smoothstep(arc,0,.009);
        here.addScaledVector(displacement,contact);
        // Ease out along the local skin plane before joining the styled lock.
        const height=other.subVectors(here,skinPoint).dot(normal);
        here.addScaledVector(normal,contact*(clamp(height,.14*arc,.60*arc)-height));
        here.toArray(this.base,3*i);here.toArray(this.base,3*i+3);
        if(next===i)break;
        arc+=segment;i=next;
      }
    });
    this.writeSurface(true);
    const {fiberRadius,rootCoverage}=this.mesh.geometry.attributes;
    this.rootDensity.updateRoots(this.follicles,this.vertices,this.base,fiberRadius.array,rootCoverage.array);
  }

  writeSurface(refit=false) {
    const geometry=this.mesh.geometry, attribute=geometry.attributes.position;
    const xyz=attribute.array;
    if(refit)xyz.set(this.base);
    const {guides}=this.groom,deltas=this.deltas;
    // All vertices between two guide samples share the same slope.
    guides.forEach((g,i)=>{
      point.set(0,0,0);
      for(let j=PIN;j<STEPS;j++){
        const offset=6*(i*STEPS+j);
        point.toArray(deltas,offset);
        other.subVectors(g.position[j+1],g.rest[j+1]);
        seam.subVectors(other,point).toArray(deltas,offset+3);
        point.copy(other);
      }
      if(i+1<guides.length){
        g.wisp.toArray(this.wispDeltas,6*i);
        other.subVectors(guides[i+1].wisp,g.wisp).toArray(this.wispDeltas,6*i+3);
      }
    });
    const motion=this.motion,radii=geometry.attributes.fiberRadius.array;
    for(let k=0;k<motion.ids.length;k++){
      const i=motion.ids[k],guide=motion.guide[k],row=motion.row[k],offset=4*k;
      const w=motion.weights[offset],h=motion.weights[offset+1],rearBlend=motion.weights[offset+2],softness=motion.weights[offset+3];
      if(row<PIN)point.set(0,0,0); // Both guide endpoints are pinned.
      else{
        const left=6*(guide*STEPS+row);
        sampleDelta(deltas,left,h,point);
        sampleDelta(deltas,left+6*STEPS,h,other);
        point.lerp(other,w);
        if(rearBlend){
          const own=guide>GUIDE_INTERVALS?guides.length-1:GUIDE_INTERVALS;
          const opposite=guide>GUIDE_INTERVALS?GUIDE_INTERVALS:guides.length-1;
          sampleDelta(deltas,6*(opposite*STEPS+row),h,seam);
          sampleDelta(deltas,6*(own*STEPS+row),h,other);
          point.addScaledVector(seam.sub(other),rearBlend);
        }
      }
      if(softness){
        sampleDelta(this.wispDeltas,6*guide,w,other);
        point.addScaledVector(other,softness);
        const side=motion.templeSide[k];
        if(side){
          point.x=side*Math.max(-.00045,side*point.x);
        }
      }
      const j=3*i;
      point.add(other.fromArray(this.base,j));
      if(row>PIN)this.groom.collider.limit(point);
      point.toArray(xyz,j);
      if(radii[i]!==0){xyz[j+3]=xyz[j];xyz[j+4]=xyz[j+1];xyz[j+5]=xyz[j+2];}
    }
    attribute.needsUpdate=true;
    this.density.update(xyz);
    const tangents=geometry.attributes.fiberTangent;
    const bindings=refit?this.allTangents:this.movingTangents;
    for(let k=0;k<bindings.length;k+=3){
      const j=bindings[k];
      point.fromArray(xyz,bindings[k+2]).sub(other.fromArray(xyz,bindings[k+1])).normalize();
      point.toArray(tangents.array,j);
      if(radii[j/3]!==0)point.toArray(tangents.array,j+3);
    }
    tangents.needsUpdate=true;
    const normals=geometry.attributes.normal, n=normals.array;
    const triangles=refit?this.cardIndices:this.movingNormals.triangles;
    const vertices=refit?this.cardVertices:this.movingNormals.vertices;
    const affected=refit?null:this.movingNormals.affected;
    for(const i of vertices){const j=i*3;n[j]=n[j+1]=n[j+2]=0;}
    for(let k=0;k<triangles.length;k+=3){
      const a=triangles[k]*3,b=triangles[k+1]*3,c=triangles[k+2]*3;
      const ux=xyz[b]-xyz[a],uy=xyz[b+1]-xyz[a+1],uz=xyz[b+2]-xyz[a+2];
      const vx=xyz[c]-xyz[a],vy=xyz[c+1]-xyz[a+1],vz=xyz[c+2]-xyz[a+2];
      const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;
      if(!affected||affected[triangles[k]]){n[a]+=nx;n[a+1]+=ny;n[a+2]+=nz;}
      if(!affected||affected[triangles[k+1]]){n[b]+=nx;n[b+1]+=ny;n[b+2]+=nz;}
      if(!affected||affected[triangles[k+2]]){n[c]+=nx;n[c+1]+=ny;n[c+2]+=nz;}
    }
    for(const i of vertices)point.fromArray(n,3*i).normalize().toArray(n,3*i);
    normals.needsUpdate=true;
  }

  reset() {
    this.turnTime=Infinity; this.gustTime=Infinity; this.yaw=0;
    this.hasHeadFrame=false;
    this.groom.reset(); this.writeSurface();
  }

  turn() { if(this.turnTime>=1.4)this.turnTime=0; }
  gust() { this.gustTime=0; }

  advanceTurn(dt){
    this.turnTime+=dt;
    if(this.turnTime<1.4){
      const rate=2*Math.PI/1.4,t=this.turnTime*rate;
      this.yaw=.29*(1-Math.cos(t))**2;
    }else this.yaw=0;
    return this.yaw;
  }

  followHead(frame,posedSkin){
    if(!this.colliderDirty&&this.hasHeadFrame&&this.lastHeadFrame.equals(frame))return;
    this.groom.collider.update(posedSkin);
    this.colliderDirty=false;
    this.inverseRotation.setFromRotationMatrix(frame).invert();
    this.groom.gravity.set(0,-9.81,0).applyQuaternion(this.inverseRotation);
    this.groom.windAxis.set(1,0,0).applyQuaternion(this.inverseRotation);
    // Express both Verlet samples in the new skull frame. Their world-space
    // inertia survives a head turn, while the combed roots follow the scalp.
    if(this.hasHeadFrame){
      this.frameChange.copy(frame).invert().multiply(this.lastHeadFrame);
      for(const guide of this.groom.guides){
        const anchor=guide.rest[PIN-3];
        guide.wisp.add(anchor).applyMatrix4(this.frameChange).sub(anchor).clampLength(0,.025);
        for(let j=PIN+1;j<=STEPS;j++){
          guide.position[j].applyMatrix4(this.frameChange);
          guide.previous[j].applyMatrix4(this.frameChange);
        }
      }
    }
    if(this.hasHeadFrame||!frame.equals(identityFrame))this.groom.activeFor=3;
    this.lastHeadFrame.copy(frame);
    this.hasHeadFrame=true;
  }

  update(dt,wind,frame,posedSkin) {
    let velocity=0,acceleration=0;
    if(frame)this.followHead(frame,posedSkin);
    else{
      // Standalone groom previews have no external pose rig.
      this.advanceTurn(dt);
      if(this.turnTime<1.4){
        const rate=2*Math.PI/1.4,t=this.turnTime*rate;
        velocity=.58*rate*(1-Math.cos(t))*Math.sin(t);
        acceleration=.58*rate*rate*(Math.sin(t)**2+(1-Math.cos(t))*Math.cos(t));
      }
    }
    this.gustTime+=dt;
    const gust=this.gustTime<1.6?1.8*Math.sin(Math.PI*this.gustTime/1.6)**2:0;
    if(!this.groom.update(dt,clamp(wind+gust,-2.4,2.4),acceleration,velocity))return false;
    this.writeSurface(); return true;
  }
}
