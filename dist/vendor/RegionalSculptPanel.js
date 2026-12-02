import {sculptRegions} from './RegionalSculpt.js';

export function mountSculptPanel(root,read,write) {
  const group=root.querySelector('[name=area]');
  const part=root.querySelector('[name=part]');
  const side=root.querySelector('[name=side]');
  const fields=root.querySelector('.sculpt-fields');
  const editHistory=[],redoHistory=[];
  let gesture=null;
  const region=()=>sculptRegions[group.value][part.selectedIndex];
  const keys=axis=>(region().pair ? (side.value==='both'?['L','R']:[side.value]) : ['C']).map(s=>[region().name,s,axis].join('/'));
  function remember(before) {
    if(before===read()) return;
    editHistory.push(before);
    if(editHistory.length>100) editHistory.shift();
    redoHistory.length=0;
  }
  function refresh() {
    for(const input of fields.querySelectorAll('input')) {
      const values=keys(input.dataset.axis).map(key=>read()[key]??50);
      input.value=values[0];
      input.style.setProperty('--range-progress',values[0]+'%');
      input.parentElement.querySelector('output').value=values.every(v=>v===values[0])?values[0]:values.join(' / ');
    }
    root.querySelector('[data-undo]').disabled=!editHistory.length;
    root.querySelector('[data-redo]').disabled=!redoHistory.length;
  }
  function draw() {
    fields.replaceChildren();
    side.disabled=!region().pair;
    if(!region().pair) side.value='both';
    region().axes.forEach((axis,i)=>{
      const row=document.createElement('div');
      row.className='slider-field';
      const input=document.createElement('input');
      input.id='sculpt-axis-'+i;input.type='range';input.min=0;input.max=100;input.step=1;input.dataset.axis=axis;
      const header=document.createElement('div');header.className='control-label';
      const label=document.createElement('label');label.htmlFor=input.id;label.textContent=axis;
      const output=document.createElement('output');output.htmlFor.add(input.id);
      header.append(label,output);row.append(header,input);fields.append(row);
    });
    refresh();
  }
  function list() {
    part.replaceChildren(...sculptRegions[group.value].map(r=>new Option(r.name,r.name)));
    draw();
  }
  group.replaceChildren(...Object.keys(sculptRegions).map(g=>new Option(g,g)));
  group.onchange=list;part.onchange=draw;side.onchange=refresh;
  fields.oninput=event=>{
    gesture??=read();
    const next={...read()};
    for(const key of keys(event.target.dataset.axis)) {
      if(event.target.valueAsNumber===50) delete next[key];else next[key]=event.target.valueAsNumber;
    }
    write(next);refresh();
  };
  fields.onchange=()=>{if(gesture){remember(gesture);gesture=null;refresh();}};
  root.querySelector('[data-part-reset]').onclick=()=>{
    const before=read(),next={...before};
    for(const axis of region().axes) for(const key of keys(axis)) delete next[key];
    write(next);remember(before);refresh();
  };
  for(const [button,from,to] of [['[data-undo]',editHistory,redoHistory],['[data-redo]',redoHistory,editHistory]]) {
    root.querySelector(button).onclick=()=>{if(from.length){to.push(read());write(from.pop());refresh();}};
  }
  list();
  return {refresh,clearHistory(){editHistory.length=0;redoHistory.length=0;gesture=null;refresh();}};
}
