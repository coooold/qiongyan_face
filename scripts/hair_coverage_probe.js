/* Run inside the same browser as audit_hair_preview.py. Exercise finite-width
 * strands at several subpixel positions independently of the portrait fit. */
async ({software})=>{
  const THREE=await import('./vendor/three.module.js');
  const {hairMaterial,prepareSoftwareFibers}=await import('./vendor/HairOptics.js');
  const {CanvasMeshRenderer}=await import('./vendor/SoftwareRenderer.js');
  const renderer=software?new CanvasMeshRenderer():new THREE.WebGLRenderer({alpha:true,antialias:true,preserveDrawingBuffer:true});
  const size=64,diameter=.24;
  renderer.setPixelRatio(1);renderer.setSize(size,size,false);renderer.setClearColor(0,0);
  const scene=new THREE.Scene(),camera=new THREE.OrthographicCamera(-.032,.032,.032,-.032,.01,2);
  camera.position.z=.5;camera.lookAt(0,0,0);
  const geometry=new THREE.BufferGeometry();
  const xyz=[-.023,0,0,-.023,0,0,.023,0,0,.023,0,0];
  geometry.setAttribute('position',new THREE.Float32BufferAttribute(xyz,3));
  for(const [name,value] of [['fiberTangent',[1,0,0]],['normal',[0,0,1]],['color',[1,1,1]],['uv',[.5,.5]],['fiberDepth',[0]]]){
    geometry.setAttribute(name,new THREE.Float32BufferAttribute(Array(4).fill(value).flat(),value.length));
  }
  const radius=diameter*.001/2;
  geometry.setAttribute('fiberRadius',new THREE.Float32BufferAttribute([-radius,radius,-radius,radius],1));
  geometry.setIndex([0,2,1,1,2,3]);geometry.addGroup(0,6,1);
  const portrait={value:true},cards=hairMaterial(portrait,false),fibers=hairMaterial(portrait,true);
  fibers.userData.viewportHeight.value=size;
  const mesh=new THREE.Mesh(geometry,[cards,fibers]);
  mesh.userData.headAccessory=true;
  mesh.userData.projectFibers=(...args)=>prepareSoftwareFibers([0,2],...args);
  mesh.frustumCulled=false;scene.add(mesh);
  let brokenColumns=0,minCoverage=1,maxCoverage=0,sum=0,columns=0;
  for(const tilt of [0,Math.PI/4]){
    mesh.rotation.y=tilt;
    for(const phase of [.05,.20,.35,.50,.65,.80,.95]){
      mesh.position.y=.001*phase;renderer.render(scene,camera);
      let rgba;
      if(software)rgba=renderer.context.getImageData(0,0,size,size).data;
      else{
        const gl=renderer.getContext();rgba=new Uint8Array(size*size*4);
        gl.readPixels(0,0,size,size,gl.RGBA,gl.UNSIGNED_BYTE,rgba);
      }
      for(let x=20;x<44;x++){
        let total=0;
        for(let y=0;y<size;y++)total+=rgba[(y*size+x)*4+3]/255;
        if(total<1/255)brokenColumns++;
        minCoverage=Math.min(minCoverage,total);maxCoverage=Math.max(maxCoverage,total);
        sum+=total;columns++;
      }
    }
  }
  geometry.dispose();cards.dispose();fibers.dispose();renderer.dispose();
  return {diameterPx:diameter,columns,brokenColumns,minCoverage,maxCoverage,meanCoverage:sum/columns};
}
