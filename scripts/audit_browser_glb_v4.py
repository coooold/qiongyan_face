#!/usr/bin/env python3
"""Audit actual browser-downloaded GLBs, including strided float accessors.

Archives a compact JSON report and a small extracted eye image, never the GLB.
Checks exported eye pixels against the production typed-pixel generator, and
rejects non-white vertex color multipliers on photo-textured skin/eyes.
"""
from pathlib import Path
import argparse,hashlib,io,json,math,struct,subprocess,tempfile
import numpy as np
from PIL import Image

DTYPES={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
COUNTS={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}
TARGETS=['smile','mouthOpen','blink']
SPEC='https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#materials'


def sha(data):return hashlib.sha256(data).hexdigest()


class GLB:
    def __init__(self,path):
        self.path=Path(path);self.raw=self.path.read_bytes()
        magic,version,length=struct.unpack_from('<III',self.raw,0)
        if magic!=0x46546c67 or version!=2 or length!=len(self.raw):raise ValueError('Invalid GLB header or length')
        chunks=[];offset=12
        while offset<len(self.raw):
            n,kind=struct.unpack_from('<II',self.raw,offset);offset+=8
            if offset+n>len(self.raw):raise ValueError('Truncated GLB chunk')
            chunks.append((kind,self.raw[offset:offset+n]));offset+=n
        if not chunks or chunks[0][0]!=0x4e4f534a:raise ValueError('GLB JSON must be the first chunk')
        self.doc=json.loads(chunks[0][1]);self.binary=next(data for kind,data in chunks if kind==0x004e4942)
        self.cache={}

    def accessor(self,index):
        if index in self.cache:return self.cache[index]
        a=self.doc['accessors'][index];dtype=np.dtype(DTYPES[a['componentType']]);width=COUNTS[a['type']]
        if 'sparse'in a:raise ValueError('Sparse accessor found; this browser export audit expects dense data')
        view=self.doc['bufferViews'][a['bufferView']]
        if view.get('buffer',0)!=0:raise ValueError('Unexpected external accessor buffer')
        stride=view.get('byteStride',dtype.itemsize*width);local=a.get('byteOffset',0)
        if stride<dtype.itemsize*width or stride%dtype.itemsize:raise ValueError('Invalid accessor stride')
        last=local+max(a['count']-1,0)*stride+dtype.itemsize*width
        if last>view['byteLength']:raise ValueError('Accessor exceeds bufferView')
        offset=view.get('byteOffset',0)+local
        if offset+last-local>len(self.binary):raise ValueError('Accessor exceeds binary chunk')
        array=np.ndarray((a['count'],width),dtype=dtype,buffer=self.binary,offset=offset,strides=(stride,dtype.itemsize))
        self.cache[index]=array;return array

    def image(self,index):
        item=self.doc['images'][index]
        if 'bufferView'not in item:raise ValueError('Expected embedded image')
        view=self.doc['bufferViews'][item['bufferView']]
        data=self.binary[view.get('byteOffset',0):view.get('byteOffset',0)+view['byteLength']]
        return data,np.asarray(Image.open(io.BytesIO(data)).convert('RGBA'))


def expected_eye(root,options,lighting,out,assets):
    meta=json.loads((root/'dist/assets'/assets['eyeAppearanceFile']).read_text())
    with tempfile.TemporaryDirectory(prefix='eye-check-',dir=out)as folder:
        folder=Path(folder)
        for kind in ['reference','studio']:
            key='eyeTextureFile' if kind=='reference' else 'eyeStudioTextureFile'
            rgba=np.asarray(Image.open(root/'dist/assets'/assets[key]).convert('RGBA'))
            rgba.tofile(folder/f'{kind}.rgba')
        request={'root':str(root),'folder':str(folder),'options':options,'metadata':meta,'lighting':lighting}
        code="""
import {readFileSync,writeFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
const request=JSON.parse(readFileSync(0,'utf8'));
const {generateEyePixels}=await import(pathToFileURL(request.root+'/dist/vendor/EyeAppearance.js'));
const [width,height]=request.metadata.size;
const pixels=kind=>({data:new Uint8ClampedArray(readFileSync(request.folder+'/'+kind+'.rgba')),width,height});
const detail=pixels('studio'),source=pixels(request.lighting);
const output=generateEyePixels(source,request.options,request.metadata,detail);
writeFileSync(request.folder+'/expected.rgba',output.data);
"""
        subprocess.run(['node','--input-type=module','-e',code],input=json.dumps(request),text=True,check=True,capture_output=True)
        w,h=meta['size'];return np.fromfile(folder/'expected.rgba',np.uint8).reshape(h,w,4)


def finite_json(value):
    if isinstance(value,(int,float))and not isinstance(value,bool):return math.isfinite(value)
    if isinstance(value,list):return all(finite_json(x)for x in value)
    if isinstance(value,dict):return all(finite_json(x)for x in value.values())
    return True


def main():
    root=Path(__file__).resolve().parents[1]
    ap=argparse.ArgumentParser();ap.add_argument('--glb',required=True);ap.add_argument('--settings')
    ap.add_argument('--name');ap.add_argument('--out',default=str(root/'scripts/data/v4/browser'))
    ap.add_argument('--expected-level',type=int,choices=[0,1,2]);ap.add_argument('--expected-lashes',choices=['on','off'])
    ap.add_argument('--expected-lash-count',type=int);ap.add_argument('--expected-neutral-weights',action='store_true')
    ap.add_argument('--baseline-glb',help='Optional same-topology pre-fix export for exact oral color comparison')
    ap.add_argument('--expected-pupil-type');ap.add_argument('--expected-pupil-scale',type=float);ap.add_argument('--expected-iris-color')
    args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    glb=GLB(args.glb);g=glb.doc;name=args.name or Path(args.glb).stem
    report={'file_name':Path(args.glb).name,'sha256':sha(glb.raw),'bytes':len(glb.raw),
        'source':'Actual browser download; no synthetic test GLB substituted.','errors':[],'checks':{},'accessors':[],
        'primitives':[],'images':[],'shader_variant':[],'specification':SPEC}
    errors=report['errors']
    def check(name,value,message):
        report['checks'][name]=bool(value)
        if not value:errors.append(message)
    check('single_embedded_buffer',len(g['buffers'])==1 and 'uri'not in g['buffers'][0],'Expected one embedded buffer')
    check('all_json_numbers_finite',finite_json(g),'Non-finite GLB JSON number')
    for i,a in enumerate(g['accessors']):
        values=glb.accessor(i);finite=bool(np.isfinite(values).all());view=g['bufferViews'][a['bufferView']]
        report['accessors'].append({'index':i,'componentType':a['componentType'],'type':a['type'],'count':a['count'],
            'byteStride':view.get('byteStride',values.dtype.itemsize*values.shape[1]),'byteOffset':a.get('byteOffset',0),
            'finite':finite,'actual_min':values.min(0).tolist(),'actual_max':values.max(0).tolist()})
        if not finite:errors.append(f'Accessor{i} has non-finite values')
    check('all_accessor_values_finite',all(x['finite']for x in report['accessors']),'Invalid accessor floats')
    headnodes=[n for n in g.get('nodes',[])if n.get('name')=='GNM_Bald_Reference']
    check('one_head_node',len(headnodes)==1,'Expected exactly one exported head node')
    extras=headnodes[0].get('extras',{})if headnodes else {};eyes=extras.get('eyes',{});lashes=extras.get('eyelashes',{})
    level=extras.get('subdivision',{}).get('level');enabled=bool(lashes.get('enabled'))
    report['export_state']={'eyes':eyes,'eyelashes':{k:lashes.get(k)for k in ['enabled','settings','vertexCount','triangleCount','lashCount','sharedHeadMorphWeights']},
        'hair':extras.get('hair'),'subdivision':extras.get('subdivision'),'totalTriangles':extras.get('totalTriangles')}
    if args.expected_level is not None:check('expected_subdivision_level',level==args.expected_level,'Unexpected subdivision level')
    if args.expected_lashes is not None:check('expected_lash_enable_state',enabled==(args.expected_lashes=='on'),'Unexpected lash enabled state')
    for option,expected in [('pupilType',args.expected_pupil_type),('pupilScale',args.expected_pupil_scale),('irisColor',args.expected_iris_color)]:
        if expected is not None:check('expected_'+option,eyes.get(option)==expected,'Unexpected eye option '+option)
    check('no_scalp_hair_metadata',extras.get('hair')is False,'Missing/incorrect bald-head metadata')
    total=0;headtri=0;lashtri=0;eye_image_ids=set();unlit_eye=True;white_photo=True;vertex_counts=set();morph_names=[]
    all_head_ids=[];all_lash_ids=[];photo_ids=[];oral_ids=[];oral_records=[];mesh_weights=[];target_references=[]
    for mi,mesh in enumerate(g.get('meshes',[])):
        targetnames=mesh.get('extras',{}).get('targetNames');morph_names.append(targetnames)
        check(f'mesh{mi}_target_names',targetnames==TARGETS,'Morph names/order must be smile,mouthOpen,blink')
        weights=mesh.get('weights',[0,0,0]);check(f'mesh{mi}_weights',len(weights)==3 and finite_json(weights),'Invalid morph weights')
        mesh_weights.append(weights)
        if args.expected_neutral_weights:check(f'mesh{mi}_neutral_weights',weights==[0,0,0],'Expected neutral shared morph weights')
        for pi,p in enumerate(mesh['primitives']):
            attrs=p['attributes'];count=g['accessors'][attrs['POSITION']]['count'];vertex_counts.add(count)
            indices=glb.accessor(p['indices']).reshape(-1)if'indices'in p else np.arange(count)
            check(f'mesh{mi}_primitive{pi}_indices',p.get('mode',4)==4 and len(indices)%3==0 and int(indices.max())<count,'Invalid triangle indices')
            tri=len(indices)//3;total+=tri;matid=p.get('material',0);material=g['materials'][matid]
            unique_indices=np.unique(indices)
            if matid<7:headtri+=tri;all_head_ids.append(unique_indices)
            else:lashtri+=tri;all_lash_ids.append(unique_indices)
            if matid in [0,4,5,6]:photo_ids.append(unique_indices)
            if matid in [1,2,3]:oral_ids.append(unique_indices)
            consistent=all(g['accessors'][idx]['count']==count for idx in attrs.values())
            targets=p.get('targets',[])
            target_references.append(targets)
            consistent&=len(targets)==3 and all(set(t)=={'POSITION','NORMAL'}for t in targets)
            consistent&=all(g['accessors'][idx]['count']==count and g['accessors'][idx]['componentType']==5126 for t in targets for idx in t.values())
            check(f'mesh{mi}_primitive{pi}_accessor_counts',consistent,'Base/morph accessor count or float type mismatch')
            info={'mesh':mi,'primitive':pi,'material':matid,'triangles':tri,'vertex_count':count,'attributes':attrs,
                'index_range':[int(indices.min()),int(indices.max())],'unique_indexed_vertices':len(unique_indices),
                'targets':targets,'target_count':len(targets),'attribute_counts_match':bool(consistent)}
            if 'COLOR_0'in attrs:
                colors=glb.accessor(attrs['COLOR_0'])[unique_indices]
                info['indexed_color_min']=colors.min(0).tolist();info['indexed_color_max']=colors.max(0).tolist()
                info['indexed_color_mean']=colors.astype(float).mean(0).tolist()
                if matid in [0,4,5,6] and np.max(np.abs(colors-1))>1e-6:
                    white_photo=False;errors.append(f'Primitive{pi}/material{matid}: non-white COLOR_0 multiplies the photo texture; runtime vertexColors=false is not preserved')
                if matid in [1,2,3]:
                    oral_records.append({'material':matid,'vertices':len(unique_indices),'white_vertices':int(np.all(np.abs(colors-1)<1e-6,axis=1).sum()),
                        'color_min':colors.min(0).tolist(),'color_max':colors.max(0).tolist()})
            report['primitives'].append(info)
            pbr=material.get('pbrMetallicRoughness',{});unlit='KHR_materials_unlit'in material.get('extensions',{})
            texture=pbr.get('baseColorTexture',{}).get('index');image_id=g['textures'][texture]['source']if texture is not None else None
            report['shader_variant'].append({'material':matid,'name':material.get('name'),'unlit':unlit,'baseColorFactor':pbr.get('baseColorFactor',[1,1,1,1]),
                'base_color_texture':texture,'embedded_image':image_id,'has_COLOR_0':'COLOR_0'in attrs,
                'extensions':list(material.get('extensions',{}))})
            if matid in [4,5,6]:unlit_eye&=unlit;eye_image_ids.add(image_id)
    report['triangles']={'total':total,'head':headtri,'eyelashes':lashtri};report['vertex_counts']=sorted(vertex_counts);report['target_names']=morph_names
    report['shared_morph_weights']={'mesh_weights':mesh_weights,'node_weight_overrides':[n.get('weights')for n in g.get('nodes',[])],
        'all_primitive_target_accessor_references_equal':all(t==target_references[0]for t in target_references)}
    check('one_mesh_for_head_and_lashes',len(g.get('meshes',[]))==1,'Expected one merged head/lash mesh')
    check('all_primitive_targets_shared',all(t==target_references[0]for t in target_references),'Head/lash primitive morph accessors differ')
    photo_union=np.unique(np.concatenate(photo_ids));oral_union=np.unique(np.concatenate(oral_ids));shared=np.intersect1d(photo_union,oral_union)
    report['oral_color_integrity']={'vertices_shared_with_photo_groups':len(shared),'materials':oral_records}
    check('oral_colors_retained',len(shared)==0 and len(oral_records)==3 and all(r['white_vertices']==0 for r in oral_records),'Oral colors were neutralized or share photo vertices')
    if args.expected_lash_count is not None:check('expected_lash_count',lashes.get('lashCount')==args.expected_lash_count,'Unexpected eyelash count')
    if enabled:
        head_ids=np.unique(np.concatenate(all_head_ids));lash_ids=np.unique(np.concatenate(all_lash_ids))if all_lash_ids else np.array([],dtype=int)
        separate=len(lash_ids)>0 and len(np.intersect1d(head_ids,lash_ids))==0 and int(lash_ids.min())==int(head_ids.max())+1
        report['lash_index_integrity']={'head_max_index':int(head_ids.max()),'lash_index_range':[int(lash_ids.min()),int(lash_ids.max())]if len(lash_ids)else None,
            'unique_lash_vertices':len(lash_ids),'metadata_lash_vertices':lashes.get('vertexCount'),'disjoint_and_appended':separate,'morph_displacements':[]}
        check('lash_indices_appended_once',separate and len(lash_ids)==lashes.get('vertexCount'),'Lash indices overlap head or metadata vertex count differs')
        lash_neutral=all('indexed_color_min'not in p or (max(abs(x-1)for x in p['indexed_color_min'])<1e-6 and max(abs(x-1)for x in p['indexed_color_max'])<1e-6)for p in report['primitives']if p['material']>=7)
        check('lash_vertex_color_multiplier_neutral',lash_neutral,'Lash material base color is multiplied by non-white vertex colors')
        if len(lash_ids):
            for label,target in zip(TARGETS,target_references[0]):
                delta=glb.accessor(target['POSITION'])[lash_ids];length=np.linalg.norm(delta,axis=1)
                report['lash_index_integrity']['morph_displacements'].append({'name':label,'max_delta_m':float(length.max()),'nonzero_vertices':int((length>1e-10).sum()),'finite':bool(np.isfinite(delta).all())})
    if args.baseline_glb:
        baseline=GLB(args.baseline_glb);comparison={'baseline_sha256':sha(baseline.raw),'materials':[]}
        for mid in [1,2,3]:
            old=next(p for p in baseline.doc['meshes'][0]['primitives']if p['material']==mid)
            new=next(p for p in g['meshes'][0]['primitives']if p['material']==mid)
            oi=np.unique(baseline.accessor(old['indices']));ni=np.unique(glb.accessor(new['indices']));same_indices=np.array_equal(oi,ni)
            oc=baseline.accessor(old['attributes']['COLOR_0'])[oi];nc=glb.accessor(new['attributes']['COLOR_0'])[ni]
            exact=same_indices and np.array_equal(oc,nc)
            comparison['materials'].append({'material':mid,'indices_identical':same_indices,'colors_identical':exact,'max_abs_change':float(np.abs(oc-nc).max())if oc.shape==nc.shape else None})
        report['oral_baseline_comparison']=comparison
        check('oral_colors_match_baseline_exactly',all(r['colors_identical']for r in comparison['materials']),'Oral colors changed from the pre-fix browser export')
    check('photo_texture_vertex_colors_neutral',white_photo,'Textured skin/eye vertex colors darken exported appearance')
    if level in [0,1,2]:check('official_head_triangle_count',headtri==35324*4**level,'Official head triangle count differs')
    check('metadata_triangle_count',total==extras.get('totalTriangles'),'Total triangle metadata differs from indices')
    check('lash_geometry_matches_enabled',bool(lashtri)==enabled and lashtri==lashes.get('triangleCount',0),'Lash geometry does not match enabled/count metadata')
    if not enabled:check('disabled_lashes_have_zero_vertices',lashes.get('vertexCount')==0 and lashes.get('lashCount')==0,'Disabled lash metadata has residual vertices/lashes')
    check('exactly_two_embedded_images',len(g.get('images',[]))==2 and all('bufferView'in x and 'uri'not in x for x in g.get('images',[])),'Expected two embedded images, no external URI')
    check('one_shared_eye_image',len(eye_image_ids)==1 and None not in eye_image_ids,'Eye materials do not share one image')
    check('reference_eye_unlit',unlit_eye,'Reference eye material lacks KHR_materials_unlit')
    for i,item in enumerate(g.get('images',[])):
        data,rgba=glb.image(i);report['images'].append({'index':i,'mimeType':item.get('mimeType'),'bytes':len(data),'sha256':sha(data),'decoded_rgba_sha256':sha(rgba.tobytes()),'size':[rgba.shape[1],rgba.shape[0]]})
    if len(eye_image_ids)==1 and None not in eye_image_ids:
        current_fit=json.loads((root/'dist/assets/fitted.json').read_text())
        declared=json.loads(Path(args.settings).read_text()) if args.settings else current_fit
        eye_keys=['eyeTextureFile','eyeStudioTextureFile','eyeAppearanceFile']
        check('eye_asset_fields_present',all(isinstance(declared.get(k),str) and declared[k] for k in eye_keys),'Downloaded settings must declare all three eye resource fields')
        eye_assets={key:declared.get(key,current_fit.get(key)) for key in eye_keys}
        check('eye_assets_match_current_fit',all(eye_assets[k]==current_fit.get(k) for k in eye_assets),'Downloaded eye resource pointers differ from the current fitted model')
        eyeid=next(iter(eye_image_ids));_,actual=glb.image(eyeid);expected=expected_eye(root,eyes,'reference'if unlit_eye else'studio',out,eye_assets)
        matches={}
        if actual.shape==expected.shape:
            for orientation,pixels in [('identity',expected),('vertical_flip',expected[::-1])]:
                diff=np.abs(actual.astype(float)-pixels.astype(float));matches[orientation]={'max_absolute_error':float(diff.max()),'mean_absolute_error':float(diff.mean()),'identical':bool(np.array_equal(actual,pixels))}
        report['eye_atlas_pixel_comparison']={'state':eyes,'image_index':eyeid,'expected_generator':'dist/vendor/EyeAppearance.js generateEyePixels','resource_files':eye_assets,'resource_sha256':{k:sha((root/'dist/assets'/v).read_bytes()) for k,v in eye_assets.items()},'orientation_candidates':matches}
        check('embedded_eye_matches_actual_state',any(v['max_absolute_error']<=1 for v in matches.values()),'Embedded eye image differs from the generated custom appearance')
        thumb=Image.fromarray(actual);thumb.thumbnail((512,512));thumb.save(out/(name+'-embedded-eye.png'))
    if args.settings:
        data=Path(args.settings).read_bytes();settings=json.loads(data);summary={k:settings.get(k)for k in ['format','version','fitRevision','eyes','lashes','quality','light','material','expression','hasHair','hasScalpHair','hasEyelashes','subdivision']}
        report['settings_json']={'filename':Path(args.settings).name,'sha256':sha(data),'bytes':len(data),'snapshot':summary,'all_numbers_finite':finite_json(settings)}
        check('settings_eye_state_matches_glb',settings.get('eyes')==eyes,'JSON and GLB eye appearance differ')
        check('settings_lash_state_matches_glb',bool(settings.get('lashes',{}).get('enabled'))==enabled,'JSON and GLB lash state differ')
        check('settings_no_hair',settings.get('hasHair')is False and settings.get('hasScalpHair')is False,'JSON bald-head flags incorrect')
        if settings.get('quality')!=level:report['settings_json']['snapshot_note']='JSON and GLB were downloaded at different quality selections; appearance/lash state is compared independently.'
    report['status']='pass'if not errors else'rejected'
    report['notes']=['Accessor buffers are decoded with byteStride and accessor/bufferView byteOffset; no contiguous-layout assumption.',
        'GLTF COLOR_0 is a linear base-color multiplier, including on unlit textured primitives; non-white values are rejected for the photo skin/eyes.',
        'The GLB and full settings JSON are not archived here; their original download hashes identify the inspected files.',
        'Correct morph accessors confirm export structure, not every animation endpoint clearance.',
        'A zero smile/mouthOpen lash delta is retained when those local mouth controls do not move the eyelid binding; all primitives still share the same three morph accessors and weights.']
    target=out/(name+'-audit.json');target.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({'report':str(target),'status':report['status'],'sha256':report['sha256'],'triangles':report['triangles'],'eye_state':eyes,'eye_pixel_comparison':report.get('eye_atlas_pixel_comparison'),'errors':errors},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
