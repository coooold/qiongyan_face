#!/usr/bin/env python3
"""Audit a real downloaded v16 GLB against its frozen gaze and actual app endpoints.

Only the compact JSON report is retained. Temporary reconstruction buffers and
the input GLB are never copied into the repository.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import tempfile

import numpy as np
from PIL import Image
from audit_browser_glb_v4 import GLB, expected_eye, finite_json

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_NAMES = ['neutral', 'smileClosed', 'anger', 'pride']
LEGACY_NAMES = ['neutral', 'smile', 'mouthOpen', 'blink']

NODE_RECONSTRUCTION = r"""
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import zlib from 'node:zlib';
import {pathToFileURL} from 'node:url';
const request=JSON.parse(fs.readFileSync(0,'utf8')),root=request.root,assets=path.join(root,'dist/assets'),folder=request.folder;
const read=p=>{const b=fs.readFileSync(p);return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);};
const module=name=>import(pathToFileURL(path.join(root,'dist/vendor',name)));
const [THREE,{parseContainer,GNMHeadModel},{SubdivisionSurface},{SymmetricDeformation},{EyeGazeRig},{EyelashGeometry}]=await Promise.all([
  module('three.module.js'),module('GNMModel.js'),module('SubdivisionSurface.js'),module('SymmetricDeformation.js'),module('EyeGaze.js'),module('EyelashGeometry.js')]);
const packed=zlib.gunzipSync(fs.readFileSync(path.join(assets,'gnm_head_web.bin.gz'))),data=parseContainer(packed.buffer.slice(packed.byteOffset,packed.byteOffset+packed.byteLength));
const model=new GNMHeadModel(data.meta,data.sections);model.attachUvs(parseContainer(read(path.join(assets,'gnm_head_uvs.bin'))).sections);
const fit=request.fit,settings=request.settings,pose=request.pose,expressions=JSON.parse(fs.readFileSync(path.join(assets,'expressions.json')));
const bind=new Float32Array(read(path.join(assets,fit.displacementFile))),blinkCorrective=new Float32Array(read(path.join(assets,fit.blinkCorrectiveFile)));
model.template=Float32Array.from(model.template,(v,i)=>v+bind[i]);model.setIdentityVector(fit.identity);model.setExpressionVector(fit.expression);
const restPositions=new Float32Array(model.numRenderVertices*3);model.computeVertices(restPositions);
const faceSymmetrySpec=JSON.parse(fs.readFileSync(path.join(assets,fit.faceSymmetryFile))),faceSymmetry=new SymmetricDeformation(model,faceSymmetrySpec);
const center=(cid,pupil)=>{let n=0;const sum=[0,0,0];for(let i=0;i<model.numVertices;i++)if(model.componentId[i]===cid&&(!pupil||model.materialId[i]===6)){n++;for(let k=0;k<3;k++)sum[k]+=restPositions[i*3+k];}return sum.map(v=>v/n);};
const source=fs.readFileSync(path.join(root,'dist/app.js'),'utf8');
const take=name=>{const start=source.indexOf('function '+name+'(');if(start<0)throw Error('Missing app function '+name);return source.slice(start,source.indexOf('\n}',start)+2);};
const {RegionalSculpt}=await module('RegionalSculpt.js');
const regionalSculpt=new RegionalSculpt(model,restPositions,faceSymmetrySpec);
const {ReferenceExpressions,referenceMorphNames}=await module('ReferenceExpressions.js');
const referenceRig=settings.referenceWeights?new ReferenceExpressions(regionalSculpt,restPositions,new Float32Array(read(path.join(assets,'reference-smile.bin'))),settings.referenceStrengthCaps??{}):null;
if(settings.referenceBrowMaskFile)referenceRig.browMask=new Int8Array(read(path.join(assets,'reference-brow-mask.bin')));
const state={regionalShape:settings.regionalShape,shape:settings.shape,expression:{smile:0,mouthOpen:0,blink:0}};
const referenceBlinkField=settings.referenceBlinkFile?new Float32Array(read(path.join(assets,'reference-blink-rim.bin'))):null;
const context=vm.createContext({regionalSculpt,referenceRig,referenceBlinkField,THREE,model,fit,expressions,state,restPositions,blinkCorrective,faceSymmetry,eyeCenters:[center(1,false),center(2,false)],irisCenters:[center(1,true),center(2,true)],gaussian:(v,c,s)=>Math.exp(-(((v-c)/s)**2))});
vm.runInContext(take('composeExpression')+'\n'+take('sculpt'),context);
const level=request.level,surface=new SubdivisionSurface(model),topology=surface.getTopology(level),gaze=new EyeGazeRig(model,restPositions),lashes=new EyelashGeometry(model,restPositions,faceSymmetrySpec);
const {HeadPoseRig,normalizeHeadPose}=await module('HeadPose.js');
const headPose=normalizeHeadPose(settings.headPose),neck=new HeadPoseRig(model,restPositions,faceSymmetrySpec);
neck.setPose(request.appliedHeadPose);
lashes.configure(settings.lashes);
const write=(name,array)=>fs.writeFileSync(path.join(folder,name),Buffer.from(array.buffer,array.byteOffset,array.byteLength));
write('unadjusted-native.bin',restPositions.subarray(0,model.numVertices*3));
write('head-indices.bin',topology.index);write('head-uv.bin',topology.uv);
write('head-components.bin',Uint8Array.from(topology.renderToVertex,i=>topology.componentId[i]));
const endpoints=[];
for(const name of request.names){
  const expression={smile:0,mouthOpen:0,blink:0};
  if(name in expression)expression[name]=1;
  model.setExpressionVector(context.composeExpression(expression));const coarse=new Float32Array(model.numRenderVertices*3);model.computeVertices(coarse);context.sculpt(coarse,expression,referenceMorphNames.includes(name)?{[name]:1}:null);
  const lash= lashes.evaluate(coarse);write(name+'-lash-position.bin',lash.positions);write(name+'-lash-normal.bin',lash.normals);
  if(name==='neutral'){write('neutral-native-ungazed.bin',coarse.subarray(0,model.numVertices*3));write('lash-indices.bin',lash.index);}
  gaze.applyNative(coarse,pose);const p=surface.evaluate(neck.inHeadFrame(coarse,coarse),level),n=surface.computeNormals(p,level);
  write(name+'-head-position.bin',p);write(name+'-head-normal.bin',n);endpoints.push({name,headVertices:p.length/3,lashVertices:lash.positions.length/3});
}
fs.writeFileSync(path.join(folder,'expected.json'),JSON.stringify({level,headPose,headFrame:neck.frame.toArray(),headVertices:topology.vertexCount,headTriangles:topology.triangleCount,groups:topology.groups,endpoints,lashMetadata:lashes.getMetadata(),gazeMetadata:gaze.exportState(settings.gaze,pose),identity:Array.from(model.identity)}));
"""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def difference(actual, expected):
    if actual.shape != expected.shape:
        return {'shape_matches': False, 'actual_shape': list(actual.shape), 'expected_shape': list(expected.shape), 'maximum': None, 'rms': None}
    d = actual.astype(np.float64)-expected.astype(np.float64)
    return {'shape_matches': True, 'maximum': float(np.abs(d).max(initial=0)), 'rms': float(np.sqrt(np.mean(d*d))) if d.size else 0.}


def normal_angle(actual, expected):
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a*b, axis=1))).max(initial=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--glb', type=Path, required=True)
    ap.add_argument('--settings', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=ROOT/'scripts/data/v16/browser/browser-export-audit-v16.json')
    ap.add_argument('--regional-edits', action='store_true', help='Audit an edited face and also compare its unadjusted fitted native baseline.')
    ap.add_argument('--head-follow', action='store_true', help='Reconstruct the frozen head and eye poses from a coordinated camera-follow export.')
    args = ap.parse_args(); args.out.parent.mkdir(parents=True, exist_ok=True)
    assets = ROOT/'dist/assets'; fit_path = assets/'fitted.json'; fit_bytes = fit_path.read_bytes(); fit = json.loads(fit_bytes)
    settings = json.loads(args.settings.read_text()); glb = GLB(args.glb); doc = glb.doc
    names = REFERENCE_NAMES if 'referenceWeights' in settings else LEGACY_NAMES
    if 'blink' in settings.get('referenceWeights', {}):
        names = REFERENCE_NAMES + ['blink']
    slider_names = names[1:]
    if 'referenceBrowMaskFile' in settings:
        names = names + ['angerBrow', 'prideBrow']
    checks, errors = {}, []

    def check(name, result):
        checks[name] = bool(result)
        if not result:
            errors.append(name)

    nodes = [n for n in doc.get('nodes', []) if n.get('name') == 'GNM_Bald_Reference']
    assert len(nodes) == 1, 'Expected one actual head node'
    node = nodes[0]; extras = node['extras']; mesh = doc['meshes'][node['mesh']]; primitive = mesh['primitives'][0]
    pose = extras['gaze']['appliedPose']; level = extras['subdivision']['level']
    report = {'status': 'running', 'source': 'Actual browser-downloaded GLB and settings; no synthetic GLB substituted.',
              'glb_file_name': args.glb.name, 'glb_sha256': sha(args.glb), 'glb_bytes': len(glb.raw), 'settings_sha256': sha(args.settings),
              'fit_at_audit_start_sha256': hashlib.sha256(fit_bytes).hexdigest(),
              'native_sha256': sha(assets/fit['verticesFile']), 'bind_sha256': sha(assets/fit['displacementFile']),
              'module_sha256': {name: sha(ROOT/name) for name in ['dist/app.js', 'dist/vendor/RegionalSculpt.js', 'dist/vendor/ReferenceExpressions.js', 'dist/vendor/EyeGaze.js', 'dist/vendor/EyeAppearance.js', 'dist/vendor/EyeCatchlight.js', 'dist/vendor/GLTFExporter.js', 'dist/vendor/EyelashGeometry.js']},
              'checks': checks, 'errors': errors, 'gaze': {'requested': extras['gaze']['settings'], 'glb_frozen_applied_pose': pose,
              'later_settings_applied_pose': settings['eyeGaze']['appliedPose'],
              'comparison_policy': 'Reconstruct geometry from the GLB frozen appliedPose. A later settings download may contain a different, further-settled appliedPose.'},
              'export_time_head_refinement_status': extras.get('headRefinement', {}).get('status'),
              'metadata_status_policy': 'Export-time review status is recorded, not compared with the later publication status. Geometry hashes, inputs, pose and actual binary endpoints are hard checks.'}
    check('one_mesh_and_one_embedded_buffer', len(doc.get('meshes', [])) == 1 and len(doc.get('buffers', [])) == 1 and 'uri' not in doc['buffers'][0])
    head_pose = settings.get('headPose', {'yaw': 0, 'pitch': 0})
    applied_head = extras.get('appliedHeadPose', head_pose)
    if not any(applied_head.values()):
        check('no_node_transform', not any(k in node for k in ['matrix', 'translation', 'rotation', 'scale']))
    check('all_json_and_accessors_finite', finite_json(doc) and all(np.isfinite(glb.accessor(i)).all() for i in range(len(doc['accessors']))))
    check('s2_with_neutral_shared_morph_weights', level == settings['quality'] == 2 and mesh.get('weights') == [0] * (len(names)-1))
    if 'referenceWeights' in settings:
        report['closed_smile_sha256'] = sha(assets/'reference-smile.bin')
        check('closed_smile_file', settings.get('closedSmileFile') == 'reference-smile.bin')
        if 'referenceStrengthCaps' in extras or 'referenceStrengthCaps' in settings:
            check('reference_strength_caps', extras.get('referenceStrengthCaps') == settings.get('referenceStrengthCaps') == {'smileClosed': .55, 'anger': .80})
        if 'referenceBrowMaskFile' in settings:
            report['reference_brow_mask_sha256'] = sha(assets/'reference-brow-mask.bin')
            check('reference_brow_mask_file', extras.get('referenceBrowMaskFile') == settings['referenceBrowMaskFile'] == 'reference-brow-mask.bin')
        if 'referenceBlinkFile' in settings:
            report['reference_blink_sha256'] = sha(assets/'reference-blink-rim.bin')
            check('reference_blink_file', settings['referenceBlinkFile'] == 'reference-blink-rim.bin')
        check('neutral_reference_settings_match_export', settings.get('referenceWeights') == dict.fromkeys(slider_names, 0) and settings.get('referenceMorphWeights') == dict.fromkeys(names[1:], 0))
    check('named_morph_targets', mesh.get('extras', {}).get('targetNames') == names[1:] and all(len(p.get('targets', [])) == len(names)-1 for p in mesh['primitives']))
    check('one_shared_position_normal_morph_set', all(p['attributes'] == primitive['attributes'] and p['targets'] == primitive['targets'] for p in mesh['primitives']))
    if args.regional_edits:
        check('regional_edit_payload', bool(settings.get('regionalShape')) and extras.get('regionalShape') == settings['regionalShape'])
    else:
        check('regional_controls_neutral', not settings.get('regionalShape') and not extras.get('regionalShape'))
    check('neutral_manual_shape_and_expression', all(v == 0 for v in settings['shape'].values()) and all(v == 0 for v in settings['expression'].values()))
    check('requested_gaze_consistent', extras['gaze']['settings'] == settings['gaze'] == settings['eyeGaze']['settings'] == {'yaw': 12, 'pitch': 4, 'followCamera': args.head_follow})
    reference_eyes = {'pupilType': 'reference', 'pupilScale': 1, 'irisColor': 'reference'}
    reference_eye_options = {**reference_eyes, 'catchlightType': 'reference', 'catchlightIntensity': 1, 'catchlightSize': 1}
    check('reference_eyes_and_lashes_consistent', extras['eyes'] == settings['eyes'] == settings['eyeAppearance'] and extras['eyes'] in [reference_eyes, reference_eye_options] and extras['eyelashes']['settings'] == settings['lashes'] and settings['lashes']['enabled'] is True)
    check('camera_follow_declared_browser_only', 'not a GLB animation' in extras['gaze']['glbPolicy'] and 'not a GLB animation' in settings['eyeGaze']['glbPolicy'] and not doc.get('animations'))
    check('current_revision_and_source_policy', extras['fitRevision'] == settings['fitRevision'] == fit['modelRevision'] and extras['referencePolicy'] == settings['referencePolicy'] == fit['referencePolicy'])
    check('original_right_views_excluded', fit['referencePolicy']['excludedOriginalViewIds'] == [4, 5] and all(v['fittingWeight'] == 0 and v['independentEvidence'] is False for v in fit['referencePolicy']['derivedViews']))
    check('reference_and_cameras_current', extras['reference'] == settings['reference'] == fit['referenceFile'] and settings['cameras'] == fit['cameras'])
    detail = extras['headRefinement']
    check('export_geometry_and_bind_hashes_current', detail['geometrySha256'] == report['native_sha256'] and detail['bindSha256'] == report['bind_sha256'])
    check('native_bind_refinement_with_no_pixel_identity_claim', detail['geometryRefinementInNativeAndBind'] is True and detail['wholeImagePixelIdentity'] is False)
    symmetry = json.loads((assets/fit['faceSymmetryFile']).read_text())
    check('complete_animation_symmetry_metadata_current', extras['faceAnimationSymmetry'] == settings['faceAnimationSymmetry'] == symmetry and symmetry['restGeometrySha256'] == report['native_sha256'])
    check('settings_identity_and_base_expression_current', np.max(np.abs(np.asarray(settings['identity'])-np.asarray(fit['identity']))) < 2e-6 and settings['baseExpression'] == fit['expression'])
    check('settings_bind_and_blink_arrays_current', np.array_equal(np.asarray(settings['bindDisplacement']['values'], np.float32), np.fromfile(assets/fit['displacementFile'], '<f4')) and np.array_equal(np.asarray(settings['blinkCorrective']['values'], np.float32), np.fromfile(assets/fit['blinkCorrectiveFile'], '<f4')))
    check('bald_head_and_independent_lashes_declared', extras.get('hair') is False and settings.get('hasScalpHair') is False and settings.get('hasEyelashes') is True and extras['eyelashes']['sharedHeadMorphWeights'] is True)

    with tempfile.TemporaryDirectory(prefix='gnm-v16-browser-audit-') as temp:
        folder = Path(temp)
        request = {'names': names, 'root': str(ROOT), 'folder': temp, 'fit': fit, 'settings': settings, 'pose': pose, 'appliedHeadPose': applied_head, 'level': level}
        subprocess.run(['node', '--input-type=module', '-e', NODE_RECONSTRUCTION], input=json.dumps(request), text=True, capture_output=True, check=True)
        expected = json.loads((folder/'expected.json').read_text()); head_count = expected['headVertices']; lash_count = expected['lashMetadata']['vertexCount']
        if 'headPose' in settings or 'headPose' in extras:
            report['head_pose_degrees'] = head_pose
            report['module_sha256']['dist/vendor/HeadPose.js'] = sha(ROOT/'dist/vendor/HeadPose.js')
            check('head_pose_matches_settings_and_limits', settings.get('headPose') == extras.get('headPose') == expected['headPose'])
            check('head_follow_mode_matches_settings', extras.get('headFollowCamera', False) == settings.get('headFollowCamera', False) == args.head_follow)
            if args.head_follow:
                yaw, pitch = applied_head['yaw'], applied_head['pitch']
                scale = 1 - .4*(yaw/50)**2
                check('tracked_pose_within_neck_limits', abs(yaw) <= 50 and -round(24*scale) <= pitch <= round(32*scale))
            else:
                check('applied_head_matches_manual_setting', applied_head == settings.get('appliedHeadPose', head_pose) == head_pose)
            check('head_frame_matches_neck_skinning', not any(k in node for k in ['translation', 'rotation', 'scale'])
                  and np.allclose(node.get('matrix', np.eye(4).ravel()), expected['headFrame'], atol=1e-9, rtol=0))
        exported_gaze = dict(extras['gaze'])
        if len(names) == 4:
            exported_gaze['glbPolicy'] = exported_gaze['glbPolicy'].replace('all three facial morph endpoints', 'all facial morph endpoints')
        check('gaze_metadata_matches_current_module', exported_gaze == expected['gazeMetadata'])
        check('lash_metadata_matches_current_generator', {k: v for k, v in extras['eyelashes'].items() if k not in ['enabled', 'sharedHeadMorphWeights']} == settings['eyelashGeometry'] == expected['lashMetadata'])
        check('lash_binding_records_current_native_geometry', extras['eyelashes']['binding']['sourceVerticesSha256'] == report['native_sha256'])
        native_expected = np.fromfile(folder/'neutral-native-ungazed.bin', '<f4').reshape(-1, 3)
        native_current = np.fromfile(assets/fit['verticesFile'], '<f4').reshape(-1, 3)
        if args.regional_edits:
            check('requested_edit_displaces_native_surface', np.max(np.abs(native_expected-native_current)) > 1e-6)
            native_expected = np.fromfile(folder/'unadjusted-native.bin', '<f4').reshape(-1, 3)
        report['native_reconstruction'] = difference(native_expected, native_current)
        check('ungazed_app_neutral_matches_final_native', report['native_reconstruction']['maximum'] < 2e-7)
        base = glb.accessor(primitive['attributes']['POSITION']).astype(np.float64); normal_base = glb.accessor(primitive['attributes']['NORMAL']).astype(np.float64)
        check('exact_head_plus_lash_vertex_count', len(base) == head_count+lash_count)
        components = np.fromfile(folder/'head-components.bin', np.uint8)
        report['endpoints'] = {}
        for i, name in enumerate(names):
            head = np.fromfile(folder/(name+'-head-position.bin'), '<f4').reshape(-1, 3); normals = np.fromfile(folder/(name+'-head-normal.bin'), '<f4').reshape(-1, 3)
            lashes = np.fromfile(folder/(name+'-lash-position.bin'), '<f4').reshape(-1, 3); lash_normals = np.fromfile(folder/(name+'-lash-normal.bin'), '<f4').reshape(-1, 3)
            actual = base if i == 0 else base+glb.accessor(primitive['targets'][i-1]['POSITION'])
            actual_n = normal_base if i == 0 else normal_base+glb.accessor(primitive['targets'][i-1]['NORMAL'])
            info = {'head_position_m': difference(actual[:head_count], head), 'lash_position_m': difference(actual[head_count:], lashes),
                    'head_normal_vector': difference(actual_n[:head_count], normals), 'lash_normal_vector': difference(actual_n[head_count:], lash_normals),
                    'head_max_normal_angle_degrees': normal_angle(actual_n[:head_count], normals), 'lash_max_normal_angle_degrees': normal_angle(actual_n[head_count:], lash_normals),
                    'eye_position_m': difference(actual[:head_count][np.isin(components, [1, 2])], head[np.isin(components, [1, 2])]),
                    'skin_position_m': difference(actual[:head_count][components == 0], head[components == 0])}
            report['endpoints'][name] = info
            check(name+'_head_position_matches_frozen_pose', info['head_position_m']['maximum'] < 2e-7)
            check(name+'_lash_position_matches_unrotated_eyelids', info['lash_position_m']['maximum'] < 2e-7)
            check(name+'_head_normals_match', info['head_normal_vector']['maximum'] < .003 and info['head_max_normal_angle_degrees'] < .25)
            check(name+'_lash_normals_match', info['lash_normal_vector']['maximum'] < .003 and info['lash_max_normal_angle_degrees'] < .25)
        head_index = np.fromfile(folder/'head-indices.bin', '<u4'); lash_index = np.fromfile(folder/'lash-indices.bin', '<u4')+head_count
        groups = {g['materialIndex']: g for g in expected['groups']}; triangles = []
        for p in mesh['primitives']:
            material = p['material']; actual_index = glb.accessor(p['indices']).ravel()
            wanted = lash_index if material == 7 else head_index[groups[material]['start']:groups[material]['start']+groups[material]['count']]
            check('material_'+str(material)+'_exact_triangle_indices', p.get('mode', 4) == 4 and np.array_equal(actual_index, wanted));triangles.append(len(actual_index)//3)
            if material in [0, 4, 5, 6, 7]:
                colors = glb.accessor(p['attributes']['COLOR_0'])[np.unique(actual_index)]
                check('material_'+str(material)+'_neutral_vertex_color_multiplier', np.all(np.abs(colors-1) < 1e-6))
        expected_uv = np.vstack([np.fromfile(folder/'head-uv.bin', '<f4').reshape(-1, 2), np.zeros((lash_count, 2), np.float32)])
        check('exact_uvs_including_appended_lashes', np.array_equal(glb.accessor(primitive['attributes']['TEXCOORD_0']), expected_uv))
        report['topology'] = {'head_vertices': head_count, 'lash_vertices': lash_count, 'head_triangles': expected['headTriangles'], 'lash_triangles': expected['lashMetadata']['triangleCount'], 'lash_count': expected['lashMetadata']['lashCount'], 'triangles_by_material': triangles, 'total_triangles': sum(triangles)}
        check('triangle_metadata_matches_actual_indices', sum(triangles) == extras['totalTriangles'] == expected['headTriangles']+expected['lashMetadata']['triangleCount'])
        check('exactly_two_embedded_images', len(doc.get('images', [])) == 2 and all('bufferView' in x and 'uri' not in x for x in doc['images']))
        image_for = lambda mid: doc['textures'][doc['materials'][mid]['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
        skin_image = image_for(0); eye_image = image_for(4)
        check('skin_and_shared_eye_atlases', skin_image != eye_image and all(image_for(mid) == eye_image for mid in [4, 5, 6]))
        check('photo_skin_and_eyes_unlit', all('KHR_materials_unlit' in doc['materials'][mid].get('extensions', {}) for mid in [0, 4, 5, 6]))
        eye_files = {key: fit[key] for key in ['eyeTextureFile', 'eyeStudioTextureFile', 'eyeAppearanceFile']}
        check('eye_resource_pointers_current', all(settings[key] == value for key, value in eye_files.items()))
        expected_images = {'skin': np.asarray(Image.open(assets/fit['textureFile']).convert('RGBA')), 'eyes': expected_eye(ROOT, extras['eyes'], 'reference', folder, eye_files)}
        report['textures'] = {}
        for name, image_id in [('skin', skin_image), ('eyes', eye_image)]:
            encoded, actual = glb.image(image_id); wanted = expected_images[name]; orientations = {}
            for orientation, pixels in [('identity', wanted), ('vertical_flip', wanted[::-1])]:
                if actual.shape == pixels.shape:
                    delta = np.abs(actual.astype(np.int16)-pixels.astype(np.int16));orientations[orientation] = {'maximum_channel_error': int(delta.max()), 'mean_channel_error': float(delta.mean()), 'identical': bool(np.array_equal(actual, pixels))}
            best = min(orientations, key=lambda k: orientations[k]['mean_channel_error']) if orientations else None
            report['textures'][name] = {'image_index': image_id, 'size': [actual.shape[1], actual.shape[0]], 'embedded_png_sha256': hashlib.sha256(encoded).hexdigest(), 'decoded_rgba_sha256': hashlib.sha256(actual.tobytes()).hexdigest(), 'expected_asset': fit['textureFile'] if name == 'skin' else fit['eyeTextureFile'], 'asset_sha256': sha(assets/(fit['textureFile'] if name == 'skin' else fit['eyeTextureFile'])), 'orientation': best, 'orientation_comparison': orientations}
            check(name+'_embedded_pixels_match_current_asset', best is not None and orientations[best]['maximum_channel_error'] <= 1)
        check('skin_texture_hash_matches_export_metadata', detail['textureSha256'] == report['textures']['skin']['asset_sha256'])
        check('eye_assets_match_export_provenance', all(sha(assets/name) == digest for name,digest in detail['eyeTextureHashes'].items()))

    report['scope'] = 'Actual binary dense accessors, including stride and morph delta decoding; frozen GLB gaze pose, actual current app expression/sculpt functions, actual GNM/S2 topology, complete unrotated-lid lash endpoints, decoded embedded textures and input metadata. Publication status fields are intentionally non-circular snapshots.'
    report['status'] = 'pass' if not errors else 'rejected'
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'status': report['status'], 'checks': len(checks), 'errors': errors, 'report': str(args.out), 'native_sha256': report['native_sha256'], 'endpoints': {k: {'head_max_error_m': v['head_position_m']['maximum'], 'lash_max_error_m': v['lash_position_m']['maximum'], 'head_max_normal_angle_degrees': v['head_max_normal_angle_degrees']} for k, v in report['endpoints'].items()}, 'textures': {k: {'orientation': v['orientation'], 'comparison': v['orientation_comparison'][v['orientation']]} for k, v in report['textures'].items()}}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
