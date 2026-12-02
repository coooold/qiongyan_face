#!/usr/bin/env python3
"""Merge reviewed canthus, subnasal and whole-eye proposals from one v17 baseline.

Parts own disjoint native controls. Optional skin edits are merged only at their
actual changed texels. Final acceptance is bound to independent merged-asset and
actual browser-export reports, rather than the proposal authors' status labels.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import shutil
import subprocess

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'scripts/data/v18'
BASE = DATA/'baseline-v17'
FINAL = DATA/'integration/final'
ASSETS = ROOT/'dist/assets'
EXPORT_FIT_SNAPSHOT = FINAL/'export-fit-snapshot-v18.json'
FINAL_RUNTIME_MANIFEST = ROOT/'.work/v18/runtime/final/manifest.json'
REVISION = '2026-12-02-canthus-nose-eye-v18'
PENDING_ACCURACY = 'Current local anatomy, actual UV appearance, neutral/blink/gaze contact and browser export await final independent review. Original-photo fitting samples are distinguished from validation; no whole-photo pixel identity is claimed.'
VALIDATED_ACCURACY = 'Current local anatomy, actual UV appearance, neutral/blink/gaze contact and actual browser export are independently reviewed. Original-photo fitting samples are distinguished from validation; no whole-photo pixel identity is claimed.'
RUNTIME_MODULES = {
    'dist/app.js', 'dist/vendor/GNMModel.js', 'dist/vendor/SubdivisionSurface.js',
    'dist/vendor/SymmetricDeformation.js', 'dist/vendor/EyeGaze.js', 'dist/vendor/EyelashGeometry.js',
}
BROWSER_MODULES = {'dist/app.js', 'dist/vendor/EyeGaze.js', 'dist/vendor/EyelashGeometry.js', 'dist/vendor/GLTFExporter.js'}
PARTS = {
    'canthus': ('inner-canthus-report-v18.json', 'skin-canthus-v18.png'),
    'nose': ('subnasal-shadow-report-v18.json', 'skin-subnasal-v18.png'),
    'eye-position': ('eye-position-report-v18.json', None),
}


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def mesh(path): return np.fromfile(path, '<f4').reshape(-1, 3)
def json_bytes(value): return (json.dumps(value, ensure_ascii=False, indent=2)+'\n').encode('utf-8')
def write(path, value): Path(path).write_bytes(json_bytes(value))
def mesh_sha(value): return hashlib.sha256(np.asarray(value, dtype='<f4').tobytes()).hexdigest()


def baseline_app_source(manifest):
    """Read the same verified v17 source with or without a Git checkout."""
    archived = DATA/'source-compatibility/app-v17.js'
    original = archived.read_bytes() if archived.is_file() else subprocess.check_output(
        ['git','show',manifest['source_commit']+':dist/app.js'],cwd=ROOT)
    assert hashlib.sha256(original).hexdigest() == manifest['source_inputs']['dist/app.js'], 'Frozen baseline app source changed'
    return original


def freeze_export_fit(fit):
    """Keep the exact pre-export fit document, including its pending status."""
    payload = json_bytes(fit)
    if EXPORT_FIT_SNAPSHOT.exists():
        assert EXPORT_FIT_SNAPSHOT.read_bytes() == payload, 'Prepared inputs differ from the immutable export-fit snapshot'
    else:
        EXPORT_FIT_SNAPSHOT.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def assert_fit_matches_snapshot(fit, snapshot):
    assert snapshot['headRefinement']['status'] == 'browser-review-pending'
    assert snapshot['accuracy'] == PENDING_ACCURACY
    assert fit['headRefinement']['status'] in ['browser-review-pending', 'validated']
    expected_accuracy = VALIDATED_ACCURACY if fit['headRefinement']['status'] == 'validated' else PENDING_ACCURACY
    assert fit['accuracy'] == expected_accuracy, 'Fit accuracy does not match its review status'
    expected = copy.deepcopy(snapshot)
    expected['headRefinement']['status'] = fit['headRefinement']['status']
    expected['accuracy'] = fit['accuracy']
    assert fit == expected, 'Fit fields other than final status/accuracy changed after export preparation'


def validate_skin_proposal(folder, report, texture_file, skin_before, baseline_sha):
    appearance = report.get('appearance', {})
    declared_sha = report.get('atlas_sha256') or report.get('texture_sha256') or appearance.get('atlas_sha256')
    path = folder/texture_file if texture_file else None
    if path is None or not path.exists():
        assert declared_sha in [None, baseline_sha], 'Declared changed atlas is missing: '+str(path)
        assert appearance.get('changed_texels', 0) == 0, 'Declared texture edits have no asset: '+str(path)
        return None
    assert report['baseline_atlas_sha256'] == baseline_sha, 'Atlas baseline mismatch: '+str(path)
    assert declared_sha == sha(path), 'Atlas proposal hash mismatch: '+str(path)
    pixels = np.asarray(Image.open(path).convert('RGB'))
    assert pixels.shape == skin_before.shape
    changed = np.any(pixels != skin_before, axis=2)
    mask_path = folder/'atlas-change-mask-v18.png'
    raw_mask = np.asarray(Image.open(mask_path))
    assert raw_mask.shape == changed.shape and np.all((raw_mask == 0) | (raw_mask == 255)), 'Expected an exact binary atlas change mask'
    assert np.array_equal(raw_mask != 0, changed), 'Declared atlas mask differs from actual changed texels'
    if 'changed_texels' in appearance:
        assert appearance['changed_texels'] == int(changed.sum())
    if 'geometry_sha256' in appearance:
        assert appearance['geometry_sha256'] == report['native_sha256']
    record = {'proposal_texture_sha256':declared_sha, 'texture_file':texture_file,
        'texture_changed_pixels':int(changed.sum()), 'proposal_texture_mask_sha256':sha(mask_path)}
    support_path = folder/'atlas-change-mask-v18.npz'
    if support_path.exists():
        with np.load(support_path) as support:
            rows, cols = support['changed_rows'], support['changed_cols']
            assert rows.ndim == cols.ndim == 1 and rows.shape == cols.shape and len(rows) == int(changed.sum())
            assert np.all((rows >= 0) & (rows < changed.shape[0])) and np.all((cols >= 0) & (cols < changed.shape[1]))
            declared = np.zeros_like(changed); declared[rows, cols] = True
            assert np.array_equal(declared, changed), 'NPZ atlas change mask differs from actual texels'
            allowed_rows, allowed_cols = support['rows'], support['cols']
            assert allowed_rows.ndim == allowed_cols.ndim == 1 and allowed_rows.shape == allowed_cols.shape
            assert np.all((allowed_rows >= 0) & (allowed_rows < changed.shape[0])) and np.all((allowed_cols >= 0) & (allowed_cols < changed.shape[1]))
            allowed = np.zeros_like(changed); allowed[allowed_rows, allowed_cols] = True
            assert not np.any(changed & ~allowed), 'Atlas edits exceed the declared UV support'
            assert str(support['baseline_atlas_sha256']) == baseline_sha
            assert str(support['geometry_sha256']) == report['native_sha256'], 'Atlas was mapped on another proposal geometry'
        record['proposal_texture_support_sha256'] = sha(support_path)
    return pixels, changed, record


def validate_blink_proposal(folder, report, proposal, before, old_bind, parts, manifest, old):
    """The closure field was solved on canthus + complete-eye placement only."""
    ocular_native, ocular_bind = before.copy(), old_bind.copy()
    for name in ['canthus', 'eye-position']:
        v, b, support = parts[name]
        ocular_native[support], ocular_bind[support] = v[support], b[support]
    ocular_hashes = {'native':mesh_sha(ocular_native), 'bind':mesh_sha(ocular_bind)}
    assert report['baseline_native_sha256'] == sha(BASE/old['verticesFile'])
    if 'baseline_bind_sha256' in report:
        assert report['baseline_bind_sha256'] == sha(BASE/old['displacementFile'])
    assert report['baseline_corrective_sha256'] == sha(BASE/old['blinkCorrectiveFile'])
    assert report['candidate_native_sha256'] == ocular_hashes['native'], 'Blink source is not the current ocular-only composite'
    assert report['candidate_bind_sha256'] == ocular_hashes['bind'], 'Blink source bind is not the current ocular-only composite'
    assert report['canthus_geometry_sha256'] == sha(DATA/'canthus/final/fitted-vertices.bin')
    assert report['corrective_sha256'] == sha(proposal)
    assert report['native_vertex_count'] == len(before)
    assert report['production_app_sha256'] in [manifest['source_inputs']['dist/app.js'], sha(ROOT/'dist/app.js')]
    record = {'file':proposal.name, 'corrective_sha256':sha(proposal), 'metadata_sha256':sha(proposal.with_suffix('.json')),
        'baseline_corrective_sha256':report['baseline_corrective_sha256'],
        'source_ocular_native_sha256':ocular_hashes['native'], 'source_ocular_bind_sha256':ocular_hashes['bind'],
        'canthus_geometry_sha256':report['canthus_geometry_sha256']}
    front = report.get('medial_gap_coaptation')
    if front:
        assert front['constraint_file_sha256'] == sha(folder/'closure-front-gap-constraints-v18.json')
    medial = report.get('medial_oblique_coaptation')
    if medial:
        source = folder/'closure-source05'; source_manifest = read(source/'manifest-v18.json')
        for name, digest in source_manifest['files'].items():
            assert Path(name).name == name and sha(source/name) == digest, 'Frozen closure05 dependency changed: '+name
        parent = read(source/'blink-clearance-corrective-v18.json')
        parent_sha = sha(source/'blink-clearance-corrective-v18.bin')
        assert medial['parent_corrective_sha256'] == parent_sha == parent['corrective_sha256'] == source_manifest['corrective_source05_sha256']
        for key in ['baseline_native_sha256', 'baseline_corrective_sha256', 'candidate_native_sha256', 'candidate_bind_sha256', 'canthus_geometry_sha256']:
            assert parent[key] == report[key], 'Medial correction changed the inherited dependency: '+key
        assert sha(source/'fitted-vertices.bin') == ocular_hashes['native']
        assert sha(source/'fitted-displacement.bin') == ocular_hashes['bind']
        constraint_sha = sha(folder/'closure-medial-gap-constraints-v18.json')
        assert medial['constraint_sha256'] == constraint_sha == source_manifest['medial_constraints_sha256']
        assert source_manifest['front_constraints_sha256'] == sha(folder/'closure-front-gap-constraints-v18.json')
        source_runtime_path = source/'source-runtime-manifest-v18.json'
        assert medial['source_runtime_manifest_sha256'] == sha(source_runtime_path)
        source_runtime = read(source_runtime_path)
        for key, digest in [('native',ocular_hashes['native']), ('bind',ocular_hashes['bind']), ('blinkCorrective',parent_sha), ('fit',sha(source/'fitted.json'))]:
            assert source_runtime['inputs'][key]['sha256'] == digest, 'Closure05 runtime input mismatch: '+key
        record['medial_source'] = {'parent_corrective_sha256':parent_sha, 'constraint_sha256':constraint_sha,
            'source_runtime_manifest_sha256':sha(source_runtime_path), 'dependency_manifest_sha256':sha(source/'manifest-v18.json')}
        nonpenetration = medial.get('nonpenetration')
        if nonpenetration:
            nonpenetration_sha = sha(folder/'closure-medial-nonpenetration-v18.json')
            assert nonpenetration['constraint_sha256'] == nonpenetration_sha
            record['medial_source']['nonpenetration_constraint_sha256'] = nonpenetration_sha
    return record


def assert_prepared_assets(fit):
    assert fit['modelRevision'] == fit['headRefinement']['modelRevision'] == REVISION
    assert fit['headRefinement']['version'] == 18
    fields = {'native':('verticesFile','geometrySha256'), 'bind':('displacementFile','bindSha256'),
        'atlas':('textureFile','textureSha256'), 'blinkCorrective':('blinkCorrectiveFile','blinkCorrectiveSha256'),
        'symmetry':('faceSymmetryFile','faceSymmetrySha256')}
    hashes = {}
    for name, (field, metadata_key) in fields.items():
        hashes[name] = sha(ASSETS/fit[field])
        assert hashes[name] == sha(FINAL/fit[field]), 'Release/workspace asset copies differ: '+field
        assert hashes[name] == fit['headRefinement'][metadata_key], 'Asset/fit provenance mismatch: '+field
    symmetry = read(ASSETS/fit['faceSymmetryFile'])
    assert symmetry['restGeometrySha256'] == hashes['native'] and symmetry['modelRevision'] == fit['modelRevision']
    appearance = fit['skinAppearanceProvenance']
    assert appearance['asset'] == fit['textureFile'] and appearance['assetSha256'] == hashes['atlas']
    assert appearance['currentGeometrySha256'] == hashes['native']
    for field in ['eyeTextureFile','eyeStudioTextureFile','eyeAppearanceFile']:
        assert fit['headRefinement']['eyeTextureHashes'][fit[field]] == sha(ASSETS/fit[field])
    assert fit['headRefinement']['eyeTextureHashes'] == fit['preservedRefinements']['unchangedEyeTextureHashes']
    for name, digest in fit['preservedRefinements']['unchangedSourceHashes'].items():
        assert sha(ROOT/name) == digest, 'Protected source changed after preparation: '+name
    integration = read(FINAL/'face-detail-integration-v18.json')
    assert integration['model_revision'] == fit['modelRevision']
    assert integration['native_sha256'] == hashes['native'] and integration['bind_sha256'] == hashes['bind']
    assert integration['texture_sha256'] == hashes['atlas']
    assert sha(FINAL/'face-detail-integration-v18.json') == sha(ASSETS/'face-detail-integration-v18.json')
    for name, (report_file, _) in PARTS.items():
        assert sha(FINAL/report_file) == sha(ASSETS/report_file) == integration['parts'][name]['proposal_report_sha256']
    blink = integration['blink_corrective']
    assert blink['file'] == fit['blinkCorrectiveFile'] and blink['corrective_sha256'] == hashes['blinkCorrective']
    if 'metadata_sha256' in blink:
        metadata_file = fit['blinkCorrectiveMetadataFile']
        assert sha(FINAL/metadata_file) == sha(ASSETS/metadata_file) == blink['metadata_sha256']
    return hashes


def validate_runtime_provenance(report, manifest_path, hashes, snapshot_sha, model_revision):
    assert report['candidate_runtime_manifest_sha256'] == sha(manifest_path), 'Independent runtime report belongs to another capture'
    runtime = read(manifest_path)
    assert runtime['modelRevision'] == model_revision
    expected = {**hashes, 'fit':snapshot_sha}
    for name in ['native','bind','atlas','fit','symmetry','blinkCorrective']:
        assert runtime['inputs'][name]['sha256'] == expected[name], 'Runtime input is stale: '+name
    assert RUNTIME_MODULES <= runtime['moduleSha256'].keys(), 'Incomplete runtime module fingerprint'
    assert report['runtime_hashes'] == runtime['moduleSha256'], 'Independent report/runtime module mismatch'
    for name, digest in runtime['moduleSha256'].items():
        assert sha(ROOT/name) == digest, 'Runtime code changed after capture: '+name
    return runtime


def copy_asset(source):
    for folder in (FINAL, ASSETS):
        target = folder/source.name
        if target != source:
            shutil.copyfile(source, target)


def prepare():
    FINAL.mkdir(parents=True, exist_ok=True)
    manifest = read(BASE/'manifest.json')
    for name, digest in manifest['files'].items():
        assert sha(BASE/name) == digest, 'Frozen baseline changed: '+name
    for name, digest in manifest['source_inputs'].items():
        if name == 'dist/app.js' and sha(ROOT/name) != digest:
            original = baseline_app_source(manifest)
            def without_summary(text):
                start=text.index('function syncFitSummary(')
                end=text.index('\n}',start)+2
                return text[:start]+'/* summary UI */'+text[end:]
            assert without_summary(original.decode()) == without_summary((ROOT/name).read_text()), 'App changes exceed the summary UI'
        else:
            assert sha(ROOT/name) == digest, 'Protected input changed before integration: '+name
    old = read(BASE/'fitted.json'); fit = copy.deepcopy(old)
    before, old_bind = mesh(BASE/old['verticesFile']), mesh(BASE/old['displacementFile'])
    native, bind = before.copy(), old_bind.copy()
    claimed = np.zeros(len(before), bool)
    skin_before = np.asarray(Image.open(BASE/old['textureFile']).convert('RGB'))
    skin = skin_before.copy(); skin_claimed = np.zeros(skin.shape[:2], bool)
    part_records, part_meshes = {}, {}

    for name, (report_file, texture_file) in PARTS.items():
        folder = DATA/name/'final'; report = read(folder/report_file)
        assert report.get('status') not in ['fail','failed','rejected'], 'Rejected proposal: '+name
        v, b = mesh(folder/'fitted-vertices.bin'), mesh(folder/'fitted-displacement.bin')
        assert v.shape == before.shape and b.shape == old_bind.shape
        assert np.isfinite(v).all() and np.isfinite(b).all()
        assert report['baseline_native_sha256'] == sha(BASE/old['verticesFile'])
        assert report['baseline_bind_sha256'] == sha(BASE/old['displacementFile']), 'Bind baseline mismatch: '+name
        assert report['native_sha256'] == sha(folder/'fitted-vertices.bin')
        assert report['bind_sha256'] == sha(folder/'fitted-displacement.bin')
        delta = v.astype(float)-before
        bind_delta = b.astype(float)-old_bind
        assert np.max(np.abs(delta-bind_delta)) < 1e-7, 'Native/bind mismatch: '+name
        changed = np.any(v != before, axis=1)
        support = changed | np.any(b != old_bind, axis=1)
        assert not np.any(claimed & support), 'Overlapping native proposal controls: '+name
        native[support], bind[support] = v[support], b[support]
        claimed |= support
        part_meshes[name] = (v,b,support)
        part_records[name] = {'proposal_report':report_file, 'proposal_report_sha256':sha(folder/report_file),
            'proposal_native_sha256':sha(folder/'fitted-vertices.bin'),
            'proposal_bind_sha256':sha(folder/'fitted-displacement.bin'), 'changed_native':int(changed.sum()),
            'native_or_bind_support':int(support.sum()), 'maximum_native_delta_mm':float(np.linalg.norm(delta,axis=1).max()*1000),
            'texture_changed_pixels':0}
        texture = validate_skin_proposal(folder,report,texture_file,skin_before,sha(BASE/old['textureFile']))
        if texture is not None:
            pixels, changed_pixels, texture_record = texture
            assert not np.any(changed_pixels & skin_claimed), 'Overlapping skin texels: '+name
            skin[changed_pixels] = pixels[changed_pixels]; skin_claimed |= changed_pixels
            part_records[name].update(texture_record)

    native.astype('<f4').tofile(FINAL/'fitted-vertices.bin')
    bind.astype('<f4').tofile(FINAL/'fitted-displacement.bin')
    if skin_claimed.any():
        Image.fromarray(skin).save(FINAL/'skin-reference-v18.png')
        Image.fromarray(skin_claimed.astype(np.uint8)*255).save(FINAL/'skin-change-mask-v18.png')
        fit['textureFile'] = 'skin-reference-v18.png'
    else:
        shutil.copyfile(BASE/old['textureFile'], FINAL/old['textureFile'])
    for key in ['eyeTextureFile','eyeStudioTextureFile','eyeAppearanceFile','blinkCorrectiveFile']:
        assert sha(ASSETS/fit[key]) == manifest['files'][fit[key]], 'Protected eye asset changed: '+key
    # A changed globe position may require a separately reviewed closure-only
    # corrective. It does not alter neutral geometry and is never inferred from
    # the presence of eye translation alone.
    blink_source = BASE/old['blinkCorrectiveFile']
    blink_sources = [blink_source]
    blink_record = {'file':blink_source.name, 'corrective_sha256':sha(blink_source), 'source':'unchanged v17 baseline'}
    old_blink_metadata = BASE/old['blinkCorrectiveMetadataFile']
    if old_blink_metadata.exists():
        blink_sources.append(old_blink_metadata)
        blink_record['metadata_sha256'] = sha(old_blink_metadata)
    blink_proposal = DATA/'eye-position/final/blink-clearance-corrective-v18.bin'
    if blink_proposal.exists():
        blink_report_path = blink_proposal.with_suffix('.json')
        blink_report = read(blink_report_path)
        corrective = mesh(blink_proposal)
        assert corrective.shape == before.shape and np.isfinite(corrective).all()
        assert blink_report['corrective_sha256'] == sha(blink_proposal)
        assert blink_report.get('status') not in ['fail','failed','rejected']
        blink_record = validate_blink_proposal(blink_proposal.parent,blink_report,blink_proposal,
            before,old_bind,part_meshes,manifest,old)
        blink_source = blink_proposal
        blink_sources = [blink_proposal,blink_report_path]
        fit['blinkCorrectiveFile'] = blink_proposal.name
        fit['blinkCorrectiveMetadataFile'] = blink_report_path.name

    symmetry = read(BASE/old['faceSymmetryFile'])
    rows = {int(r):[int(d),float(w)] for r,d,w in zip(symmetry['recipients'],symmetry['donors'],symmetry['weights'])}
    for donor in range(6128):
        if claimed[donor] or claimed[donor+6128]: rows[donor+6128] = [donor,1.]
    symmetry.update(version=18,modelRevision=REVISION,restGeometrySha256=sha(FINAL/'fitted-vertices.bin'))
    symmetry['recipients'] = sorted(rows)
    symmetry['donors'] = [rows[r][0] for r in symmetry['recipients']]
    symmetry['weights'] = [rows[r][1] for r in symmetry['recipients']]
    write(FINAL/'face-animation-symmetry-v18.json',symmetry)
    integration = {'version':18,'status':'merged, independent review pending','model_revision':REVISION,
        'baseline_native_sha256':sha(BASE/old['verticesFile']), 'baseline_bind_sha256':sha(BASE/old['displacementFile']),
        'native_sha256':sha(FINAL/'fitted-vertices.bin'), 'bind_sha256':sha(FINAL/'fitted-displacement.bin'),
        'texture_sha256':sha(FINAL/fit['textureFile']), 'parts':part_records, 'blink_corrective':blink_record,
        'changed_native':int(np.any(native != before,axis=1).sum()), 'changed_skin_texels':int(skin_claimed.sum()),
        'disjoint_native_supports':True,'disjoint_skin_texels':True,
        'maximum_native_bind_increment_error_m':float(np.abs((native.astype(float)-before)-(bind.astype(float)-old_bind)).max()),
        'scope':'Independent proposals share one frozen baseline. No blending of overlapping anatomical controls or atlas edits; later reports validate the actual merged assets.'}
    history_keys = ['headRefinement','geometryMeasurementProvenance','skinAppearanceProvenance','preservedRefinements','fitMethod','accuracy','comparisonFile','profileFitMetricsFile','browserValidationFile']
    fit.setdefault('historicalComparisons',[]).append({'modelRevision':old['modelRevision'],'current':False,
        'reason':'v18 corrects medial canthus folds and subnasal curvature, refines the nostril aperture while preserving the outer nose, and registers paired whole-globe placement against the original left profile. Previous ear fitting and unchanged appearance results retain their original scope.',
        'values':{key:copy.deepcopy(old[key]) for key in history_keys if key in old}})
    fit.update(modelRevision=REVISION,faceSymmetryFile='face-animation-symmetry-v18.json',
        comparisonFile='face-detail-appearance-review-v18.json',profileFitMetricsFile='eye-position-report-v18.json',
        browserValidationFile='browser-export-audit-v18.json')
    fit['fitMethod'] = 'Symmetric local native/bind correction of the medial canthus, subnasal transition and nostril aperture with the outer nose held fixed; paired complete eye layers registered to original left-profile evidence with front and left-front guards. Original cameras and reference photos are fixed.'
    fit['accuracy'] = PENDING_ACCURACY
    fit['geometryMeasurementProvenance'] = {'baselineModelRevision':old['modelRevision'],'referenceCamerasUnchanged':True,
        'currentReport':'face-detail-geometry-audit-v18.json','eyePlacementReport':'eye-position-report-v18.json',
        'canthusReport':'inner-canthus-report-v18.json','subnasalReport':'subnasal-shadow-report-v18.json',
        'runtimeReport':'face-detail-runtime-audit-v18.json','preservedEarContourReport':'front-ear-visible-contour-audit-v17.json'}
    fit['skinAppearanceProvenance'] = {'asset':fit['textureFile'],'assetSha256':sha(FINAL/fit['textureFile']),
        'baselineTextureAsset':old['textureFile'],'baselineTextureSha256':sha(BASE/old['textureFile']),
        'currentGeometrySha256':sha(FINAL/'fitted-vertices.bin'),'changedTexels':int(skin_claimed.sum()),
        'pixelValuesOutsideChangedMaskUnchanged':True,'currentMappingReview':'face-detail-appearance-review-v18.json',
        'scope':'Preserve the existing v16 skin atlas outside any explicitly reviewed local patches. Geometry is independently corrected; unchanged texture is not represented as a fresh full bake.'}
    preserved = {name:digest for name,digest in manifest['source_inputs'].items() if name != 'dist/app.js'}
    fit['preservedRefinements'] = {'baselineModelRevision':old['modelRevision'],'unchangedSourceHashes':preserved,
        'unchangedEyeTextureHashes':{fit[key]:sha(ASSETS/fit[key]) for key in ['eyeTextureFile','eyeStudioTextureFile','eyeAppearanceFile']},
        'earGeometryPreserved':True,'mouthRingsPreserved':True,
        'gazeDynamicsProvenance':{'report':'eye-gaze-validation-v16.json','moduleSha256':sha(ROOT/'dist/vendor/EyeGaze.js'),
            'scope':'The delayed saccade dynamics module is unchanged. Current eye placement and eyelid/lash clearance are revalidated on v18 geometry.'}}
    fit['headRefinement'] = {'version':18,'status':'browser-review-pending','modelRevision':REVISION,
        'geometrySha256':integration['native_sha256'],'bindSha256':integration['bind_sha256'],'textureSha256':integration['texture_sha256'],
        'eyeTextureHashes':fit['preservedRefinements']['unchangedEyeTextureHashes'],
        'blinkCorrectiveSha256':sha(blink_source),'faceSymmetrySha256':sha(FINAL/fit['faceSymmetryFile']),
        'geometryRefinementInNativeAndBind':True,'wholeImagePixelIdentity':False,'independentRightViewsUsed':False,
        'geometryReport':'face-detail-geometry-audit-v18.json','runtimeReport':'face-detail-runtime-audit-v18.json',
        'appearanceReviewReport':'face-detail-appearance-review-v18.json','browserReport':'browser-export-audit-v18.json',
        'integrationReport':'face-detail-integration-v18.json','eyePlacementReport':'eye-position-report-v18.json',
        'canthusReport':'inner-canthus-report-v18.json','subnasalReport':'subnasal-shadow-report-v18.json'}
    fit['eyelashes'].update(symmetryFile=fit['faceSymmetryFile'],runtimeValidationFile='browser-export-audit-v18.json',
        surfaceValidationProvenance={'currentGeometryRevision':REVISION,'sourceReport':'face-detail-runtime-audit-v18.json',
            'scope':'Existing root and skinward controls are protected while current blink/gaze clearance is checked on the merged surface.'})
    integration['export_fit_snapshot'] = {'file':EXPORT_FIT_SNAPSHOT.name, 'sha256':freeze_export_fit(fit)}
    write(FINAL/'face-detail-integration-v18.json',integration)
    for source in [FINAL/'fitted-vertices.bin',FINAL/'fitted-displacement.bin',FINAL/fit['textureFile'],FINAL/fit['faceSymmetryFile'],FINAL/'face-detail-integration-v18.json']:
        copy_asset(source)
    for source in blink_sources: copy_asset(source)
    for name,(report_file,_) in PARTS.items(): copy_asset(DATA/name/'final'/report_file)
    for folder in (FINAL,ASSETS): write(folder/'fitted.json',fit)
    print(json.dumps(integration,ensure_ascii=False,indent=2))


def finalize():
    assert sha(FINAL/'fitted.json') == sha(ASSETS/'fitted.json'), 'Release/workspace fit documents differ'
    fit = read(FINAL/'fitted.json')
    snapshot = read(EXPORT_FIT_SNAPSHOT); snapshot_sha = sha(EXPORT_FIT_SNAPSHOT)
    assert_fit_matches_snapshot(fit,snapshot)
    hashes = assert_prepared_assets(fit)
    integration = read(FINAL/'face-detail-integration-v18.json')
    assert integration['export_fit_snapshot'] == {'file':EXPORT_FIT_SNAPSHOT.name, 'sha256':snapshot_sha}
    names = ['face-detail-geometry-audit-v18.json','face-detail-runtime-audit-v18.json','face-detail-appearance-review-v18.json']
    paths = {name:DATA/'validation'/name for name in names}
    paths['browser-export-audit-v18.json'] = DATA/'browser/browser-export-audit-v18.json'
    reports = {name:read(path) for name,path in paths.items()}
    for name,report in reports.items(): assert report['status'] == 'pass', name
    native,bind,skin = hashes['native'],hashes['bind'],hashes['atlas']
    # Final independent reports may use candidate_* names; all must bind the actual file.
    def digest(report,field):
        return report.get(field) or report.get('candidate_'+field)
    for name in names:
        report = reports[name]
        assert digest(report,'native_sha256') == native, 'Geometry provenance: '+name
    assert digest(reports[names[0]],'bind_sha256') == bind
    runtime = reports[names[1]]
    assert digest(runtime,'bind_sha256') == bind
    assert (digest(runtime,'atlas_sha256') or digest(runtime,'texture_sha256')) == skin
    validate_runtime_provenance(runtime,FINAL_RUNTIME_MANIFEST,hashes,snapshot_sha,fit['modelRevision'])
    appearance = reports[names[2]]
    assert (digest(appearance,'atlas_sha256') or digest(appearance,'texture_sha256')) == skin
    browser = reports['browser-export-audit-v18.json']
    assert browser['fit_at_audit_start_sha256'] == snapshot_sha, 'Browser audit used another fit snapshot'
    assert browser['native_sha256'] == native and browser['bind_sha256'] == bind
    assert browser['textures']['skin']['asset_sha256'] == skin
    assert browser['textures']['eyes']['asset_sha256'] == sha(ASSETS/fit['eyeTextureFile'])
    assert BROWSER_MODULES <= browser['module_sha256'].keys(), 'Incomplete browser module fingerprint'
    assert all(sha(ROOT/name) == value for name,value in browser['module_sha256'].items())
    for source in paths.values(): copy_asset(source)
    integration.update(status='validated',independent_reports=list(paths))
    for folder in (FINAL,ASSETS): write(folder/'face-detail-integration-v18.json',integration)
    fit['headRefinement'].update(status='validated')
    fit['accuracy'] = VALIDATED_ACCURACY
    for folder in (FINAL,ASSETS): write(folder/'fitted.json',fit)
    print(json.dumps({'revision':REVISION,'status':'validated','reports':list(paths)},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','finalize'],required=True)
    args = parser.parse_args()
    prepare() if args.stage == 'prepare' else finalize()
