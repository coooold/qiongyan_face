"""Measure the real browser groom against the four hair-fitting views.

Run the static site first. Supply the original six-view sheet and a fresh
output directory. Screenshots and the source-photo comparison stay local.
"""
import argparse
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, maximum_filter
from bake_center_part import ASSETS, hair_mask, project
from bake_hair_flow import line_tensor


VIEWS=['front','left45','left','back','right','right45']


def capture(page):
    page.evaluate('()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))')
    url=page.locator('#viewport canvas').evaluate('el=>el.toDataURL()')
    return np.asarray(Image.open(BytesIO(base64.b64decode(url.split(',')[1]))).convert('RGBA'))


def tile(image):
    h,w=image.shape[:2]
    square=min(w*1.35,h*.94)
    y,x=np.mgrid[:512,:512].astype('float32')
    return cv2.remap(image,(x+.5-256)*square/512+w/2-.5,(y+.5-256)*square/512+h/2-.5,
                     cv2.INTER_LINEAR)


def white(rgb):
    alpha=rgb[...,3:4]/255
    return np.uint8(rgb[...,:3]*alpha+255*(1-alpha))


def drape_photometry(reference,render,observed):
    # Use exactly the same photographic support across groom versions. Gray
    # flyaways and surrounding white gaps both count towards the image error.
    photo=reference.mean(2)
    neighborhood=distance_transform_edt(~observed)<22
    core=gaussian_filter((photo<152).astype(float),2.25)>.55
    rows=np.arange(photo.shape[0])[:,None]
    edge=neighborhood & (rows>=240) & (rows<=459)
    edge &= (distance_transform_edt(~core)<20) & (distance_transform_edt(core)<9)
    delta=np.abs(gaussian_filter(photo,1.2)-gaussian_filter(render.mean(2),1.2))
    return {'edgePixels':int(edge.sum()),'edgeGrayMAE':round(float(delta[edge].mean()),2),
            'lowerHairAndMarginGrayMAE':round(float(delta[neighborhood & (rows>=220)].mean()),2)}


def silhouette_compatibility(photos):
    """Measure sampled front rays inconsistent with the other subject envelopes."""
    cameras=json.loads((ASSETS/'fitted.json').read_bytes())['cameras'][:4]
    envelopes=[]
    for image in photos[1:]:
        _,labels,stats,_=cv2.connectedComponentsWithStats((image.min(2)<235).astype('uint8'))
        subject=np.isin(labels,1+np.flatnonzero(stats[1:,cv2.CC_STAT_AREA]>8))
        _,x=np.indices(subject.shape)
        left=np.where(subject,x,512).min(1);right=np.where(subject,x,-1).max(1)
        envelope=(x>=left[:,None]) & (x<=right[:,None])
        envelopes.append(maximum_filter(envelope,size=13))
    y,x=np.nonzero(hair_mask(photos[0]) & (photos[0].mean(2)<92))
    camera=cameras[0];rotation=np.asarray(camera['R'])
    base=((x-camera['tx'])[:,None]*rotation[0]+(camera['ty']-y)[:,None]*rotation[1])/camera['scale']
    lower=np.array([-.22,.02,-.22]);upper=np.array([.22,.54,.24])
    corners=np.array(np.meshgrid(*zip(lower,upper))).reshape(3,-1).T
    depths=corners@rotation[2];step=.0005
    possible=np.zeros(len(x),bool)
    for depth in np.arange(depths.min()-step,depths.max()+step,step):
        remaining=np.flatnonzero(~possible)
        points=base[remaining]+depth*rotation[2]
        inside=((points>=lower)&(points<=upper)).all(1)
        ids=remaining[inside];points=points[inside];fits=np.ones(len(ids),bool)
        for camera,envelope in zip(cameras[1:],envelopes):
            px,py=project(points,camera).round().astype(int).T
            cropped=(px<0)|(px>=512)|(py<0)|(py>=512)
            fits &= cropped | envelope[py.clip(0,511),px.clip(0,511)]
        possible[ids[fits]]=True
    return {'depthStepMm':step*1000,'silhouetteMarginPx':6,'boxMetres':[lower.tolist(),upper.tolist()],
            'frontDarkHairPixels':len(x),'unmatchedSampledRays':int((~possible).sum()),
            'unmatchedAboveRow200':int(((~possible)&(y<200)).sum())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--photo',type=Path,required=True)
    parser.add_argument('--url',default='http://127.0.0.1:8080/')
    parser.add_argument('--browser',help='Optional Chromium executable')
    parser.add_argument('--software',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    photo=Image.open(args.photo).convert('RGB')
    if photo.size!=(1536,1024):raise ValueError('Expected six 512 px camera tiles')
    photos=[np.array(photo.crop((512*(i%3),512*(i//3),512*(i%3+1),512*(i//3+1)))) for i in range(4)]
    report={'sourceSha256':sha256(args.photo.read_bytes()).hexdigest(),'views':{},'lights':{}}
    if not args.software:report['referenceSilhouettes']=silhouette_compatibility(photos)
    sheet=Image.new('RGB',(4*320,2*320),'white')
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=args.browser,
            args=['--disable-webgl'] if args.software else ['--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport={'width':1280,'height':870})
        page.on('pageerror',lambda err:errors.append(str(err)))
        page.on('console',lambda msg:errors.append(msg.text) if 'Shader Error' in msg.text else None)
        page.goto(args.url);page.locator('#loading').wait_for(state='hidden',timeout=120000)
        report['renderer']=page.locator('#viewport canvas').evaluate("e=>e.getContext('webgl2')?'WebGL2':'Canvas2D'")
        assert (report['renderer']=='Canvas2D')==args.software
        probe=Path(__file__).with_name('hair_coverage_probe.js').read_text(encoding='utf-8-sig')
        coverage=page.evaluate(probe,{'software':args.software})
        report['subpixelStrand']=coverage
        assert abs(coverage['halfOpacityRatio']-.5)<.04,coverage
        assert coverage['brokenColumns']==0 and coverage['columns']==336,coverage
        assert max(abs(coverage[key]-coverage['diameterPx']) for key in
                   ('minCoverage','maxCoverage','meanCoverage'))<.018,coverage
        relight={k:np.asarray(value) for k,value in coverage['relight'].items()}
        xx,xy=relight['horizontalFiberLightX'],relight['horizontalFiberLightY']
        yx,yy=relight['verticalFiberLightX'],relight['verticalFiberLightY']
        assert min((xy-xx).mean(),(yx-yy).mean())>12,relight
        assert max(abs(xx-yy).max(),abs(xy-yx).max())<=3,relight
        assert relight['redLight'][0]>relight['redLight'][2]+15,relight
        assert relight['blueLight'][2]>relight['blueLight'][0]+15,relight
        page.click('#tab-motion')
        if page.locator('#gaze-follow').is_checked():page.click('#gaze-follow')
        page.click('#tab-scene');page.click('[data-light=reference]')
        for i,view in enumerate(VIEWS):
            page.click(f'[data-view={view}]');off=capture(page)
            page.click('#hair-toggle');page.wait_for_function("!document.querySelector('#hair-turn').disabled")
            on=capture(page)
            page.click('#hair-toggle');again=capture(page)
            changes=int(np.any(off!=again,axis=2).sum())
            assert changes==0,(view,changes)
            record={'offPixelDelta':changes};report['views'][view]=record
            if i>=4:continue
            mask=tile((np.abs(off.astype(float)-on).max(2)>3).astype('float32'))>.5
            target=photos[i]
            observed=hair_mask(target)
            edge=mask^binary_erosion(mask);ref_edge=observed^binary_erosion(observed)
            distances=np.r_[distance_transform_edt(~edge)[ref_edge],distance_transform_edt(~ref_edge)[edge]]
            rgb=tile(white(on))
            record['drapePhotometry']=drape_photometry(target,rgb,observed)
            gx,gy,weight=line_tensor(target)
            ax,ay,_=line_tensor(rgb)
            region=binary_erosion(mask & observed,iterations=5) & (weight>.28)
            angles=np.degrees(np.arccos(np.clip(np.abs(ax*gx+ay*gy),0,1)))
            record['flowSamplePixels']=int(region.sum())
            record['meanFlowAngleErrorDeg']=round(float(np.average(angles[region],weights=weight[region])),2)
            if view=='front':
                # Follow the contiguous forehead between the temples. The
                # lower crop excludes brows. Work in the original photo frame.
                columns=np.arange(196,363)
                bottom=np.where((columns<219)|(columns>337),200,185)
                def forehead_edge(image):
                    dark=gaussian_filter(image.mean(2),1.3)<106
                    return np.where(dark[:200,columns] & (np.arange(200)[:,None]<bottom),
                                    np.arange(200)[:,None],-1).max(0)
                difference=np.abs(forehead_edge(rgb)-forehead_edge(target))
                record['foreheadEdge']={'columns':[196,362],'meanVerticalErrorPx':round(float(difference.mean()),2),
                                        'p95VerticalErrorPx':round(float(np.quantile(difference,.95)),2)}
            record.update(maskIoU=round(float((mask&observed).sum()/(mask|observed).sum()),4),
                meanBoundaryPx=round(float(distances.mean()),2),p95BoundaryPx=round(float(np.quantile(distances,.95)),2),
                commonHairRGBmae=round(float(np.abs(rgb.astype(float)-target)[mask&observed].mean()),2))
            sheet.paste(Image.fromarray(target).resize((320,320)),(320*i,0))
            sheet.paste(Image.fromarray(rgb).resize((320,320)),(320*i,320))
            if view=='left45':sample=binary_erosion(mask,iterations=4)
        sheet.save(args.out/'comparison.jpg',quality=94)
        page.click('[data-view=left45]');page.click('#hair-toggle')
        page.wait_for_function("!document.querySelector('#hair-turn').disabled")
        for light in ['studio','soft','side','balanced']:
            page.click(f'[data-light={light}]')
            rgb=tile(white(capture(page)))
            record={'meanRGB':np.round(rgb[sample].mean(0),2).tolist()}
            luminance=rgb @ np.array([.2126,.7152,.0722])
            highlight=sample & (luminance>=np.quantile(luminance[sample],.90))
            centroid=np.argwhere(highlight).mean(0)[::-1]
            record['brightestDecileCentroidPx']=np.round(centroid,2).tolist()
            if light=='studio':studio,studio_highlight=rgb,highlight
            else:
                record['meanAbsChangeFromStudio']=round(float(np.abs(rgb.astype(float)-studio)[sample].mean()),2)
                record['brightestDecileIoUWithStudio']=round(float(
                    (highlight&studio_highlight).sum()/(highlight|studio_highlight).sum()),4)
                assert record['meanAbsChangeFromStudio']>.5
                assert record['brightestDecileIoUWithStudio']<.98,(light,record)
            report['lights'][light]=record
            Image.fromarray(rgb).save(args.out/(light+'.jpg'),quality=92)
        browser.close()
    assert not errors,errors
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
