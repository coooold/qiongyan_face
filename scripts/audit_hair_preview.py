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
from scipy.ndimage import binary_erosion, distance_transform_edt
from bake_center_part import hair_mask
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
    report={'sourceSha256':sha256(args.photo.read_bytes()).hexdigest(),'views':{},'lights':{}}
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
        assert coverage['brokenColumns']==0 and coverage['columns']==336,coverage
        assert max(abs(coverage[key]-coverage['diameterPx']) for key in
                   ('minCoverage','maxCoverage','meanCoverage'))<.018,coverage
        page.click('#tab-eyes')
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
            target=np.array(photo.crop((512*(i%3),512*(i//3),512*(i%3+1),512*(i//3+1))))
            observed=hair_mask(target)
            edge=mask^binary_erosion(mask);ref_edge=observed^binary_erosion(observed)
            distances=np.r_[distance_transform_edt(~edge)[ref_edge],distance_transform_edt(~ref_edge)[edge]]
            rgb=tile(white(on))
            gx,gy,weight=line_tensor(target)
            ax,ay,_=line_tensor(rgb)
            region=binary_erosion(mask & observed,iterations=5) & (weight>.28)
            angles=np.degrees(np.arccos(np.clip(np.abs(ax*gx+ay*gy),0,1)))
            record['flowSamplePixels']=int(region.sum())
            record['meanFlowAngleErrorDeg']=round(float(np.average(angles[region],weights=weight[region])),2)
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
