"""Measure registered browser captures in the 512 pixel reference-camera frame."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import load_npz

from audit_browser_glb_v4 import GLB
from audit_face_details_v18 import RasterBackend, crop, eye_visibility, lash_clearance, project
from bake_approved_blink import aligned_reference


def browser_frame(file):
    image = np.asarray(Image.open(file).convert("RGB"))
    h, w = image.shape[:2]
    y, x = np.indices((512, 512), dtype="f4")
    factor = min(w*1.35, h*.94)*1.65/512
    return cv2.remap(image, (w-1)*.5+factor*(x-255.5), (h-1)*.5+factor*(y-255.5), cv2.INTER_LINEAR)


def eye_metrics(image, target):
    # Include both corners and the old wing positions in photometry. Measure
    # the dark band separately where its two edges can be resolved.
    y, x = np.indices((512, 512))
    eyes = ((x>=194)&(x<=252) | (x>=298)&(x<=356))&(y>=209)&(y<=249)
    cols = np.r_[205:245, 306:346]
    offsets = np.linspace(-6, 6, 121)
    gray = lambda im: gaussian_filter(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(float), .45)
    ref = gray(target)
    rows = ref[228:245, cols].argmin(0)+228
    coords = [rows[:, None]+offsets, np.broadcast_to(cols[:, None], (len(cols), len(offsets)))]
    def profiles(im):
        samples = map_coordinates(gray(im), coords, order=1)
        centers, widths = [], []
        for row in samples:
            k = 20+np.argmin(row[20:-20])
            level = row[k]+.5*(np.median(np.r_[row[:8], row[-8:]])-row[k])
            a = b = k
            while a>0 and row[a]<level: a-=1
            while b+1<len(row) and row[b]<level: b+=1
            centers.append((offsets[a]+offsets[b])*.5)
            widths.append((b-a)*.1)
        return np.array(centers), np.array(widths)
    ref_centers, ref_width = profiles(target)
    centers, width = profiles(image)
    return dict(eyeRgbMae=float(np.abs(image.astype(float)-target)[eyes].mean()),
                medianRimDistancePx=float(np.median(abs(centers-ref_centers))),
                rimDistance95Px=float(np.percentile(abs(centers-ref_centers),95)),
                medianWidthPx=float(np.median(width)), targetWidthPx=float(np.median(ref_width)))


def save_strip(rows, dest, bounds):
    x,y,X,Y = bounds
    w,h = (X-x)*3,(Y-y)*3
    sheet=Image.new("RGB",(w+30,(h+32)*len(rows)+14),"#f4f1ed")
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = ImageFont.truetype(str(font_path),16) if font_path.exists() else ImageFont.load_default()
    draw=ImageDraw.Draw(sheet)
    for i,(label,im) in enumerate(rows):
        yy=10+i*(h+32)
        draw.text((15,yy),label,font=font,fill="#292724")
        sheet.paste(Image.fromarray(im[y:Y,x:X]).resize((w,h),Image.Resampling.LANCZOS),(15,yy+24))
    sheet.save(dest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    root,out=args.captures,args.out
    before,after,gpu=[root/s for s in ("before","after","gpu")]
    assets=Path("dist/assets")
    fit=json.loads((assets/"fitted.json").read_bytes())
    target,_,matrix,reg=aligned_reference(np.asarray(Image.open(out/"approved.png").convert("RGB")))
    target=cv2.resize(target,(512,512),interpolation=cv2.INTER_AREA)
    frame=lambda folder,i:browser_frame(folder/f"frame{i}.png")
    peak,old,soft=[frame(f,4) for f in (gpu,before,after)]
    result=dict(model=fit["modelRevision"],alignment=dict(nonEyeECC=reg,affine512=matrix.tolist()),
                peak512=dict(originalSoftware=eye_metrics(old,target),calibratedSoftware=eye_metrics(soft,target),
                             calibratedWebGL=eye_metrics(peak,target)))
    controls=[0,.08,.70,.88,1,.96,.82,.52,.08,0]
    gif=Image.open("gifs/07_blink.gif")
    dt=[]; frames=[]; recorded=[]
    for i,t in enumerate(controls):
        gif.seek(i);dt.append(gif.info["duration"])
        im=frame(gpu,i)
        frames.append(Image.fromarray(im[187:262,174:377]).resize((609,225),Image.Resampling.LANCZOS))
        recorded.append(dict(frame=i,blink=t,rgbMaeVsOriginalGif=eye_metrics(im,np.array(gif.convert("RGB")))["eyeRgbMae"]))
    frames[0].save(out/"blink.gif",save_all=True,append_images=frames[1:],duration=dt,loop=0,disposal=2)
    result["originalGifTimingComparison"]=recorded
    save_strip([("确认图",target),("修正前",old),("修正后 · 网页渲染",peak)],out/"eyelids.png",(187,204,364,251))
    clay=lambda f,i:browser_frame(f/f"clay{i}.png")
    box=np.s_[212:266,267:283]
    diff=lambda a,b:np.abs(a.astype(float)-b)
    bridge={}
    for name,folder in [("before",before),("after",after)]:
        rr=[diff(clay(folder,0),clay(folder,i))[box] for i in (1,2,3)]
        bridge[name]=[dict(peakChannelDifference=int(v.max()),rgbMae=float(v.mean())) for v in rr]
    # The protected ROI is measured on both rendering backends.
    gpu_open = clay(gpu,0)
    bridge["webGL"] = []
    for i in (1,2,3):
        sample = diff(gpu_open,clay(gpu,i))[box]
        bridge["webGL"].append(dict(peakChannelDifference=int(sample.max()),rgbMae=float(sample.mean())))
    result["clayBridgeHalfFullReopened"]=bridge
    save_strip([("中立 · 侧光白模",clay(after,0)),("修正前 · 闭眼",clay(before,2)),("修正后 · 闭眼",clay(after,2))],out/"bridge.png",(245,200,303,271))
    result["hair"]=json.loads((after/"hair.json").read_bytes())
    assert all(r["meshErrorM"]==r["guideErrorM"]==r["fits"]==0 for r in result["hair"]["rows"])
    assert result["hair"]["lengthEdit"]["meshErrorM"]>0
    result["neutralRgbIdentical"]=np.array_equal(np.array(Image.open(before/"frame0.png")),np.array(Image.open(after/"frame9.png")))
    assert result["neutralRgbIdentical"]
    sub=Path(".work/refine-v2/subdivision"); rb=RasterBackend(); camera=fit["cameras"][0]
    read=lambda f:np.fromfile(f,"<f4").reshape(-1,3).astype(float)
    v0=read(after/"native0.bin"); v1=read(after/"native4.bin")
    cam=crop(camera,[181,195,373,387],768)
    result["closedGlobePixels"]={}
    for level in [0,1,2]:
        top=dict(np.load(sub/f"topology_l{level}.npz"))
        st=load_npz(sub/f"stencil_l{level}.npz") if level else None
        m,_,_=eye_visibility(st@v1 if level else v1,top,cam,rb,768)
        result["closedGlobePixels"][level]=int(np.isin(m[:245],[4,5,6]).sum())
    assert not any(result["closedGlobePixels"].values())
    p0=st@v0;p1=st@v1; xy=project(p0,camera)
    tris=top["triangles"]; p=xy[tris].mean(1)
    central=(p[:,0]>=267)&(p[:,0]<283)&(p[:,1]>=212)&(p[:,1]<266)&(p0[tris,2].mean(1)>.105)
    tr=tris[central]
    def normals(v):
        a,b,c=v[tr].transpose(1,0,2); n=np.cross(b-a,c-a)
        return n/np.linalg.norm(n,axis=1)[:,None]
    delta=np.linalg.norm(p0[tr]-p1[tr],axis=2)
    result["bridgeS2"]=dict(faces=len(tr),maxVertexMm=float(delta.max()*1000),
        maxFaceNormalDegrees=float(np.degrees(2*np.arcsin(np.clip(np.linalg.norm(normals(p0)-normals(p1),axis=1)/2,0,1))).max()))
    assert result["bridgeS2"]["maxVertexMm"] < .0001
    assert result["bridgeS2"]["maxFaceNormalDegrees"] < .001
    assert result["peak512"]["calibratedWebGL"]["rimDistance95Px"] < 1
    bindings=json.loads((after/"bindings.json").read_bytes())
    clearance=[]
    for i in [0,10,4]:
        native=read(after/f"native{i}.bin");lash=read(after/f"lash{i}.bin")
        roots=np.array([r["weights"]@native[r["indices"]] for r in bindings])
        files=[after/f"native{i}.bin",*sorted(after.glob(f"gaze{i}_*.bin"))]
        for f in files:
            rec=lash_clearance(st@read(f),top,lash,roots,bindings)
            clearance.append(dict(file=f.name,rootClearanceMm=min(r["root_front_gap_mm"]["min"] for r in rec),
                                  fiberClearanceMm=min(r["free_body_front_gap_mm"]["min"] for r in rec)))
    result["clearance"]=clearance
    assert min(min(r["rootClearanceMm"],r["fiberClearanceMm"]) for r in clearance)>0
    glb=GLB(after/"closed.glb")
    node=next(n for n in glb.doc["nodes"] if n.get("name")=="GNM_Bald_Reference")
    skin=glb.doc["meshes"][node["mesh"]]["primitives"][0]["material"]
    ix=glb.doc["materials"][skin]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    _,actual=glb.image(glb.doc["textures"][ix]["source"])
    wanted=Image.open(assets/fit["textureFile"]).convert("RGBA")
    meta=json.loads((assets/"blink-closed-lids.json").read_bytes())
    for tile in meta["tiles"]:
        im=Image.open(assets/tile["file"]).convert("RGBA")
        wanted.paste(im,(tile["x"],tile["y"]),im.getchannel("A"))
    result["closedGlbExactSkin"]=np.array_equal(actual,np.asarray(wanted)[::-1])
    assert result["closedGlbExactSkin"]
    files=[out/"approved.png",Path("gifs/07_blink.gif"),assets/"fitted.json",
           *(assets/fit[k] for k in ("verticesFile","displacementFile","textureFile","blinkCorrectiveFile","faceSymmetryFile")),
           assets/"reference-blink-rim.bin", assets/"reference-brow-mask.bin",assets/"blink-closed-lids.json",
           *(assets/t["file"] for t in meta["tiles"]),Path("dist/app.js"),
           *(Path("dist/vendor")/f for f in ("BlinkAppearance.js","EyelashGeometry.js","SymmetricDeformation.js","SoftwareRenderer.js","HairGroom.js","HairSystem.js"))]
    result["sha256"]={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (out/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["peak512"],result["bridgeS2"],min(r["fiberClearanceMm"] for r in clearance))


if __name__=="__main__":
    main()

