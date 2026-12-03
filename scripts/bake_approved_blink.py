"""Bake the approved closed lid onto the visible skin UVs of the shipped S2 pose."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.sparse import load_npz

from audit_face_details_v18 import project
from raster_backend import RasterBackend


def feather(distance, width):
    t = np.clip(distance / width, 0, 1)
    return t * t * (3 - 2 * t)


def aligned_reference(image):
    neutral = np.array(Image.open("gifs/07_blink.gif").convert("RGB"))
    size = neutral.shape[0]
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    mask = np.zeros((size, size), np.uint8)
    cv2.ellipse(mask, (273, 262), (102, 141), 0, 0, 360, 255, -1)
    mask[181:251, 180:373] = 0
    gray = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    score, matrix = cv2.findTransformECC(gray(neutral), gray(resized), np.eye(2, 3, dtype="f4"),
                                         cv2.MOTION_AFFINE, (3, 100, 1e-7), mask, 5)
    scale = image.shape[0] / size
    # Convert pixel-centre translations from the GIF grid to the original grid.
    high = matrix.copy()
    high[:, 2] = matrix[:, 2] * scale + (1 - scale) * .5 * (matrix[:, :2].sum(1) - 1)
    return cv2.warpAffine(image, high, image.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), scale, matrix, score


def separate_lashes(image, scale):
    """Retain continuous eyeliner. Reconstruct diffuse skin below it, where the tubes render."""
    gray = gaussian_filter(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(float), (.35*scale, .7*scale))
    result = image.copy()
    for x0, x1 in [(191, 254), (295, 362)]:
        xs = np.arange(round(x0*scale), round(x1*scale))
        top, bottom = round(225*scale), round(245*scale)
        rim = gaussian_filter1d(gray[top:bottom, xs].argmin(0).astype(float) + top, scale)
        rows = np.arange(top, round(252*scale))
        y, x = np.meshgrid(rows, xs, indexing="ij")
        d = (y-rim)/scale
        edge = feather((xs/scale-x0), 6)*feather((x1-xs/scale), 6)
        weight = feather(d-.20, 1.35)*feather(8-d, 2)*edge
        # Horizontal closing removes fine, near-vertical fibres while retaining
        # the diffuse penumbra. Smooth along the curved rim, not image rows.
        offsets = np.arange(-round(7*scale), round(14*scale))
        coords = [rim + offsets[:, None], np.broadcast_to(xs, (len(offsets), len(xs)))]
        width = 2*round(1.6*scale)+1
        for k in range(3):
            strip = map_coordinates(image[:, :, k].astype("f4"), coords, order=1)
            skin = cv2.morphologyEx(strip, cv2.MORPH_CLOSE, np.ones((1, width), np.uint8))
            skin = gaussian_filter(skin, (.45*scale, 1.7*scale))
            sampled = map_coordinates(skin, [y-rim-offsets[0], x-xs[0]], order=1, mode="nearest")
            dst = result[:, :, k]
            dst[y, x] = np.rint(dst[y, x]*(1-weight) + sampled*weight)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("closed_native", type=Path, help="17821 native XYZ triples from a full reference blink")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    assets = Path("dist/assets")
    fit = json.loads((assets/"fitted.json").read_bytes())
    camera = fit["cameras"][0]
    target, scale, matrix, score = aligned_reference(np.array(Image.open(args.reference).convert("RGB")))
    clean = separate_lashes(target, scale)
    atlas = np.array(Image.open(assets/fit["textureFile"]).convert("RGB"))
    size = atlas.shape[0]
    sub = Path(".work/refine-v2/subdivision")
    top = np.load(sub/"topology_l2.npz")
    v = load_npz(sub/"stencil_l2.npz") @ np.fromfile(args.closed_native, "<f4").reshape(-1, 3)
    uv, uf = top["render_uv"], top["render_triangles"]
    faces = top["render_to_vertex"][uf]
    p = project(v, camera)
    skin = top["render_triangle_material"] == 0
    rb = RasterBackend()
    depth = rb.depth(np.column_stack([(p[:, :2]-.5)*4, p[:, 2]]), faces, 2048)
    parts = []
    for number, (left, right) in enumerate([(186, 258), (291, 366)]):
        inside = (p[:, 0]>left-3)&(p[:, 0]<right+3)&(p[:, 1]>201)&(p[:, 1]<257)&(p[:, 2]>.1)
        keep = skin & inside[faces].any(1)
        # Rasterize a small square in original atlas texels, retaining UV seams.
        tex = uv * [size-1, -(size-1)] + [0, size-1]
        lo = np.floor(tex[uf[keep]].min(axis=(0, 1))).astype(int)
        hi = np.ceil(tex[uf[keep]].max(axis=(0, 1))).astype(int)
        span = int(max(hi-lo)+1)
        local = (tex-lo)/[span-1, -(span-1)] + [0, 1]
        pos, _, covered = rb.uv_surface(p, p, faces[keep], local, uf[keep], span)
        iy, ix = np.nonzero(covered)
        x, y, z = pos[iy, ix].T
        x -= .5
        y -= .5
        visible = map_coordinates(depth, [y*4, x*4], order=1)-z
        mask = feather(x-left, 8)*feather(right-x, 8)*feather(y-205, 10)*feather(254-y, 7)*feather(.0025-visible,.001)
        patch = np.zeros((span, span, 4), np.uint8)
        for k in range(3):
            patch[iy, ix, k] = map_coordinates(clean[:, :, k], [(y+.5)*scale-.5, (x+.5)*scale-.5], order=1)
        patch[iy, ix, 3] = np.rint(255*mask)
        sy, sx = np.nonzero(patch[:, :, 3])
        a, b = int(sx.min()), int(sy.min())
        tile = patch[b:sy.max()+1, a:sx.max()+1].copy()
        ox, oy = (lo+[a,b]).tolist()
        # Store the effective colour relative to the exact neutral atlas. The
        # alpha mask explicitly identifies the actually changed skin texels.
        base = atlas[oy:oy+len(tile), ox:ox+tile.shape[1]]
        mix = tile[:,:,3:4].astype(float)/255
        tile[:,:,:3] = np.rint(base*(1-mix) + tile[:,:,:3]*mix)
        tile[:,:,3] = np.any(base!=tile[:,:,:3],axis=2)*255
        tile[tile[:,:,3]==0,:3] = 0
        file = f"blink-closed-lid-{number}.png"
        Image.fromarray(tile).save(args.output/file)
        parts.append(dict(file=file, x=ox, y=oy, width=tile.shape[1], height=tile.shape[0]))
    meta = dict(atlasSize=size, tiles=parts)
    (args.output/"blink-closed-lids.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(meta, "non-eye alignment ECC",score,"matrix",matrix.tolist())


if __name__ == "__main__":
    main()
