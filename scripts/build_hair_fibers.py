"""Generate the center-part groom's longitudinal albedo and tip coverage atlas."""
from pathlib import Path

import numpy as np
from PIL import Image


def build():
    rng = np.random.default_rng(1821)
    width, height = 2048, 768
    x = np.arange(width)[None, :]
    t = np.linspace(0, 1, height)[:, None]
    # Coherent waviness keeps the same fine fibers visible from root to tip.
    s = x + 3 * np.sin(9*t + x*.014) + 1.8*np.sin(14*t + x*.042)
    s += 9*np.sin(5*t + x*.006)*np.sin(np.pi*t)

    def noise(period):
        knots = np.arange(-2*period, width+3*period, period)
        return np.interp(s, knots, rng.uniform(-1, 1, len(knots)))

    locks, strands, fibers = noise(46), noise(6), noise(1)
    body = 46 + 9*locks + 8*strands + 10*fibers + 4*noise(16)
    body += np.maximum(0, fibers-.54)*32 * (.65+.35*np.cos(8*t+s*.014))
    body *= .86+.14*np.sin(np.pi*np.minimum(1,t*3)/2)
    # Each clump terminates in individual, staggered, sub-pixel fibers.
    end = .956 + .022*locks + .014*strands + .009*fibers
    alpha = np.clip((end-t)*350 + .5, 0, 1)
    edge_density = np.clip((x + 5*np.sin(19*t)+2*np.sin(92*t))/47, 0, 1)
    edge_density *= .55+.45*np.clip(t/.012, 0, 1)
    alpha *= np.clip(4*(edge_density - .5 + .34*fibers + .13*strands), 0, 1)
    rgba = np.stack((body*1.045, body*.979, body*.968, alpha*255), axis=2)
    output = Path(__file__).resolve().parents[1]/'dist/assets/center-part-fibers.png'
    Image.fromarray(np.uint8(np.clip(rgba, 0, 255))).save(output, optimize=True)


if __name__ == '__main__':
    build()
