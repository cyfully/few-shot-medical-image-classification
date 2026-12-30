"""Image measurements for the no-specialist pilot. No checkpoints or annotations."""
import numpy as np


TOOLS = ('field_color', 'field_texture', 'field_layout',
         'detail_color', 'detail_texture', 'detail_layout')


def region(images, detail):
    # Input is the native 128 by 128 RGB image. Use no neighbouring images.
    a = images.astype(np.float32) / 255
    if not detail:
        return a.reshape(len(a), 64, 2, 64, 2, 3).mean(axis=(2, 4))
    # Select the 64-pixel window with strongest average dark and violet signal.
    # This is a contrast heuristic, not a nucleus mask.
    r, g, b = a.transpose(3, 0, 1, 2)
    s = (.5*(r+b)-g).clip(min=0) + .4*(1-g)
    starts = [0, 16, 32, 48, 64]
    windows = [(i, j) for i in starts for j in starts]
    val = np.stack([s[:, i:i+64, j:j+64].mean((1, 2)) for i,j in windows])
    best = val.argmax(axis=0)
    return np.stack([x[i:i+64,j:j+64] for x, (i,j) in
                     zip(a, (windows[k] for k in best), strict=True)])


def hist(code, size):
    offsets = size*np.arange(len(code))[:, None]
    bins = (code.reshape(len(code), -1).astype(np.int32) + offsets).ravel()
    counts = np.bincount(bins, minlength=size*len(code)).reshape(len(code), size)
    return np.sqrt(counts / counts.sum(1, keepdims=True)).astype('f')


def count(x, bins, low, high):
    return np.clip((x-low)*(bins/(high-low)), 0, bins-1).astype(np.int32)


def color(x):
    r,g,b = x.transpose(3,0,1,2)
    lum = count((r+2*g+b)/4, 16, 0, 1)
    red = count(r-g, 12, -.18, .54)
    blue = count(b-g, 12, -.18, .54)
    return np.hstack([hist(red*12+blue,144), hist(lum*12+blue,192),
                      hist(lum*12+red,192)])


def texture(x):
    r,g,b = x.transpose(3,0,1,2)
    desc = []
    for layer in ((r+2*g+b)/4, b-r):
        center = layer[:,4:-4,4:-4]
        for step in (1, 2, 4):
            around = [(-step,0),(-step,step),(0,step),(step,step),
                      (step,0),(step,-step),(0,-step),(-step,-step)]
            diffs = np.stack([layer[:,4+i:60+i,4+j:60+j]-center for i,j in around])
            bits = diffs >= 0
            transitions = (bits != np.roll(bits,1,axis=0)).sum(0)
            pattern = np.where(transitions > 2, 9, bits.sum(0))
            contrast = count(np.log1p(255*np.abs(diffs).mean(0)), 8, 0., 5.)
            desc.append(hist(pattern*8+contrast, 80))
    return np.hstack(desc)


def layout(x):
    r,g,b = x.transpose(3,0,1,2)
    desc = []
    # Approximate spatial distribution of dark and coloured pixels at four scales.
    for m in (1-g, b-r, r-g, b-g):
        mu = m.mean((1,2), keepdims=True)
        sd = m.std((1,2), keepdims=True)
        z = (m-mu)/(sd+.005)
        for d in (2,4,8,16):
            v = z.reshape(len(z),64//d,d,64//d,d)
            low = count(v.mean((2,4)), 8, -2, 2)
            spread = count(v.std((2,4)), 6, 0, 1.5)
            desc.append(hist(low*6+spread,48))
    return np.hstack(desc)


def extract(images, names, batch=32):
    """Run only requested measurements. Calls on distinct images are independent."""
    assert set(names) <= set(TOOLS)
    parts = {k: [] for k in names}
    funcs = dict(color=color, texture=texture, layout=layout)
    for j in range(0, len(images), batch):
        for view in ('field', 'detail'):
            selected = [k for k in names if k.startswith(view+'_')]
            if selected:
                x = region(images[j:j+batch], view=='detail')
                for k in selected:
                    parts[k].append(funcs[k.split('_')[1]](x))
    result = {k: np.vstack(v) for k,v in parts.items()}
    assert all(np.isfinite(arr).all() for arr in result.values())
    return result
