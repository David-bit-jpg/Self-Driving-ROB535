"""MFNet reader. images/*.png are RGB+IR (4 channels), labels/*.png are semantic classes.
Instances come from the official polygons (instances.json, see make_instances.py); an image without polygons falls back
to connected components of the label, where touching objects of one class merge."""
import functools
import json
import os
import cv2
import numpy as np
import torch
from scipy import ndimage

PERSON = 2                                        # label value of a person in MFNet
CLASSES = {1: 'person'}                           # what the model detects
MIN_AREA = 60                                     # pixels, smaller components are dropped


def read_split(root, split):
    with open(os.path.join(root, split + '.txt')) as f:
        return [x.strip() for x in f if x.strip() and 'flip' not in x]      # flips are made on the fly


def load(root, name):
    im, lab = (cv2.imdecode(np.fromfile(os.path.join(root, d, name + '.png'), np.uint8), cv2.IMREAD_UNCHANGED)
               for d in ('images', 'labels'))
    assert im.ndim == 3 and im.shape[2] == 4, 'expected RGB+IR in ' + name
    return im[:, :, 2::-1].copy(), im[:, :, 3].copy(), (lab if lab.ndim == 2 else lab[:, :, 0])


@functools.lru_cache(None)
def polygons(root):
    p = os.path.join(root, 'instances.json')
    return json.load(open(p)) if os.path.exists(p) else {}


def objects(root, name, lab):
    if name not in polygons(root):
        return instances(lab)
    boxes, labels, masks = [], [], []
    for c, q in polygons(root)[name]:
        if c != PERSON:
            continue
        m = np.zeros(lab.shape, np.uint8)
        cv2.fillPoly(m, [np.array(q, np.int32)], 1)
        m &= lab == c                             # parts hidden by another class are removed
        y, x = np.where(m)
        if len(y) >= MIN_AREA and np.ptp(x) > 1 and np.ptp(y) > 1:
            boxes.append([x.min(), y.min(), x.max() + 1, y.max() + 1]); labels.append(1); masks.append(m)
    return (np.array(boxes, np.float32).reshape(-1, 4), np.array(labels, np.int64),
            np.array(masks, np.uint8).reshape(-1, *lab.shape))


def instances(lab):
    boxes, labels, masks = [], [], []
    for c in (PERSON,):
        comp, n = ndimage.label(lab == c, np.ones((3, 3)))
        for k in range(1, n + 1):
            m = comp == k
            y, x = np.where(m)
            if len(y) >= MIN_AREA and np.ptp(x) > 1 and np.ptp(y) > 1:
                boxes.append([x.min(), y.min(), x.max() + 1, y.max() + 1]); labels.append(1); masks.append(m)
    return (np.array(boxes, np.float32).reshape(-1, 4), np.array(labels, np.int64),
            np.array(masks, np.uint8).reshape(-1, *lab.shape))


def ir_silhouette(ir, boxes, pad=2):
    """Bright IR pixels inside each training box, with one Otsu threshold per box. No mask label is used."""
    out = np.zeros(ir.shape, np.uint8)
    for x0, y0, x1, y1 in boxes.astype(int):
        w = slice(max(0, y0 - pad), y1 + pad), slice(max(0, x0 - pad), x1 + pad)
        c = ir[w].copy()
        if int(c.max()) - int(c.min()) >= 8:      # no thermal contrast, no target
            t, _ = cv2.threshold(c, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            out[w] |= (c > t).astype(np.uint8)
    return out


class MFNet(torch.utils.data.Dataset):
    """Returns RGB+IR image, target, silhouette (from IR, or from the mask labels for the control), name."""

    def __init__(self, root, split, train=False, sil='ir'):
        self.root, self.train, self.sil, self.names = root, train, sil, read_split(root, split)
        if train:
            self.names = [n for n in self.names if len(objects(root, n, load(root, n)[2])[0])]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        rgb, ir, lab = load(self.root, self.names[i])
        boxes, labels, masks = objects(self.root, self.names[i], lab)
        sil = ir_silhouette(ir, boxes) if self.sil == 'ir' else masks.max(0) if len(masks) else np.zeros_like(ir)
        x = np.concatenate([rgb, ir[:, :, None]], 2)
        if self.train and torch.rand(1).item() < .5:
            x, sil, masks, boxes = x[:, ::-1], sil[:, ::-1], masks[:, :, ::-1], boxes.copy()
            boxes[:, [0, 2]] = x.shape[1] - boxes[:, [2, 0]]
        t = lambda a: torch.from_numpy(a.copy())
        x = t(x).permute(2, 0, 1).float() / 255
        if self.train:                            # brightness jitter on RGB only
            x[:3] = (x[:3] * (.7 + .6 * torch.rand(1))).clamp(0, 1)
        return x, dict(boxes=t(boxes), labels=t(labels), masks=t(masks)), t(sil).float(), self.names[i]


def collate(b):
    return tuple(zip(*b))
