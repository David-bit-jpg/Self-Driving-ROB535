"""Diagnostic: recall of night people by the RGB teacher (src_relight seed 0) at input short side 640 vs 1280.
Hidden labels of the night TRAINING images are used for analysis only; nothing is chosen on them."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import json, sys, numpy as np, torch
from data import load, objects, read_split
from model import Trainer, build
import uda
torch.set_num_threads(4)
R = sys.argv[1]; names = uda.tod(read_split(R, 'train'), 'N')
t = Trainer(build(3, False), 3); t.load_state_dict(torch.load('runs_uda/src_relight_s0/trainer.pth', weights_only=True, map_location='cpu'), strict=False)
net = t.net.eval()
res = {}
for side in (640, 1280):
    net.transform.min_size, net.transform.max_size = (side,), int(side * 1.5)
    best, area = [], []
    with torch.no_grad():
        for n in names:
            rgb, _, lab = load(R, n); G = objects(R, n, lab)[2].astype(bool)
            if not len(G): continue
            r = net([torch.from_numpy(rgb).permute(2, 0, 1).float() / 255])[0]
            M = (r['masks'][:, 0] > .5).numpy(); S = r['scores'].numpy()
            I = (M[:, None] & G[None]).sum((2, 3)) / np.maximum(1, (M[:, None] | G[None]).sum((2, 3))) if len(M) else np.zeros((0, len(G)))
            best += [S[I[:, j] >= .5].max() if len(M) and (I[:, j] >= .5).any() else 0. for j in range(len(G))]
            area += G.sum((1, 2)).tolist()
    b, a = np.array(best), np.array(area)
    res[side] = {'recall@0.05': float((b >= .05).mean()), 'recall@0.5': float((b >= .5).mean()), 'recall@0.7': float((b >= .7).mean()),
                 'small(<800px)@0.5': float((b[a < 800] >= .5).mean()), 'large(>=800px)@0.5': float((b[a >= 800] >= .5).mean())}
    print(side, res[side], flush=True)
json.dump(res, open('figures_uda/diag_scale.json', 'w'), indent=1)
