"""python diag_ir.py MFNET_ROOT    what the IR teacher sees that the RGB teacher does not (diagnostic only, CPU).
Night TRAINING images with their hidden labels (never used to choose anything) and day training images.
IR teacher = ir_teacher_s0 on IR; RGB teacher = src_relight_s0 on RGB."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import json
import sys
import numpy as np
import torch
from data import load, objects, read_split
from model import Trainer, build
import uda

torch.set_num_threads(4)
R = sys.argv[1]


def net(run):
    t = Trainer(build(3, False), 3)
    t.load_state_dict(torch.load('runs_uda/%s_s0/trainer.pth' % run, weights_only=True, map_location='cpu'), strict=False)
    return t.net.eval()


N = dict(ir=net('ir_teacher'), rgb=net('src_relight'))
names = read_split(R, 'train')
rows, extra = [], dict(D=[], N=[])        # per person: tod, area, best IR score, best RGB score; unmatched confident IR dets
with torch.no_grad():
    for k, n in enumerate(names):
        rgb, ir, lab = load(R, n)
        G = objects(R, n, lab)[2].astype(bool)
        x = dict(rgb=torch.from_numpy(rgb).permute(2, 0, 1).float() / 255,
                 ir=torch.from_numpy(ir)[None].float().div(255).expand(3, -1, -1))
        best = {}
        for key in ('ir', 'rgb'):
            r = N[key]([x[key]])[0]
            M, S = (r['masks'][:, 0] > .5).numpy(), r['scores'].numpy()
            I = (M[:, None] & G[None]).sum((2, 3)) / np.maximum(1, (M[:, None] | G[None]).sum((2, 3))) if len(M) and len(G) else np.zeros((len(M), len(G)))
            best[key] = [float(S[I[:, j] >= .5].max()) if (I[:, j] >= .5).any() else 0. for j in range(len(G))]
            if key == 'ir':
                extra[n[-1]].append(int(sum(1 for i in range(len(M)) if S[i] >= .7 and (not len(G) or I[i].max() < .3))))
        for j in range(len(G)):
            rows.append((n[-1], int(G[j].sum()), best['ir'][j], best['rgb'][j]))
        if k % 100 == 0:
            print(k, len(names), flush=True)
out = {}
for t in 'DN':
    a = np.array([r[1:] for r in rows if r[0] == t])
    area, si, sr = a.T
    ab = [0, 300, 800, 2000, 1e9]
    out[t] = dict(people=len(a), images=len(extra[t]),
                  recall_at_0_5=dict(ir=float((si >= .5).mean()), rgb=float((sr >= .5).mean())),
                  recall_by_area_at_0_5=dict(bins=ab[:-1], n=[int(((area >= l) & (area < h)).sum()) for l, h in zip(ab, ab[1:])],
                                             ir=[float((si[(area >= l) & (area < h)] >= .5).mean()) for l, h in zip(ab, ab[1:])],
                                             rgb=[float((sr[(area >= l) & (area < h)] >= .5).mean()) for l, h in zip(ab, ab[1:])]),
                  ir_only=float(((si >= .5) & (sr < .5)).mean()), rgb_only=float(((sr >= .5) & (si < .5)).mean()),
                  confident_ir_dets_without_label=int(sum(extra[t])))
json.dump(out, open('figures_uda/diag_ir.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
