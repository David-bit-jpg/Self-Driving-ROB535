"""Diagnostic before the gain-normalization runs: an existing stage-1 RGB model (src_rgb seed 0), tested on the
VALIDATION split with and without gain normalization. The test split is not touched."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import json, sys, torch
from data import read_split
from model import Trainer, build, gain_normalize
from run import coco_gt, predict, score
from data import MFNet
import uda
R = sys.argv[1]
torch.cuda.set_per_process_memory_fraction(.18)
src = uda.tod(read_split(R, 'train'), 'D')
ref = uda.source_mean(R, src); print('source mean RGB', [round(v, 3) for v in ref])
va = MFNet(R, 'val'); gt = coco_gt(va)
night = [n for n in va.names if n.endswith('N')]
import numpy as np; from data import load
print('night val mean RGB', (np.mean([load(R, n)[0].reshape(-1, 3).mean(0) for n in night], 0) / 255).round(3))
for g in (False, True):
    net = build(3, False)
    if g: gain_normalize(net, ref)
    tr = Trainer(net, 3); tr.load_state_dict(torch.load('runs_uda/src_rgb_s0/trainer.pth', weights_only=True), strict=False)
    r = score(gt, predict(tr.net.cuda(), va, 3), va.names)
    print('gain' if g else 'plain', {k: round(v, 1) for k, v in r.items() if k in ('night_segm', 'night_bbox', 'night_segm_AP50', 'day_segm')}, flush=True)
