"""python src/evaluate.py --data MFNET_ROOT --ckpt runs_uda/EXP_sSEED/model.pth     re-score a saved model, no training.
Accepts a plain Mask R-CNN state dict (model.pth, the final student) or a Trainer state dict (trainer.pth, a stage-1 run).
Prints the test scores; with --check it also compares them with the result.json saved next to the checkpoint."""
import argparse
import json
import os
import torch
from data import MFNet
from model import build
from run import coco_gt, predict, score
from uda import DEV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--split', default='test', choices=['val', 'test'])
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    sd = torch.load(a.ckpt, map_location='cpu', weights_only=True)
    if any(k.startswith('net.') for k in sd):
        sd = {k[4:]: v for k, v in sd.items() if k.startswith('net.')}
    net = build(3, False)
    miss = net.load_state_dict(sd, strict=False)
    assert not miss.missing_keys, miss.missing_keys[:5]
    net = net.to(DEV).eval()
    e = MFNet(a.data, a.split)
    res = score(coco_gt(e), predict(net, e, 3), e.names)
    print(json.dumps({k: round(v, 2) for k, v in res.items() if k.count('_') == 1}))
    if a.check:
        ref = json.load(open(os.path.join(os.path.dirname(a.ckpt), 'result.json')))[a.split]
        diff = max(abs(res[k] - ref[k]) for k in ref if k in res)
        print('max difference to the saved result.json: %.3f AP' % diff)


if __name__ == '__main__':
    main()
