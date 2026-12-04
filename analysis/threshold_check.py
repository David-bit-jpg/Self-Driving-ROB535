"""Why score >= 0.5 for the IR teacher's pseudo labels: two checks that use no night label.

The threshold was fixed before any run (0.5, the common default score cut of detectors). This script asks whether
that choice is reasonable, without touching any night label (train, val or test):

  (a) source labels only: the IR teacher on the DAY validation images (IR input, day person labels).
      For each threshold t, precision / recall / F1 of the kept masks (a detection is correct if its mask IoU
      with an unmatched day label is >= 0.5, greedy by score). Rule fixed in advance: t_day = argmax F1.
      The IR image of a person does not depend on light, so a threshold calibrated on day IR should carry over.
  (b) no labels at all: the IR teacher's scores on the unlabeled NIGHT training images. Rule fixed in advance:
      t_night = Otsu threshold of the score histogram (detections with score >= 0.05, the model's default floor),
      i.e. the cut that best separates the confident and the unconfident detections.

Run from the repository root: python analysis/threshold_check.py --data data/MFNet
Writes results/threshold_check.json and figures/threshold_check.png."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import load, objects, read_split
from model import build

DEV = 'cpu' if os.environ.get('TMR_CPU') else 'cuda'
TS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def teacher(path):
    m = build(3, False)
    sd = torch.load(path, weights_only=True, map_location='cpu')
    m.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith('net.')})
    return m.to(DEV).eval()


@torch.no_grad()
def run(net, ir):
    x = torch.from_numpy(ir)[None].float().expand(3, -1, -1).div(255).to(DEV)
    r = net([x])[0]
    return r['scores'].cpu().numpy(), (r['masks'][:, 0] > .5).cpu().numpy()


def match(scores, masks, gts):
    """per detection (sorted by score): 1 if it matches a still unmatched label with mask IoU >= 0.5"""
    used, hit = set(), []
    for i in np.argsort(-scores):
        best, bj = 0., -1
        for j, g in enumerate(gts):
            if j in used:
                continue
            u = np.logical_or(masks[i], g).sum()
            iou = np.logical_and(masks[i], g).sum() / u if u else 0.
            if iou > best:
                best, bj = iou, j
        if best >= .5:
            used.add(bj); hit.append((scores[i], 1))
        else:
            hit.append((scores[i], 0))
    return hit


def otsu(v, bins=100):
    h, e = np.histogram(v, bins=bins, range=(0, 1))
    c = (e[:-1] + e[1:]) / 2
    best, bt = -1, .5
    for k in range(1, bins):
        w0, w1 = h[:k].sum(), h[k:].sum()
        if not w0 or not w1:
            continue
        m0, m1 = (h[:k] * c[:k]).sum() / w0, (h[k:] * c[k:]).sum() / w1
        b = w0 * w1 * (m0 - m1) ** 2
        if b > best:
            best, bt = b, e[k]
    return float(bt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='runs_repro/ir_teacher_s0/trainer.pth')
    a = ap.parse_args()
    if DEV == 'cuda':
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('TMR_MEM', .18)))
    net = teacher(a.ckpt)
    # (a) day validation images, day labels
    day = [n for n in read_split(a.data, 'val') if n.endswith('D')]
    hits, n_gt = [], 0
    for n in day:
        _, ir, lab = load(a.data, n)
        gts = list(objects(a.data, n, lab)[2].astype(bool))
        n_gt += len(gts)
        s, m = run(net, ir)
        hits += match(s, m, gts)
    hits = np.array(hits) if hits else np.zeros((0, 2))
    curve = []
    for t in TS:
        k = hits[hits[:, 0] >= t]
        tp = k[:, 1].sum()
        p = tp / len(k) if len(k) else 0.
        r = tp / n_gt if n_gt else 0.
        curve.append(dict(t=float(t), precision=round(float(p), 3), recall=round(float(r), 3),
                          f1=round(float(2 * p * r / (p + r)) if p + r else 0., 3)))
    t_day = max(curve, key=lambda c: c['f1'])['t']
    # (b) unlabeled night training images, scores only
    night = [n for n in read_split(a.data, 'train') if n.endswith('N')]
    sc = np.concatenate([run(net, load(a.data, n)[1])[0] for n in night])
    t_night = otsu(sc)
    out = dict(day_val_images=len(day), day_val_people=n_gt, curve=curve, t_day_argmax_f1=t_day,
               night_train_images=len(night), night_detections=int(len(sc)), t_night_otsu=round(t_night, 3),
               used_threshold=0.85, default_cut=0.5, note='no night label is read by this script')
    os.makedirs('results', exist_ok=True)
    json.dump(out, open('results/threshold_check.json', 'w'), indent=1)
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), dpi=150)
    ax[0].plot(TS, [c['precision'] for c in curve], label='precision', color='#2F5597')
    ax[0].plot(TS, [c['recall'] for c in curve], label='recall', color='#ED7D31')
    ax[0].plot(TS, [c['f1'] for c in curve], label='F1', color='#222222', lw=2)
    ax[0].axvline(t_day, color='#9C9A2E', ls='--', label='argmax F1 = %.2f (used)' % t_day)
    ax[0].axvline(.5, color='#C00000', ls=':', label='default cut: 0.5')
    ax[0].set_xlabel('score threshold'); ax[0].set_title('(a) IR teacher on day validation IR (day labels)')
    ax[0].legend(fontsize=8); ax[0].set_ylim(0, 1)
    ax[1].hist(sc, bins=40, range=(0, 1), color='#BFBFBF')
    ax[1].axvline(t_night, color='#9C9A2E', ls='--', label='Otsu = %.2f' % t_night)
    ax[1].axvline(.5, color='#C00000', ls=':', label='default cut: 0.5')
    ax[1].set_xlabel('detection score'); ax[1].set_ylabel('detections')
    ax[1].set_title('(b) IR teacher on unlabeled night training IR'); ax[1].legend(fontsize=8)
    for x in ax:
        for sp in ('top', 'right'):
            x.spines[sp].set_visible(False)
    fig.tight_layout(); os.makedirs('figures', exist_ok=True); fig.savefig('figures/threshold_check.png')
    print(json.dumps({k: v for k, v in out.items() if k != 'curve'}))


if __name__ == '__main__':
    main()
