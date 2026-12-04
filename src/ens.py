"""Cross-sensor teacher voting for day -> night person segmentation (seed ensemble + mirror image,
and agreement between teachers taught by different sensors).

Teachers (stage 1, all RGB-only at inference, trained on the labeled day source):
  RGB group  = src_relight seeds 0,1,2   (night relighting, no IR)
  IR group   = src_full seeds 0,1,2       (relighting + IR silhouette head + IR cut-out paste + thermal-prior mask head)
Pseudo labels (stage 2, made once per configuration, RGB of the unlabeled night images only):
  every teacher runs on the image and its mirror image -> voters; detections of all voters are grouped by mask IoU;
  a group's vote = sum of its scores / number of voters (a voter that missed it adds 0); kept if vote >= VOTE.
  agree: additionally each teacher group alone must give a vote >= VOTE (agreement check).
  mask = mean of the member soft masks > .5.
Student: plain Mask R-CNN from COCO on day labels (half of them relit to night colours) + night pseudo labels.

Fixed before any run: VOTE = .5 (the common default score cut), same-person mask IoU = .5, mask .5.

python ens.py --data D --exp E --seed S
  st_single     one teacher (src_relight, same seed), no mirror, score >= .5    (control: threshold + relit student)
  st_ens_rgb    vote of the RGB group          st_ens_ir   vote of the IR group
  st_ens_both   vote of both groups            st_ens_agree  both groups + agreement check
  st_single_t7  as st_single but score >= .7   st_single_plain  st_single labels, student without relit day images
"""
import argparse
import json
import os
import numpy as np
import torch
from pycocotools import mask as mu
from data import load, read_split
from model import Trainer, build
from run import rle
import uda
from uda import DEV, Pseudo, Source, evaluate, pseudo_quality, tod, train

VOTE, SAME, MASK = .5, .5, .5
GROUPS = dict(rgb=('src_relight', False), ir=('src_full', True))          # stage-1 run, thermal-prior head
EXPS = dict(st_single=None, st_ens_rgb=['rgb'], st_ens_ir=['ir'], st_ens_both=['rgb', 'ir'], st_ens_agree=['rgb', 'ir'],
            st_single_t7=None, st_single_plain=None)
# controls of st_single, one factor each: (score threshold, student sees relit day images)
SINGLE = dict(st_single=(.5, True), st_single_t7=(.7, True), st_single_plain=(.5, False))


def teacher(out, run, prior, seed):
    net = build(3, False, prior)
    t = Trainer(net, 3, w_sil=1. if prior else 0.)
    miss = t.load_state_dict(torch.load('%s/%s_s%d/trainer.pth' % (out, run, seed), weights_only=True, map_location='cpu'), strict=False)
    assert not miss.unexpected_keys and not [k for k in miss.missing_keys if not k.startswith('sil_head')], miss
    return t.net.to(DEV).eval()


@torch.no_grad()
def detect(net, x, flip):
    """soft masks (N,H,W) and scores of one RGB image; flip runs on the mirror image and maps back"""
    r = net([x.flip(-1) if flip else x])[0]
    m = r['masks'][:, 0]
    return (m.flip(-1) if flip else m), r['scores']


def vote(dets, nvote, group_of, agree, th=VOTE):
    """dets: list of (voter, soft mask, score). Greedy grouping by mask IoU, best scores first."""
    dets.sort(key=lambda d: -float(d[2]))
    groups = []                                    # each: dict(rep=binary mask, members=[(voter, mask, score)])
    for v, m, s in dets:
        b = m > MASK
        if b.sum() == 0:
            continue
        best, bi = 0., None
        for i, g in enumerate(groups):
            if v in g['voters']:
                continue
            iou = float((b & g['rep']).sum()) / float((b | g['rep']).sum())
            if iou > best:
                best, bi = iou, i
        if bi is not None and best >= SAME:
            groups[bi]['members'].append((v, m, s)); groups[bi]['voters'].add(v)
        else:
            groups.append(dict(rep=b, members=[(v, m, s)], voters={v}))
    out = []
    for g in groups:
        score = sum(float(s) for _, _, s in g['members']) / nvote
        if score < th:
            continue
        if agree:
            ok = True
            for grp, n in nvote_per_group(group_of).items():
                if sum(float(s) for v, _, s in g['members'] if group_of[v] == grp) / n < VOTE:
                    ok = False
            if not ok:
                continue
        mask = torch.stack([m.float() for _, m, _ in g['members']]).mean(0) > MASK
        out.append(mask)
    return out


def nvote_per_group(group_of):
    c = {}
    for g in group_of.values():
        c[g] = c.get(g, 0) + 1
    return c


def make_pseudo(a, names, groups, agree, seed=None, th=VOTE):
    voters, group_of = [], {}
    if groups is None:                             # st_single: one teacher, no mirror
        voters.append((teacher(a.out, 'src_relight', False, seed), False)); group_of[0] = 'rgb'
    else:
        for g in groups:
            run, prior = GROUPS[g]
            for s in (0, 1, 2):
                net = teacher(a.out, run, prior, s)
                for flip in (False, True):
                    group_of[len(voters)] = g; voters.append((net, flip))
    labels = {}
    for n in names:
        x = torch.from_numpy(load(a.data, n)[0]).permute(2, 0, 1).float().div(255).to(DEV)
        dets = []
        for v, (net, flip) in enumerate(voters):
            m, s = detect(net, x, flip)
            dets += [(v, m[k].half(), s[k]) for k in range(len(s)) if s[k] >= .1]   # below .1 cannot move a vote of .5
        keep = vote(dets, len(voters), group_of, agree, th)
        labels[n] = [rle(k.cpu().numpy()) for k in keep if int(k.sum()) >= uda.MIN_AREA]
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--exp', required=True, choices=list(EXPS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pseudo_only', action='store_true', help='make the shared pseudo labels and stop')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--bs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=.0025)
    ap.add_argument('--out', default='runs_uda')
    a = ap.parse_args()
    if DEV == 'cuda':
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('TMR_MEM', .15)))
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tr_names = read_split(a.data, 'train')
    src, tgt = tod(tr_names, 'D'), tod(tr_names, 'N')
    groups, agree = EXPS[a.exp], a.exp == 'st_ens_agree'
    d = os.path.join(a.out, '%s_s%d' % (a.exp, a.seed))
    # shared pseudo labels of an ensemble (made once, the same for every student seed); st_single has one per seed
    pd = d if groups is None else os.path.join(a.out, 'pseudo_' + a.exp)
    if a.exp == 'st_single_plain':                 # exactly the pseudo labels of st_single, same seed
        pd = os.path.join(a.out, 'st_single_s%d' % a.seed)
    th, relit = SINGLE.get(a.exp, (VOTE, True))
    os.makedirs(pd, exist_ok=True)
    if not os.path.exists(pd + '/pseudo.json'):
        labels = make_pseudo(a, tgt, groups, agree, a.seed, th)
        info = pseudo_quality(a.data, labels)
        json.dump(labels, open(pd + '/pseudo.json', 'w')); json.dump(info, open(pd + '/pseudo_info.json', 'w'))
        print('pseudo labels', info, flush=True)
    if a.pseudo_only:
        return
    if os.path.exists(d + '/result.json'):
        raise SystemExit('done already: ' + d)
    os.makedirs(d, exist_ok=True)
    labels, info = json.load(open(pd + '/pseudo.json')), json.load(open(pd + '/pseudo_info.json'))
    tr = Trainer(build(3), 3).to(DEV)
    ds = torch.utils.data.ConcatDataset([Source(a.data, src, False, tgt, relight=relit), Pseudo(a.data, labels)])
    train(tr, ds, a, d, len(Source(a.data, src)))
    res = evaluate(tr.net, a.data, d)
    res['pseudo'] = info
    json.dump(res, open(d + '/result.json', 'w'), indent=1)
    print({k: round(v, 2) for k, v in res['test'].items() if k.count('_') == 1})


if __name__ == '__main__':
    main()
