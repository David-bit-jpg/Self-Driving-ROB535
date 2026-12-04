"""Thermal feature distillation for day -> night (IR exists only in the labeled day source).

Idea: a person looks the same in IR by day and by night, so an IR network's features do not depend on light.
Stage 1 teaches the RGB network to produce those features from RGB, also when its RGB input is relit to night colours:
  - ir_teacher   Mask R-CNN trained on day IR only (IR copied to 3 channels, COCO init, same recipe), shared by all seeds.
  - src_irkd     RGB Mask R-CNN on day labels, half of the images relit to target night colours (as src_relight),
                 + feature loss: every FPN level of the RGB network (after a 1x1 adapter) must match the IR teacher's
                 FPN features of the same, registered IR image. The relit image keeps its true IR, so the network
                 learns "whatever the light, give the IR features".
  - src_rgbkd    control: the same loss, but the teacher is the day RGB model (src_rgb, same seed) on the unrelit image.
                 Same consistency, no IR. src_irkd - src_rgbkd is what the IR adds.
Stage 2 (best recipe found so far, st_single_plain): the stage-1 network labels the night images once (score >= .5),
  a plain Mask R-CNN student learns from day labels + these pseudo labels. Only RGB at test time.
  - st_irkd (teacher src_irkd)   st_rgbkd (teacher src_rgbkd)   compare with st_single_plain (teacher src_relight).

Fixed before any run: feature weight 1, loss = MSE / mean square of the teacher feature (scale free), all FPN levels equal.

python irkd.py --data D --exp E --seed S
"""
import argparse
import json
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from pycocotools import mask as mu
from torchvision.ops import box_iou
from data import MFNet, load, read_split
from model import Trainer, build
from run import coco_gt, predict, score
import uda
from uda import DEV, Pseudo, Source, evaluate, pseudo_quality, tod, train

W_FEAT, TH = 1., .5
EXPS = ['ir_teacher', 'src_irkd', 'src_rgbkd', 'st_irkd', 'st_rgbkd', 'src_irkd_fg', 'st_irkd_fg', 'src_irkd_roi', 'st_irkd_roi']
EXPS += ['st_irlabel', 'st_irunion']
# Setting B (IR also recorded on the unlabeled night TRAINING images, never at test; e.g. a data-collection car with a
# thermal camera, production cars RGB only). The IR teacher (day labels only) labels the night training images from IR:
#   st_irlabel   MAIN METHOD. pseudo labels = IR teacher on night IR, score >= .5 (common default cut, fixed before any run); plain RGB student
#   st_irunion   IR-teacher labels + the RGB teacher labels of st_single (same seed) that overlap no IR label (mask IoU < .5)
EXPS += ['st_irlabel_kd', 'st_irvote']
EXPS += ['st_irlabel_t85']
#   st_irlabel_t85  st_irlabel with score >= TH_DAY. TH_DAY is chosen WITHOUT any night label, by a rule fixed before the
#                   run (analysis/threshold_check.py): the threshold with the best F1 of the IR teacher's masks on the DAY
#                   validation images (day labels, IR input). Result: 0.85. Night labels and test scores played no part.
TH_DAY = .85
EXPS += ['st_irlabel_band', 'st_irlabel_band05', 'ir_teacher_r2', 'st_irlabel_r2', 'st_irlabel_w', 'fuse_teacher', 'st_fuselabel']
EXPS += ['st_irlabel_vis']
#   st_irlabel_vis  teach only what the student can see: st_irlabel, but a pseudo label that is hard to see in the night RGB
#                   becomes an ignore region (BandTrainer: neither person nor background). Visibility = |mean luminance in
#                   the mask - mean of a 6-px ring around it| on raw RGB (analysis/visibility.py). Cut: Otsu over the 1127
#                   pseudo labels themselves (no label of any kind), written down before the run.
EXPS += ['cmp_fitnet', 'cmp_fine', 'cmp_resp', 'cmp_mmkd']
# Comparison: published distillation methods in our setting B. Same data as the main method (day labels + the unlabeled
# night RGB/IR training pairs), same frozen IR teacher (ir_teacher_s0), same schedule; RGB-only test. No pseudo labels:
# the detection losses use the day labels only, the distillation loss uses every image (day and night).
# All weights are the papers' or 1, fixed before any run.
#   cmp_fitnet  FitNets (Romero et al., ICLR 2015) / supervision transfer (Gupta et al., CVPR 2016): every FPN level of the
#               RGB student (1x1 adapter) regresses the IR teacher's features of the registered IR image (scale-free MSE)
#   cmp_fine    fine-grained feature imitation (Wang et al., CVPR 2019): the same loss only at the "near object" locations,
#               i.e. anchors whose IoU with an object box exceeds psi = 0.5 times that box's best anchor IoU. Object
#               boxes: day labels on day images, IR-teacher detections (score >= .5) on night images
#   cmp_resp    Chen et al., NeurIPS 2017 (efficient detectors by distillation): hint loss (as cmp_fitnet) + soft-label
#               loss of the box classifier on the student's proposals (teacher softmax, weighted cross entropy, background
#               weight 1.5 as in the paper, T = 1). The teacher-bounded box-regression loss needs labels and is left out.
#   cmp_mmkd    multimodal distillation for low-light pedestrians (Kruthiventi et al., ICIP 2017): the RGB student mimics
#               the features of an RGB+IR teacher (fuse_teacher_s0), as cmp_fitnet
#   st_irlabel_w       st_irlabel (score >= .5) with every pseudo label weighted by the teacher's score in the box-classification,
#                      box and mask losses of the student (day labels and background samples weigh 1). No new number.
#   fuse_teacher       RGB+IR (4-channel) Mask R-CNN on the day labels, same recipe as ir_teacher
#   st_fuselabel       st_irlabel with the labels of fuse_teacher (seed 0) on the night RGB+IR pairs, score >= .5
#   st_irlabel_band05  the ignore band on top of the score cut 0.5 of st_irlabel (labels >= .5, other detections ignored)
#   ir_teacher_r2      second round of the IR teacher: trained (from COCO, same recipe) on the day IR labels plus the night IR
#                      images with the st_irlabel pseudo labels; the teacher sees night IR before it relabels the night
#   st_irlabel_r2      st_irlabel with the labels of ir_teacher_r2 (seed 0), score >= .5; plain RGB student
#   st_irlabel_band  check: st_irlabel_t85 + an ignore band. Our diagnosis: recall limits the student, and a person the teacher
#                    missed becomes a background example for the student. So every teacher detection below TH_DAY (down to
#                    0.05, torchvision's default output floor) is neither a label nor background: anchors / proposals that
#                    would be background but overlap such a box are not sampled. "Overlap" uses the model's own background
#                    cut-offs (RPN IoU 0.3, box head IoU 0.5). No new tuned number; no night label.
#   st_irlabel_kd  st_irlabel + feature loss to the IR teacher on the real RGB/IR pairs of day AND night training images
#   st_irvote      ensemble relabeling: 3 IR teachers (seeds 0,1,2) x mirror vote (vote >= .5, as ens.py), plain RGB student
ALPHA = 4.                 # person weight of src_irkd_fg: 1 + ALPHA * IR silhouette (the alpha of model.Trainer, fixed)
# src_irkd_fg   feature loss weighted towards people: weight 1 + ALPHA * IR silhouette of the labeled people
# src_irkd_roi  distill at the people only: on the labeled boxes, the box-head features (1x1 adapter, scale free MSE)
#               and the mask probabilities (BCE) of the IR teacher, instead of whole FPN maps


class IRDay(MFNet):
    """Day images with the IR copied into the three input channels (IR teacher training and its evaluation)."""

    def __init__(self, root, names=None, split=None, train=False):
        if names is not None:
            self.root, self.train, self.sil = root, train, 'ir'
            self.names = [n for n in names if not train or len(uda.objects(root, n, load(root, n)[2])[0])]
        else:
            super().__init__(root, split, train)

    def __getitem__(self, i):
        x, t, sil, n = super().__getitem__(i)
        x = torch.cat([x[3:4].expand(3, -1, -1), x[3:4]])
        return x, t, sil, n


class RelitKeepIR(MFNet):
    """Source images, half relit to the colour of a random target night image (as uda.Source relight, no paste).
    Channels: relit RGB (what the student sees), the true IR, the unrelit RGB (for the RGB-teacher control)."""

    def __init__(self, root, names, backgrounds):
        self.root, self.train, self.sil, self.bg = root, True, 'ir', list(backgrounds)
        self.names = [n for n in names if len(uda.objects(root, n, load(root, n)[2])[0])]

    def __getitem__(self, i):
        x, t, sil, n = super().__getitem__(i)
        rgb = x[:3]
        if torch.rand(1).item() < .5:
            ref = torch.from_numpy(load(self.root, self.bg[torch.randint(len(self.bg), (1,)).item()])[0]).float().mean((0, 1)) / 255
            rgb = (rgb * (ref / rgb.mean((1, 2)).clamp(min=1e-3)).clamp(.05, 1.5)[:, None, None]).clamp(0, 1)
            n = n + '_relit'
        return torch.cat([rgb, x[3:4], x[:3]]), t, sil, n


class PseudoIR(Pseudo):
    """Night pseudo labels with the night IR in channel 3 (setting B; only the feature loss reads it)."""

    def __getitem__(self, i):
        from pycocotools import mask as mu
        n = list(self.L)[i]
        rgb, ir, _ = load(self.root, n)
        masks = np.stack([mu.decode(r) for r in self.L[n]]).astype(np.uint8)
        boxes = []
        for m in masks:
            y, x = np.where(m)
            boxes.append([x.min(), y.min(), x.max() + 1, y.max() + 1])
        boxes = np.array(boxes, np.float32)
        if torch.rand(1).item() < .5:
            rgb, ir, masks, boxes = rgb[:, ::-1], ir[:, ::-1], masks[:, :, ::-1], boxes.copy()
            boxes[:, [0, 2]] = rgb.shape[1] - boxes[:, [2, 0]]
        x = torch.from_numpy(np.concatenate([rgb, ir[:, :, None]], 2).copy()).permute(2, 0, 1).float() / 255
        x[:3] = (x[:3] * (.7 + .6 * torch.rand(1))).clamp(0, 1)
        t = dict(boxes=torch.from_numpy(boxes), labels=torch.ones(len(boxes), dtype=torch.int64), masks=torch.from_numpy(masks.copy()))
        return x, t, torch.zeros(rgb.shape[:2]), n


class KDTrainer(Trainer):
    """Detection losses on the RGB input + scale-free FPN feature matching to a frozen teacher."""

    def __init__(self, net, teacher, teacher_input, mode='fpn'):
        super().__init__(net, 3)
        self.teacher, self.tin, self.mode = [teacher], teacher_input, mode
        self.adapt = nn.ModuleList(nn.Conv2d(256, 256, 1) for _ in range(5))
        if mode == 'roi':
            self.adapt_box = nn.Linear(1024, 1024)

    def forward(self, x, targets, sil):
        net = self.net
        im, tg = net.transform([i[:3] for i in x], targets)
        feats = net.backbone(im.tensors)
        props, loss = net.rpn(im, feats, tg)
        loss.update(net.roi_heads(feats, props, im.image_sizes, tg)[1])
        T = self.teacher[0]
        with torch.no_grad():
            tf = T.backbone(T.transform([self.tin(i) for i in x])[0].tensors)
        if self.mode == 'roi':
            z, zt = net.roi_heads, T.roi_heads
            boxes, lab = [t['boxes'] for t in tg], torch.cat([t['labels'] for t in tg])
            with torch.no_grad():
                bt = zt.box_head(zt.box_roi_pool(tf, boxes, im.image_sizes)).float()
                mt = self.mask_logits(T, tf, boxes, im.image_sizes, lab).float().sigmoid()
            bs = self.adapt_box(z.box_head(z.box_roi_pool(feats, boxes, im.image_sizes))).float()
            ms = self.mask_logits(net, feats, boxes, im.image_sizes, lab).float()
            loss['loss_feat'] = W_FEAT * F.mse_loss(bs, bt) / bt.pow(2).mean().clamp(min=1e-6)
            loss['loss_kd'] = W_FEAT * F.binary_cross_entropy_with_logits(ms, mt)
            return loss
        if self.mode == 'fg':
            S = torch.zeros(len(x), 1, *im.tensors.shape[-2:], device=im.tensors.device)
            for k, (s, (h, w)) in enumerate(zip(sil, im.image_sizes)):
                S[k, 0, :h, :w] = F.interpolate(s[None, None].float(), (h, w), mode='nearest')[0, 0]
        tot = 0.
        for a, k in zip(self.adapt, feats):
            e = (a(feats[k]).float() - tf[k].float()).pow(2).mean(1, keepdim=True) / tf[k].float().pow(2).mean().clamp(min=1e-6)
            if self.mode == 'fg':
                w = 1 + ALPHA * F.adaptive_avg_pool2d(S, e.shape[-2:])
                tot = tot + (e * w).sum() / w.sum()
            else:
                tot = tot + e.mean()
        loss['loss_feat'] = W_FEAT * tot / len(feats)
        return loss


def frozen(path, key='net.'):
    net = build(3, False)
    sd = torch.load(path, weights_only=True, map_location='cpu')
    sd = {k[len(key):]: v for k, v in sd.items() if k.startswith(key)}
    net.load_state_dict(sd)
    for p in net.parameters():
        p.requires_grad = False
    return net.to(DEV).eval()


class NightIR(PseudoIR):
    """Night pseudo labels on the night IR, IR copied into the three input channels (as IRDay)."""

    def __getitem__(self, i):
        x, t, sil, n = super().__getitem__(i)
        return torch.cat([x[3:4].expand(3, -1, -1), x[3:4]]), t, sil, n


class Day4(MFNet):
    """Day images with RGB + IR (fuse_teacher)."""

    def __init__(self, root, names):
        self.root, self.train, self.sil = root, True, 'ir'
        self.names = [n for n in names if len(uda.objects(root, n, load(root, n)[2])[0])]


class PseudoW(Pseudo):
    """Pseudo plus t['weight'] = the teacher score of every pseudo label (order kept through the flip)."""

    def __init__(self, root, labels, scores):
        super().__init__(root, labels)
        self.S = scores

    def __getitem__(self, i):
        x, t, sil, n = super().__getitem__(i)
        t['weight'] = torch.tensor(self.S[n], dtype=torch.float32)
        return x, t, sil, n


class NightUnl(MFNet):
    """Night training images with RGB + IR and no label (target has 'unl' = 1)."""

    def __init__(self, root, names):
        self.root, self.train, self.sil, self.names = root, True, 'ir', list(names)

    def __getitem__(self, i):
        n = self.names[i]
        rgb, ir, _ = load(self.root, n)
        if torch.rand(1).item() < .5:
            rgb, ir = rgb[:, ::-1], ir[:, ::-1]
        x = torch.from_numpy(np.concatenate([rgb, ir[:, :, None]], 2).copy()).permute(2, 0, 1).float() / 255
        x[:3] = (x[:3] * (.7 + .6 * torch.rand(1))).clamp(0, 1)
        h, w = rgb.shape[:2]
        t = dict(boxes=torch.zeros(0, 4), labels=torch.zeros(0, dtype=torch.int64), masks=torch.zeros(0, h, w, dtype=torch.uint8),
                 unl=torch.ones(1))
        return x, t, torch.zeros(h, w), n


class CmpTrainer(nn.Module):
    """Detection losses on the labeled images of the batch; a published distillation loss on every image."""

    def __init__(self, net, teacher, tin, mode):
        super().__init__()
        self.net, self.teacher, self.tin, self.mode = net, [teacher], tin, mode
        self.adapt = nn.ModuleList(nn.Conv2d(256, 256, 1) for _ in range(5))

    def hint(self, feats, tf, masks=None):
        tot = 0.
        for j, (a, k) in enumerate(zip(self.adapt, feats)):
            e = (a(feats[k]).float() - tf[k].float()).pow(2).mean(1) / tf[k].float().pow(2).mean().clamp(min=1e-6)
            if masks is None:
                tot = tot + e.mean()
            else:
                m = masks[j]
                tot = tot + (e * m).sum() / m.sum().clamp(min=1.)
        return W_FEAT * tot / len(feats)

    def near_object(self, im, feats, boxes):
        """Wang et al. 2019 imitation mask per FPN level: [B, H, W]."""
        from torchvision.models.detection.image_list import ImageList
        fl = list(feats.values())
        anchors = self.net.rpn.anchor_generator(im, fl)
        A = self.net.rpn.anchor_generator.num_anchors_per_location()[0]
        sizes = [f.shape[-2:] for f in fl]
        out = [torch.zeros(len(boxes), *hw, device=fl[0].device) for hw in sizes]
        for b, (an, bx) in enumerate(zip(anchors, boxes)):
            if not len(bx):
                continue
            iou = box_iou(an, bx)                                  # [anchors, boxes]
            keep = (iou > .5 * iou.max(0).values.clamp(min=1e-6)).any(1)
            o = 0
            for j, (h, w) in enumerate(sizes):
                n = h * w * A
                out[j][b] = keep[o:o + n].view(h, w, A).any(-1).float()
                o += n
        return out

    def forward(self, x, targets, sil):
        from torchvision.models.detection.image_list import ImageList
        net, T = self.net, self.teacher[0]
        lab = [k for k, t in enumerate(targets) if 'unl' not in t]
        im, tg = net.transform([i[:3] for i in x], [{k: v for k, v in t.items() if k != 'unl'} for t in targets])
        feats = net.backbone(im.tensors)
        loss = {}
        if lab:
            sub = ImageList(im.tensors[lab], [im.image_sizes[k] for k in lab])
            fs = {k: v[lab] for k, v in feats.items()}
            ts = [tg[k] for k in lab]
            props, l1 = net.rpn(sub, fs, ts)
            loss.update(l1)
            loss.update(net.roi_heads(fs, props, sub.image_sizes, ts)[1])
        with torch.no_grad():
            ti = T.transform([self.tin(i) for i in x])[0]
            tf = T.backbone(ti.tensors)
        if self.mode == 'fine':
            boxes = []
            with torch.no_grad():
                tp, _ = T.rpn(ti, tf) if not T.training else (None, None)
                det = T.roi_heads(tf, tp, ti.image_sizes)[0]
            for k in range(len(x)):
                boxes.append(tg[k]['boxes'] if k in lab else det[k]['boxes'][det[k]['scores'] >= TH])
            loss['loss_feat'] = self.hint(feats, tf, self.near_object(im, feats, boxes))
            return loss
        loss['loss_feat'] = self.hint(feats, tf)
        if self.mode == 'resp':
            z, zt = net.roi_heads, T.roi_heads
            with torch.no_grad():
                was = net.rpn.training
                net.rpn.eval()
                props = [p[:256] for p in net.rpn(im, {k: v.detach() for k, v in feats.items()})[0]]
                net.rpn.train(was)
                pt = zt.box_predictor(zt.box_head(zt.box_roi_pool(tf, props, im.image_sizes)))[0].float().softmax(1)
            ls = z.box_predictor(z.box_head(z.box_roi_pool(feats, props, im.image_sizes)))[0].float().log_softmax(1)
            wc = torch.ones(ls.shape[1], device=ls.device)
            wc[0] = 1.5                                          # background weight of Chen et al.
            loss['loss_kd'] = -(pt * ls * wc).sum(1).mean()
        return loss


def rgb_visibility(rgb, masks, ring=6):
    from scipy import ndimage
    y = rgb.astype(float) @ np.array([.299, .587, .114])
    allp = np.any(masks, 0)
    out = []
    for m in masks:
        rg = ndimage.binary_dilation(m, iterations=ring) & ~allp
        out.append(abs(y[m].mean() - y[rg].mean()) if rg.any() and m.any() else 0.)
    return out


def otsu(v, bins=256):
    h, e = np.histogram(v, bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


W_STASH = {}


def _weighted_losses(z):
    """Per-sample weights in the box head: positives take the weight of their matched label, the rest weigh 1."""
    import torchvision.models.detection.roi_heads as RH
    f = z.select_training_samples

    def sel(proposals, targets):
        props, idx, labels, reg = f(proposals, targets)
        W_STASH['gt'] = [t.get('weight', torch.ones(len(t['boxes']), device=t['boxes'].device)) for t in targets]
        W_STASH['box'] = [torch.where(l > 0, g[i], torch.ones_like(g[i])) if len(g) else torch.ones(len(l), device=l.device)
                          for l, i, g in zip(labels, idx, W_STASH['gt'])]
        return props, idx, labels, reg
    z.select_training_samples = sel

    def fastrcnn_loss(class_logits, box_regression, labels, regression_targets):
        labels, reg, w = torch.cat(labels), torch.cat(regression_targets), torch.cat(W_STASH['box']).to(class_logits.dtype)
        cls = (F.cross_entropy(class_logits, labels, reduction='none') * w).mean()
        pos = torch.where(labels > 0)[0]
        box_regression = box_regression.reshape(len(labels), box_regression.size(-1) // 4, 4)
        bl = F.smooth_l1_loss(box_regression[pos, labels[pos]], reg[pos], beta=1 / 9, reduction='none').sum(1)
        return cls, (bl * w[pos]).sum() / labels.numel()

    def maskrcnn_loss(mask_logits, proposals, gt_masks, gt_labels, mask_matched_idxs):
        M = mask_logits.shape[-1]
        labels = torch.cat([g[i] for g, i in zip(gt_labels, mask_matched_idxs)])
        tgt = torch.cat([RH.project_masks_on_boxes(m, p, i, M) for m, p, i in zip(gt_masks, proposals, mask_matched_idxs)])
        if tgt.numel() == 0:
            return mask_logits.sum() * 0
        w = torch.cat([g[i] for g, i in zip(W_STASH['gt'], mask_matched_idxs)]).to(mask_logits.dtype)
        l = F.binary_cross_entropy_with_logits(mask_logits[torch.arange(len(labels), device=labels.device), labels], tgt,
                                               reduction='none').mean((1, 2))
        return (l * w).mean()
    RH.fastrcnn_loss, RH.maskrcnn_loss = fastrcnn_loss, maskrcnn_loss


@torch.no_grad()
def relabel_scored(net, root, names, ch=3, th=TH):
    """IR (ch=3, IR copied) or RGB+IR (ch=4) teacher on the night training images: masks and scores, score >= th."""
    net.eval()
    lab, sc = {}, {}
    for n in names:
        rgb, ir, _ = load(root, n)
        x = torch.from_numpy(ir)[None].float().expand(3, -1, -1) if ch == 3 else torch.from_numpy(np.concatenate([rgb, ir[:, :, None]], 2)).permute(2, 0, 1).float()
        r = net([x.div(255).to(DEV)])[0]
        keep = [(uda.rle(k), round(s, 4)) for k, s in zip((r['masks'][:, 0] > .5).cpu().numpy(), r['scores'].tolist()) if s >= th and k.sum() >= uda.MIN_AREA]
        lab[n], sc[n] = [k for k, _ in keep], [s for _, s in keep]
    return lab, sc


class PseudoBand(Pseudo):
    """Pseudo plus the boxes of the ignore band (t['ignore'], flipped with the image)."""

    def __init__(self, root, labels, ignore):
        super().__init__(root, labels)
        self.I = ignore

    def __getitem__(self, i):
        x, t, sil, n = super().__getitem__(i)
        g = np.array(self.I.get(n, []), np.float32).reshape(-1, 4)
        if len(g) and not np.array_equal(t['masks'][0].numpy(), mu.decode(self.L[n][0])):   # Pseudo flipped the image
            g = g.copy(); g[:, [0, 2]] = x.shape[-1] - g[:, [2, 0]]
        t['ignore'] = torch.from_numpy(g)
        return x, t, sil, n


def _band_rpn(rpn):
    f = rpn.assign_targets_to_anchors

    def g(anchors, targets):
        labels, matched = f(anchors, targets)
        for l, a, t in zip(labels, anchors, targets):
            ig = t.get('ignore')
            if ig is not None and ig.numel():
                near = box_iou(ig.to(a.dtype), a).max(0).values >= rpn.proposal_matcher.low_threshold
                l[(l == 0) & near] = -1.
        return labels, matched
    rpn.assign_targets_to_anchors = g


def _band_roi(z):
    f = z.assign_targets_to_proposals

    def g(proposals, gt_boxes, gt_labels):
        idx, labels = f(proposals, gt_boxes, gt_labels)
        for l, p, ig in zip(labels, proposals, z.band_ignore):
            if ig.numel():
                near = box_iou(ig.to(p.dtype), p).max(0).values >= z.proposal_matcher.low_threshold
                l[(l == 0) & near] = -1
        return idx, labels
    z.assign_targets_to_proposals = g


class BandTrainer(Trainer):
    """Trainer whose RPN and box head do not use the ignore-band regions as background."""

    def __init__(self, net):
        super().__init__(net, 3)
        _band_rpn(net.rpn); _band_roi(net.roi_heads)

    def forward(self, x, targets, sil):
        net = self.net
        ign = [t.pop('ignore', torch.zeros(0, 4, device=x[0].device)) for t in targets]
        im, tg = net.transform([i[:3] for i in x], targets)
        for t, g, i, (h, w) in zip(tg, ign, x, im.image_sizes):
            t['ignore'] = g.float() * torch.tensor([w / i.shape[-1], h / i.shape[-2]] * 2, device=g.device)
        net.roi_heads.band_ignore = [t['ignore'] for t in tg]
        feats = net.backbone(im.tensors)
        props, loss = net.rpn(im, feats, tg)
        loss.update(net.roi_heads(feats, props, im.image_sizes, tg)[1])
        return loss


@torch.no_grad()
def relabel_band(net, root, names, th=TH_DAY, ir=True):
    """IR teacher on night IR: masks with score >= th become labels; every other detection box is the ignore band."""
    net.eval()
    lab, ign = {}, {}
    for n in names:
        x = torch.from_numpy(load(root, n)[1])[None].float().expand(3, -1, -1).div(255).to(DEV)
        r = net([x])[0]
        L, I = [], []
        for k, s, b in zip((r['masks'][:, 0] > .5).cpu().numpy(), r['scores'].tolist(), r['boxes'].tolist()):
            if s >= th and k.sum() >= uda.MIN_AREA:
                L.append(uda.rle(k))
            else:
                I.append([round(v, 1) for v in b])
        lab[n], ign[n] = L, I
    return lab, ign


@torch.no_grad()
def relabel(net, root, names, ir=False, th=TH):
    net.eval()
    out = {}
    for n in names:
        im = load(root, n)
        x = (torch.from_numpy(im[1])[None].float().expand(3, -1, -1) if ir else torch.from_numpy(im[0]).permute(2, 0, 1).float()).div(255).to(DEV)
        r = net([x])[0]
        out[n] = [uda.rle(k) for k, s in zip((r['masks'][:, 0] > .5).cpu().numpy(), r['scores'].tolist())
                  if s >= th and k.sum() >= uda.MIN_AREA]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--exp', required=True, choices=EXPS)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--bs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=.0025)
    ap.add_argument('--out', default='runs_uda')
    a = ap.parse_args()
    d = os.path.join(a.out, '%s_s%d' % (a.exp, a.seed))
    if os.path.exists(d + '/result.json'):
        raise SystemExit('done already: ' + d)
    os.makedirs(d, exist_ok=True)
    if DEV == 'cuda':
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('TMR_MEM', .15)))
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    tr_names = read_split(a.data, 'train')
    src, tgt = tod(tr_names, 'D'), tod(tr_names, 'N')
    n_src = len(Source(a.data, src))
    info = {}
    if a.exp.startswith('cmp_'):
        if a.exp == 'cmp_mmkd':
            T = build(4, False)
            sd = torch.load(os.path.join(a.out, 'fuse_teacher_s0/trainer.pth'), weights_only=True, map_location='cpu')
            T.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith('net.')})
            T, tin = T.eval(), (lambda i: i)
        else:
            T, tin = frozen(os.path.join(a.out, 'ir_teacher_s0/trainer.pth')), (lambda i: i[3:4].expand(3, -1, -1))
        for p in T.parameters():
            p.requires_grad_(False)
        tr = CmpTrainer(build(3), T.to(DEV).eval(), tin, a.exp[4:]).to(DEV)
        train(tr, torch.utils.data.ConcatDataset([Source(a.data, src), NightUnl(a.data, tgt)]), a, d, n_src)
        res = evaluate(tr.net, a.data, d)
        json.dump(res, open(d + '/result.json', 'w'), indent=1)
        print({k: round(v, 2) for k, v in res['test'].items() if k.count('_') == 1})
        return
    if a.exp == 'fuse_teacher':
        tr = Trainer(build(4), 4).to(DEV)
        train(tr, Day4(a.data, src), a, d, n_src)
        torch.save(tr.state_dict(), d + '/trainer.pth')
        res = {}
        for sp in ('val', 'test'):                 # the RGB+IR model on RGB+IR test images (diagnostic)
            e = MFNet(a.data, sp)
            res[sp] = score(coco_gt(e), predict(tr.net, e, 4), e.names)
        json.dump(res, open(d + '/result.json', 'w'), indent=1)
        print({k: round(v, 2) for k, v in res['test'].items() if k.count('_') == 1})
        return
    if a.exp in ('ir_teacher', 'ir_teacher_r2'):
        tr = Trainer(build(3), 3).to(DEV)
        ds = IRDay(a.data, src, train=True)
        if a.exp == 'ir_teacher_r2':
            ds = torch.utils.data.ConcatDataset([ds, NightIR(a.data, json.load(open(os.path.join(a.out, 'pseudo_st_irlabel.json'))))])
        train(tr, ds, a, d, n_src)
        torch.save(tr.state_dict(), d + '/trainer.pth')
        res = {}
        for sp in ('val', 'test'):                 # IR model on IR test images (diagnostic: is IR light-independent?)
            e = IRDay(a.data, split=sp)
            res[sp] = score(coco_gt(e), predict(tr.net, e, 3), e.names)
        json.dump(res, open(d + '/result.json', 'w'), indent=1)
        print({k: round(v, 2) for k, v in res['test'].items() if k.count('_') == 1})
        return
    if a.exp.startswith('src_'):
        if a.exp.startswith('src_irkd'):
            T, tin = frozen(os.path.join(a.out, 'ir_teacher_s0/trainer.pth')), lambda i: i[3:4].expand(3, -1, -1)
        else:
            T, tin = frozen(os.path.join(a.out, 'src_rgb_s%d/trainer.pth' % a.seed)), lambda i: i[4:7]
        tr = KDTrainer(build(3), T, tin, a.exp.split('_')[2] if a.exp.count('_') == 2 else 'fpn').to(DEV)
        train(tr, RelitKeepIR(a.data, src, tgt), a, d, n_src)
        torch.save(tr.state_dict(), d + '/trainer.pth')
    else:
        if a.exp == 'st_irvote':
            p = os.path.join(a.out, 'pseudo_st_irvote.json')
            if not os.path.exists(p):
                import ens
                nets = [frozen(os.path.join(a.out, 'ir_teacher_s%d/trainer.pth' % s)) for s in (0, 1, 2)]
                voters = [(m, f) for m in nets for f in (False, True)]
                L = {}
                for n in tgt:
                    x = torch.from_numpy(load(a.data, n)[1])[None].float().expand(3, -1, -1).div(255).to(DEV)
                    dets = []
                    for v, (m, f) in enumerate(voters):
                        mm, sc = ens.detect(m, x, f)
                        dets += [(v, mm[k].half(), sc[k]) for k in range(len(sc)) if sc[k] >= .1]
                    keep = ens.vote(dets, len(voters), {v: 'ir' for v in range(len(voters))}, False)
                    L[n] = [uda.rle(k.cpu().numpy()) for k in keep if int(k.sum()) >= uda.MIN_AREA]
                json.dump(L, open(p, 'w'))
            labels = json.load(open(p))
        elif a.exp in ('st_irlabel_band', 'st_irlabel_band05'):
            p = os.path.join(a.out, 'pseudo_%s.json' % a.exp)
            if not os.path.exists(p):
                json.dump(dict(zip(('labels', 'ignore'), relabel_band(frozen(os.path.join(a.out, 'ir_teacher_s0/trainer.pth')), a.data, tgt,
                                                                   th=TH_DAY if a.exp == 'st_irlabel_band' else TH))), open(p, 'w'))
            q = json.load(open(p))
            labels, ignore = q['labels'], q['ignore']
        elif a.exp in ('st_irlabel_w', 'st_fuselabel'):
            fuse = a.exp == 'st_fuselabel'
            p = os.path.join(a.out, 'pseudo_%s.json' % a.exp)
            if not os.path.exists(p):
                if fuse:
                    T4 = build(4, False)
                    sd = torch.load(os.path.join(a.out, 'fuse_teacher_s0/trainer.pth'), weights_only=True, map_location='cpu')
                    T4.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith('net.')})
                    net = T4.to(DEV).eval()
                else:
                    net = frozen(os.path.join(a.out, 'ir_teacher_s0/trainer.pth'))
                json.dump(dict(zip(('labels', 'scores'), relabel_scored(net, a.data, tgt, 4 if fuse else 3))), open(p, 'w'))
                del net
            q = json.load(open(p))
            labels, scores = q['labels'], q['scores']
        elif a.exp == 'st_irlabel_r2':
            p = os.path.join(a.out, 'pseudo_st_irlabel_r2.json')
            if not os.path.exists(p):
                json.dump(relabel(frozen(os.path.join(a.out, 'ir_teacher_r2_s0/trainer.pth')), a.data, tgt, ir=True), open(p, 'w'))
            labels = json.load(open(p))
        elif a.exp == 'st_irlabel_t85':
            p = os.path.join(a.out, 'pseudo_st_irlabel_t85.json')
            if not os.path.exists(p):
                json.dump(relabel(frozen(os.path.join(a.out, 'ir_teacher_s0/trainer.pth')), a.data, tgt, ir=True, th=TH_DAY), open(p, 'w'))
            labels = json.load(open(p))
        elif a.exp in ('st_irlabel', 'st_irunion', 'st_irlabel_kd', 'st_irlabel_vis'):
            p = os.path.join(a.out, 'pseudo_st_irlabel.json')          # one IR teacher, the same labels for all seeds
            if not os.path.exists(p):
                json.dump(relabel(frozen(os.path.join(a.out, 'ir_teacher_s0/trainer.pth')), a.data, tgt, ir=True), open(p, 'w'))
            labels = json.load(open(p))
            if a.exp == 'st_irunion':
                from pycocotools import mask as mu
                rgbl = json.load(open(os.path.join(a.out, 'st_single_s%d/pseudo.json' % a.seed)))
                for n in tgt:
                    have = labels.get(n, [])
                    add = [r for r in rgbl.get(n, []) if not have or mu.iou([r], have, [0] * len(have)).max() < .5]
                    labels[n] = have + add
        else:
            s1 = 'src_' + a.exp[3:]
            t1 = frozen(os.path.join(a.out, '%s_s%d/trainer.pth' % (s1, a.seed)))
            labels = relabel(t1, a.data, tgt)
            del t1
        json.dump(labels, open(d + '/pseudo.json', 'w'))
        info = pseudo_quality(a.data, labels)
        print('pseudo labels', info, flush=True)
        if a.exp == 'st_irlabel_kd':
            tr = KDTrainer(build(3), frozen(os.path.join(a.out, 'ir_teacher_s0/trainer.pth')), lambda i: i[3:4].expand(3, -1, -1)).to(DEV)
            ds = torch.utils.data.ConcatDataset([Source(a.data, src), PseudoIR(a.data, labels)])
        elif a.exp == 'st_irlabel_vis':
            V = {n: rgb_visibility(load(a.data, n)[0], np.stack([mu.decode(x).astype(bool) for x in L])) for n, L in labels.items() if L}
            cut = otsu(np.concatenate([np.array(v) for v in V.values()]))
            keep, ignore = {}, {}
            for n, L in labels.items():
                keep[n] = [x for x, v in zip(L, V.get(n, [])) if v >= cut]
                ignore[n] = [mu.toBbox(x).tolist() for x, v in zip(L, V.get(n, [])) if v < cut]
                ignore[n] = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in ignore[n]]
            info.update(visibility_cut=cut, kept=sum(map(len, keep.values())), ignored=sum(map(len, ignore.values())))
            print('visibility', {k: info[k] for k in ('visibility_cut', 'kept', 'ignored')}, flush=True)
            labels = {n: L for n, L in keep.items() if L or ignore[n]}
            tr = BandTrainer(build(3)).to(DEV)
            ds = torch.utils.data.ConcatDataset([Source(a.data, src), PseudoBand(a.data, labels, ignore)])
        elif a.exp == 'st_irlabel_w':
            tr = Trainer(build(3), 3).to(DEV)
            _weighted_losses(tr.net.roi_heads)
            ds = torch.utils.data.ConcatDataset([Source(a.data, src), PseudoW(a.data, labels, scores)])
        elif a.exp in ('st_irlabel_band', 'st_irlabel_band05'):
            info['ignore_boxes'] = sum(len(ignore.get(n, [])) for n in labels if labels[n])
            tr = BandTrainer(build(3)).to(DEV)
            ds = torch.utils.data.ConcatDataset([Source(a.data, src), PseudoBand(a.data, labels, ignore)])
        else:
            tr = Trainer(build(3), 3).to(DEV)
            ds = torch.utils.data.ConcatDataset([Source(a.data, src), Pseudo(a.data, labels)])
        train(tr, ds, a, d, n_src)
    res = evaluate(tr.net, a.data, d)
    res['pseudo'] = info
    json.dump(res, open(d + '/result.json', 'w'), indent=1)
    print({k: round(v, 2) for k, v in res['test'].items() if k.count('_') == 1})


if __name__ == '__main__':
    main()
