"""Mask R-CNN (ResNet-50-FPN, torchvision) with training-only parts. At test time the student is a plain Mask R-CNN."""
import os
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import FrozenBatchNorm2d, roi_align

COCO = os.environ.get('TMR_COCO', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'weights', 'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth'))


def freeze_bn(m):
    """Batches are small, so the COCO batch-norm statistics stay fixed, as in the torchvision COCO recipe (eps 0)."""
    for n, c in m.named_children():
        if isinstance(c, nn.BatchNorm2d):
            f = FrozenBatchNorm2d(c.num_features, eps=0.)
            f.load_state_dict({k: v for k, v in c.state_dict().items() if k != 'num_batches_tracked'})
            setattr(m, n, f)
        else:
            freeze_bn(c)


def silhouette_head():
    return nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 1, 1))


class ThermalPriorPool(nn.Module):
    """Mask RoI features plus the predicted IR silhouette of the same RoI (one extra channel).
    The silhouette is predicted from RGB, so the network still needs only RGB at test time.
    It is detached: the silhouette head learns only from IR, the mask head learns to use it."""

    def __init__(self, pool, sil_head):
        super().__init__()
        self.pool, self.sil_head = pool, [sil_head]           # in a list: the head is owned by the network

    def forward(self, features, boxes, image_shapes):
        x = self.pool(features, boxes, image_shapes)
        s = self.sil_head[0](features['0']).sigmoid().detach()
        s = roi_align(s.to(x.dtype), boxes, x.shape[-2:], spatial_scale=.25, sampling_ratio=2)
        return torch.cat([x, s], 1)


def build(channels=3, pretrained=True, prior=False):
    m = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, trainable_backbone_layers=5, min_size=640, max_size=960)
    if pretrained:
        m.load_state_dict(torch.load(COCO, map_location='cpu', weights_only=True))
    freeze_bn(m.backbone)
    z = m.roi_heads                               # two classes: background and person, taken from the COCO heads
    box, msk = z.box_predictor, z.mask_predictor
    z.box_predictor = FastRCNNPredictor(box.cls_score.in_features, 2)
    z.mask_predictor = MaskRCNNPredictor(msk.conv5_mask.in_channels, 256, 2)
    for new, old in ((z.box_predictor.cls_score, box.cls_score), (z.box_predictor.bbox_pred, box.bbox_pred),
                     (z.mask_predictor.conv5_mask, msk.conv5_mask), (z.mask_predictor.mask_fcn_logits, msk.mask_fcn_logits)):
        for p, q in zip(new.parameters(), old.parameters()):
            p.data.copy_(q.data[:len(p)])
    if prior:                                     # thermal-prior mask head
        m.sil_head = silhouette_head()
        z.mask_roi_pool = ThermalPriorPool(z.mask_roi_pool, m.sil_head)
        old = z.mask_head[0][0]
        new = nn.Conv2d(257, old.out_channels, 3, padding=old.padding, dilation=old.dilation, bias=old.bias is not None)
        new.weight.data.zero_()
        new.weight.data[:, :256] = old.weight.data             # starts as the COCO head; the prior channel starts at 0
        if old.bias is not None:
            new.bias.data = old.bias.data.clone()
        z.mask_head[0][0] = new
    if channels == 4:                             # RGB+IR teacher: the new IR filter starts as the mean of the RGB filters
        old, new = m.backbone.body.conv1, nn.Conv2d(4, 64, 7, 2, 3, bias=False)
        new.weight.data = torch.cat([old.weight.data, old.weight.data.mean(1, keepdim=True)], 1)
        m.backbone.body.conv1 = new
        m.transform.image_mean = m.transform.image_mean + [.45]
        m.transform.image_std = m.transform.image_std + [.225]
    return m


def gain_normalize(m, ref, cap=10.):
    """Per-image colour gain normalization: before the usual mean/std normalization, every image is scaled per channel
    so that its mean RGB equals ref (the mean RGB of the labeled source images). Gain capped at cap (fixed, not tuned).
    Applied inside the model transform, so training, relabeling and testing all see it. Uses no label."""
    t, orig = m.transform, m.transform.normalize
    ref = torch.tensor(ref, dtype=torch.float32)

    def norm(image):
        g = (ref.to(image) / image[:3].mean((1, 2)).clamp(min=1e-3)).clamp(max=cap)
        return orig(torch.cat([(image[:3] * g[:, None, None]).clamp(0, 1), image[3:]]))
    t.normalize = norm
    m.gain_ref = ref
    return m


def inputs(x, channels):
    return [i[:channels] for i in x]


class Trainer(nn.Module):
    """w_sil: predict the silhouette from FPN level P2. w_kd: copy the masks of the teacher, weighted by the silhouette.
    w_feat: FitNets, every pixel of every FPN level counts the same."""

    def __init__(self, net, channels=3, teacher=None, w_sil=0., w_kd=0., w_feat=0., alpha=4.):
        super().__init__()
        self.net, self.ch, self.w_sil, self.w_kd, self.w_feat, self.alpha = net, channels, w_sil, w_kd, w_feat, alpha
        self.teacher = [teacher]                  # in a list, so that it is not a trained submodule
        if w_sil:
            self.sil_head = getattr(net, 'sil_head', None) or silhouette_head()
        if w_feat:
            self.adapt = nn.ModuleList(nn.Conv2d(256, 256, 1) for _ in range(5))

    def mask_logits(self, net, feats, boxes, sizes, labels):
        z = net.roi_heads
        out = z.mask_predictor(z.mask_head(z.mask_roi_pool(feats, boxes, sizes)))
        return out[torch.arange(len(labels), device=labels.device), labels]

    def forward(self, x, targets, sil):
        net = self.net
        im, tg = net.transform(inputs(x, self.ch), targets)
        for t in tg:                              # soft pseudo masks travel as uint8 0..255 through the resize
            if 'soft' in t:
                t['masks'] = t.pop('soft').new_tensor(0) + t['masks'].float() / 255
        feats = net.backbone(im.tensors)
        props, loss = net.rpn(im, feats, tg)
        loss.update(net.roi_heads(feats, props, im.image_sizes, tg)[1])
        if not (self.w_sil or self.w_kd or self.w_feat):
            return loss
        S = torch.zeros(len(x), 1, *im.tensors.shape[-2:], device=im.tensors.device)
        valid = torch.zeros_like(S)
        for k, (s, (h, w)) in enumerate(zip(sil, im.image_sizes)):
            S[k, 0, :h, :w] = F.interpolate(s[None, None], (h, w), mode='nearest')[0, 0]
            valid[k, 0, :h, :w] = 1
        if self.w_sil:
            p = F.interpolate(self.sil_head(feats['0']), S.shape[-2:], mode='bilinear').float()
            bce = (F.binary_cross_entropy_with_logits(p, S, reduction='none') * valid).sum() / valid.sum()
            q = p.sigmoid() * valid
            dice = 1 - (2 * (q * S).sum((1, 2, 3)) + 1) / (q.sum((1, 2, 3)) + S.sum((1, 2, 3)) + 1)
            loss['loss_sil'] = self.w_sil * (bce + dice.mean())
        if self.w_kd or self.w_feat:
            T = self.teacher[0]
            with torch.no_grad():
                tf = T.backbone(T.transform(inputs(x, 4))[0].tensors)
            if self.w_feat:
                loss['loss_feat'] = self.w_feat * sum(
                    F.mse_loss(a(feats[k]), tf[k]) for a, k in zip(self.adapt, feats)) / len(feats)
            if self.w_kd:                         # ground-truth boxes, the same for teacher and student
                boxes, lab = [t['boxes'] for t in tg], torch.cat([t['labels'] for t in tg])
                with torch.no_grad():
                    pt = self.mask_logits(T, tf, boxes, im.image_sizes, lab).float().sigmoid()
                ps = self.mask_logits(net, feats, boxes, im.image_sizes, lab).float()
                w = 1 + self.alpha * roi_align(S, boxes, ps.shape[-2:], aligned=True)[:, 0]
                loss['loss_kd'] = self.w_kd * (F.binary_cross_entropy_with_logits(ps, pt, reduction='none') * w).sum() / w.sum()
        return loss
