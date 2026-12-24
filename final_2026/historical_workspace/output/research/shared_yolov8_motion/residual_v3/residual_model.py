"""A bounded correction around KF, with a zero-initialized residual output."""
import settings as s
from model import SharedMotionModel, sample_regions
import torch
from torch import nn
from torch.nn import functional as F


class ResidualModel(SharedMotionModel):
    def __init__(self, mean=None, std=None):
        super().__init__()
        warm = torch.load(s.WARM, map_location='cpu', weights_only=False)
        self.load_state_dict(warm['state_dict'], strict=True)
        del self.motion_head
        self.visual_norm = nn.LayerNorm(1728)
        self.residual_head = nn.Sequential(nn.Linear(1746, 128), nn.ReLU(),
                                          nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        self.register_buffer('context_mean', torch.zeros(18) if mean is None else torch.as_tensor(mean).float())
        self.register_buffer('context_std', torch.ones(18) if std is None else torch.as_tensor(std).float())

    def visual_features(self, old_p3, current_p3, old_boxes, kf_boxes, context, previous_indices=None):
        wh = old_boxes[:, 2:] - old_boxes[:, :2]
        center = (old_boxes[:, :2] + old_boxes[:, 2:]) / 2
        old_region = torch.cat((center - wh, center + wh), 1)
        predicted_center = (kf_boxes[:, :2] + kf_boxes[:, 2:]) / 2
        expansion = 1 + context[:, 8:10].clamp(0, 1)
        region = torch.cat((predicted_center - wh * expansion, predicted_center + wh * expansion), 1)
        idx = torch.zeros(len(old_boxes), dtype=torch.long, device=old_boxes.device)
        old = sample_regions(old_p3, idx if previous_indices is None else previous_indices, old_region)
        new = sample_regions(current_p3, idx, region)
        return torch.cat((old, new, new - old), 1)

    def from_visual(self, visual, context):
        context = ((context - self.context_mean) / self.context_std).clamp(-10, 10)
        features = torch.cat((self.visual_norm(visual), context), 1)
        return .25 * torch.tanh(self.residual_head(features))

    def correction(self, old_p3, current_p3, old_boxes, kf_boxes, context, previous_indices=None):
        visual = self.visual_features(old_p3, current_p3, old_boxes, kf_boxes, context, previous_indices)
        return self.from_visual(visual, context)

    def forward(self, batch):
        raw = self.detector(batch['img'])
        p3 = self.features[0]
        delta = self.correction(p3[:1], p3[1:], batch['previous_boxes'], batch['kf_boxes'], batch['context'])
        return dict(detection=raw, delta=delta)

    @staticmethod
    def residual_loss(delta, target):
        return F.smooth_l1_loss(delta, target, beta=.1) + .01 * delta.square().mean()

    def objective(self, batch, result):
        det, _ = self.detector.loss(batch, preds=result['detection'])
        det = det.sum() / len(batch['img'])
        loss = self.residual_loss(result['delta'], batch['target'])
        return det + 10 * loss, det, loss

    def head_parameters(self):
        return list(self.visual_norm.parameters()) + list(self.residual_head.parameters())
