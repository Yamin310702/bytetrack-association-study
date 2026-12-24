"""The same residual rule with much smaller heads and a frozen YOLO encoder."""
import config as c
import torch
from torch import nn


def pool_visual(visual):
    assert visual.shape[1] == 1728
    return visual.reshape(-1, 3, 64, 3, 3).mean((-1, -2)).flatten(1)


class SmallResidual(c.LargeResidual):
    def __init__(self, kind='context_only', mean=None, std=None):
        assert kind in c.ARMS
        super().__init__(mean, std)
        self.kind = kind
        self.visual_norm = nn.LayerNorm(192) if kind == 'compact_visual' else nn.Identity()
        width = 210 if kind == 'compact_visual' else 18
        self.residual_head = nn.Sequential(nn.Linear(width, 32), nn.ReLU(),
                                          nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        self.detector.requires_grad_(False)

    def from_visual(self, visual, context):
        normalized = ((context - self.context_mean) / self.context_std).clamp(-10, 10)
        if self.kind == 'compact_visual':
            assert visual.shape[1] == 192
            inputs = torch.cat((self.visual_norm(visual), normalized), 1)
        else:
            inputs = normalized
        return .25 * torch.tanh(self.residual_head(inputs))

    def correction(self, old_p3, current_p3, old_boxes, kf_boxes, context, previous_indices=None):
        if self.kind == 'context_only':
            return self.from_visual(None, context)
        raw = super().visual_features(old_p3, current_p3, old_boxes, kf_boxes, context, previous_indices)
        return self.from_visual(pool_visual(raw), context)


def save_head(path, model, epoch, seed):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith('detector.')}
    torch.save(dict(state_dict=state, kind=model.kind, epoch=epoch, seed=seed,
                    frozen_detector_sha256=c.digest(c.WARM)), path)


def load_head(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['frozen_detector_sha256'] == c.digest(c.WARM)
    model = SmallResidual(saved['kind'])
    expected = {k for k in model.state_dict() if not k.startswith('detector.')}
    assert set(saved['state_dict']) == expected, 'Incomplete or unexpected residual head state'
    missing, unexpected = model.load_state_dict(saved['state_dict'], strict=False)
    assert not unexpected and all(k.startswith('detector.') for k in missing)
    # PyTorch may synthesize missing BN num_batches_tracked buffers; therefore
    # missing-key names need not equal every frozen-encoder state key.
    return model, saved
