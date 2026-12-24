"""Shared YOLOv8 features + our differentiable two-frame motion head.

Ultralytics supplies the pretrained detector and detection loss. The ROI sampler,
motion head and joint training wiring below are custom project code.
Kalman filtering, NMS and Hungarian matching are outside this training graph.
"""
from pathlib import Path
from types import SimpleNamespace
import os
import sys

HERE = Path(__file__).resolve().parent
DETECTOR = HERE.parent / 'modular_bytetrack/yolov8n_study'
sys.path.insert(0, str(DETECTOR / 'deps'))
os.environ.setdefault('YOLO_CONFIG_DIR', '/private/tmp/bytetrack_yolo_config')
os.environ['YOLO_AUTOINSTALL'] = 'false'

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT


def sample_regions(feature, image_indices, xyxy, size=3):
    """Bilinear samples at bin centres; xyxy is normalized to padded input.

    Explicit grid_sample, not an assertion of equivalence to torchvision ROIAlign.
    Zeros outside the image; coordinates need not be clipped.
    """
    t = (torch.arange(size, device=feature.device, dtype=feature.dtype) + .5) / size
    gy, gx = torch.meshgrid(t, t, indexing='ij')
    local = torch.stack((gx, gy), -1)[None]
    grid = xyxy[:, None, None, :2] + local * (xyxy[:, None, None, 2:] - xyxy[:, None, None, :2])
    return F.grid_sample(feature[image_indices], grid * 2 - 1,
                         align_corners=False, padding_mode='zeros').flatten(1)


class SharedMotionModel(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.detector = YOLO(str(weights or DETECTOR / 'weights/yolov8n.pt')).model.float()
        # A loaded inference checkpoint has frozen parameters: explicitly enable them.
        self.detector.requires_grad_(True)
        self.detector.model[-1].dfl.requires_grad_(False)  # fixed DFL integral weights
        args = dict(DEFAULT_CFG_DICT)
        args.update(self.detector.args)
        self.detector.args = SimpleNamespace(**args)
        self.features = None
        self.detector.model[-1].register_forward_pre_hook(self._capture)
        channels = self.detector.model[-1].cv2[0][0].conv.in_channels
        self.motion_head = nn.Sequential(
            nn.Linear(channels * 3 * 3 * 3 + 5, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))

    def _capture(self, module, inputs):
        # Detect may mutate its input list. Preserve tensor references in a tuple.
        self.features = tuple(inputs[0])

    def train(self, mode=True):
        super().train(mode)
        # Tiny paired batches: preserve pretrained BatchNorm statistics.
        for module in self.detector.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, images, previous_boxes, dt_seconds):
        """One pair of images [previous,current]; N tracks from previous frame.

        No current GT box or current identity enters the forward arguments.
        A 2x search region around the previous box is used in BOTH images.
        Prediction is displacement / previous box size, not identity probability.
        """
        assert images.shape[0] == 2
        raw_detection = self.detector(images)
        p3 = self.features[0]  # stride-8 neck feature map, shared with Detect
        displacement = self.motion_from_p3(p3[:1], p3[1:], previous_boxes, dt_seconds)
        velocity = displacement / dt_seconds[:, None]  # previous-box sizes / second
        return dict(detection=raw_detection, displacement=displacement, velocity=velocity)

    def motion_from_p3(self, previous_p3, current_p3, previous_boxes, dt_seconds,
                       previous_indices=None):
        """Same head at inference, using cached past maps; no GT or new YOLO pass.

        Previous indices select each track's last-observation frame, allowing
        different elapsed gaps. Current_p3 contains just the current frame.
        """
        wh = (previous_boxes[:, 2:] - previous_boxes[:, :2]).clamp_min(1e-6)
        center = (previous_boxes[:, 2:] + previous_boxes[:, :2]) / 2
        region = torch.cat((center - wh, center + wh), 1)  # 2x previous box
        idx = torch.zeros(len(previous_boxes), dtype=torch.long, device=previous_boxes.device)
        old = sample_regions(previous_p3, idx if previous_indices is None else previous_indices, region)
        new = sample_regions(current_p3, idx, region)
        geometry = torch.cat((center, wh, dt_seconds[:, None]), 1)
        displacement = self.motion_head(torch.cat((old, new, new - old, geometry), 1))
        return displacement

    def losses(self, batch, output, motion_weight=1.):
        det, components = self.detector.loss(batch, preds=output['detection'])
        # Ultralytics loss is multiplied by image count. Use per-image total here.
        detection = det.sum() / batch['img'].shape[0]
        motion = F.smooth_l1_loss(output['displacement'], batch['target_displacement'])
        return detection + motion_weight * motion, detection, motion, components

    def parameter_groups(self):
        layers = list(self.detector.model)
        return dict(backbone=list(nn.Sequential(*layers[:10]).parameters()),
                    neck=list(nn.Sequential(*layers[10:-1]).parameters()),
                    detection_head=list(layers[-1].parameters()),
                    motion_head=list(self.motion_head.parameters()))
