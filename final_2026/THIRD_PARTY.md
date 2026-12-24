# References and third-party components

- ByteTrack algorithm and official comparison source: Yifu Zhang et al., ECCV2022; https://arxiv.org/abs/2110.06864 ; https://github.com/FoundationVision/ByteTrack ; pinned commit d1bf0191adff59bc8fcfeaa0b33d3d1642552a99. Existing MIT notice is retained.
- Ultralytics YOLOv8/YOLOv8n: https://docs.ultralytics.com/models/yolov8/ ; https://github.com/ultralytics/ultralytics . Runtime ultralytics8.4.220. The pretrained detector and upstream architecture are not the student's original network architecture. See upstream licensing for this dependency; it is not relicensed by this folder.
- OSNet: Kaiyang Zhou et al., ICCV2019; https://github.com/KaiyangZhou/deep-person-reid . Original vendor copyright/implementation retained; MIT notice in third_party_notices/OSNet-MIT.txt. Frozen MSMT17 x0.25 checkpoint, not trained here.
- TrackEval/HOTA: https://github.com/JonathonLuiten/TrackEval ; Jonathon Luiten et al., IJCV2021. Portable native evaluator includes attributed vendor source. Follow its upstream license, not an assumed blanket license for the project.
- MOT17 data/annotations: https://motchallenge.net/data/MOT17/ . No full images or GT are redistributed in this source addition. MOT imagery is not covered by the ByteTrack code license.
- SORT/Deep SORT: https://arxiv.org/abs/1602.00763 ; https://arxiv.org/abs/1703.07402 . Referenced tracking paradigms; the project is not an exact full implementation of either paper.
- PyTorch: https://pytorch.org/ ; numerical-accuracy and CUDA documentation inform exact-equivalence/resource measurements.

Upstream copyright and license notices remain applicable to the corresponding components. No new blanket license is assigned to all sources in this archive.
