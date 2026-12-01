"""RT-VDBLR (Son, Lee, Cho, Lee, "Real-Time Video Deblurring via Lightweight Motion Compensation", Pacific Graphics
2022 / Computer Graphics Forum) for inference: dbis-RealTime_VDBLR (GoPro), dbis-RealTime_VDBLR-DVD,
dbis-RealTime_VDBLR-REDS, all the authors' MTU2 network (2 multi-task units, 1.04 M parameters, fp32).

Credits and licenses
  RealTime_VDBLR  https://github.com/codeslake/RealTime_VDBLR (commit 908c340), GNU Affero General Public License v3.0
                  (AGPL-3.0) as the repository states it. Architecture (models/archs/MTU.py, models/utils.py FM/warp,
                  configs/config_MTU2.py), inference procedure (eval.py) and the weights (MTU2_GoPro/_DVD/_REDS.pytorch)
                  are theirs. The correlation layer is FlowNet2's (NVIDIA, Apache-2.0), here rewritten in PyTorch.
  This package is a derivative of AGPL-3.0 code and is under AGPL-3.0 too (copyleft, network use counts as
  distribution).
This package is a re-implementation in plain PyTorch (no compiled correlation_cuda).

Inference as the authors' eval.py: frame j from the blurry frames j-2 .. j+2 (clamped at the clip ends, so two
future frames) and the previous output clamped to [0, 1]; the motion features and the last unit's features of the
previous frame are the recurrent state (started at the first frame).

Layout: net.py (RTVDBLR, fold), encoder.py (RTVDBLREncoder: input convs and the units' hourglasses),
blocks/hourglass.py (HG), blocks/motion.py (correlation, flow by argmax, warp).
"""
from .encoder import RTVDBLREncoder
from .net import RTVDBLR, fold

ENCODER = "RTVDBLREncoder"
ENCODER_PREFIX = ""
__all__ = ["RTVDBLR", "RTVDBLREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
