"""TUR (Wu, Jiang, Wang, Jiang, Liu, "Debiased All-in-one Image Restoration with Task Uncertainty Regularization",
AAAI 2025) on the TransWeather architecture: dbis-TUR-TransWeather.

TUR is a training strategy; the network is TransWeather (Valanarasu, Yasarla, Patel, "TransWeather: Transformer-based
Restoration of Images Degraded by Adverse Weather Conditions", CVPR 2022).
  * TUR code: https://github.com/Aitical/TUR (commit 18b495b34bae849ea3583c33c38469ce78f90ba6). The repository states
    no license. The released weights (https://huggingface.co/GWu/TUR) are under CC BY 4.0 (model card).
  * TransWeather architecture: https://github.com/jeya-maria-jose/TransWeather (commit
    54c4e69180502e0386ee6186a4318d6d61e0bf8d), MIT License, Copyright (c) 2021 Jeya Maria Jose.
This package is a re-implementation in plain PyTorch (no timm, no mmcv) of transweather_model.py / base_networks.py.
Not used and left out: Tenc.mini_patch_embed4 and convtail.conv_output (defined by the authors, never used in forward,
absent from the checkpoint) and TUR's uncertainty head var_conv (training only), dropped by fold().
Input in [0, 1] (TUR trains TransWeather in the BasicSR [0, 1] pipeline), output the tanh of the authors.

Layout: net.py (TURTransWeather, Tdec, fold), encoder.py (TURTransWeatherEncoder: Tenc, features at 1/4..1/32),
blocks/transformer.py (patch embedding, attentions, Mix-FFN, blocks), blocks/convtail.py (the conv tail).
"""
from .encoder import TURTransWeatherEncoder
from .net import TURTransWeather, fold

ENCODER = "TURTransWeatherEncoder"
ENCODER_PREFIX = ""
__all__ = ["TURTransWeather", "TURTransWeatherEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
