"""NAFNet (Chen et al., "Simple Baselines for Image Restoration", ECCV 2022) for inference: dbis-NAFNet and dbisf-NAFNet.

Architecture and weights by the authors: https://github.com/megvii-research/NAFNet, MIT License,
Copyright (c) 2022 megvii-model. This package is a re-implementation in plain PyTorch.

dbis-NAFNet (tlc="exact") gives the outputs of the authors' NAFNetLocal (basicsr/models/archs/NAFNet_arch.py and
local_arch.py, the configuration of their GoPro results) with the weights written by `python -m dbis.convert`, which
folds every affine step into the convolution after it:
  * the scale and shift of the two LayerNorms of a block go into conv1 and conv4,
  * the residual scales beta and gamma go into conv3 and conv5.
TLC (test-time local statistics, Chu et al., ECCV 2022): the channel attention averages over a fixed window, 1.5 times
the training crop at that scale, instead of over the whole image. The window sizes follow from the training crop, so
the dry run of the authors' code at construction is not needed.

dbisf-NAFNet (tlc="fast") averages that window on a map pooled into r x r cells, runs the attention's 1x1 conv there and
upsamples bilinearly. Both steps are linear and the upsampling weights sum to 1, so moving the conv before the
upsampling changes nothing; the cell pooling is the only approximation (see DBIS.md for its cost in dB).
tlc=None is the plain NAFNet (global channel attention).

The dbisf models of 01.12 (dbisf-NAFNet, dbisf-NAFNet32, dbisf-NAFNet32plain, dbisf-NAFNet64plain; dbisf=True) add
float16 autocast as the default of restore() (their quality was measured so), a float32 rerun of any frame whose
float16 output is not finite (outside GoPro some activations leave the float16 range), and inductor freezing when
compiled. The plain ones run their blocks on channels-last token maps (layout="nhwc": 1x1 convs as matrix products,
normalisation statistics in float32, cudnn's depthwise conv on the NCHW view of the same memory), which is faster for
them; with the fast TLC the NCHW layout is faster. Weights: store qc48 (per output channel std / 48), as
dbisf-NAFNet-64, except dbisf-NAFNet32: float16 weights and fast-TLC cells of at most 2x2 (tlc_cell=2), because
NAFNet-32 with TLC is unstable on some MiORe frames (qc48 rounding or 8x8 cells cost 0.12-0.14 dB there).

Leaderboard variants (registry.json): dbis-NAFNet / dbis-NAFNet32 (TLC, widths 64 / 32), dbis-NAFNet64plain /
dbis-NAFNet32plain (global attention), the REDS-trained width64 (dbis-NAFNet-REDSjpeg, dbis-NAFNet64plain-REDSjpeg),
and dbis-DCPT-NAFNet: the plain NAFNet-64 trained by DCPT (Hu et al., "Universal Image Restoration Pre-training via
Degradation Classification", ICLR 2025, https://github.com/MILab-PKU/dcpt @ edd4c7a, checkpoint dcpt_nafnet_5d.pth,
key params_ema). The DCPT repository states NO license; its weights carry no stated terms of use.
DCPT is run with pad="replicate" (the benchmark replicate-pads its NAFNetBaseline to 16).

dbis-NAFNet64plain-UniMotionDeblur / dbis-NAFNet-UniMotionDeblur: NAFNet-64 trained on the unified UniMotionDeblur set
(GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur-J, RealBlur-R) by Mao et al., "DeepRFTv3: Deep Residual Fourier
Convolution for Unified Image Deblurring" (arXiv 2610.12941).
Weights: https://huggingface.co/XintianMao1997/UniMotionDeblur
(revision b45deabc5c3494cf7ee33b0d2abc71a819831797, ckpts/NAFNet64/uniMotionDeblur.pth, key params_ema; decoders named
decoder{i}, as DCPT's), Apache-2.0 as the model card states. Code: https://github.com/INVOKERer/DeepRFTv3 (commit
65cbda27500ebcb5349dd61e84a13be91cff0a49, basicsr/archs/nafnet_arch.py, no license stated in that repository).
NAFNet64plain = the fork's NAFNetBaseline (tlc=None), NAFNet = its registered NAFNet (TLC, train_size 256: tlc="exact"),
both replicate-padded to 16 as the benchmark (pad="replicate").

Layout (the same for every method of dbis):
  net.py        the full network: NAFNet (restore()), fold() (the authors' checkpoint -> the state dict of NAFNet)
  encoder.py    NAFNetEncoder: intro, the four encoder stages and the middle blocks (features at 1, 1/2, 1/4, 1/8,
                1/16 of the frame size), which dbis.load_encoder() loads alone
  blocks/       nafblock.py: the NAFBlock (also on token maps), its normalisation and the TLC window mean
"""
from .encoder import NAFNetEncoder
from .net import NAFNet, fold

ENCODER = "NAFNetEncoder"        # dbis.load_encoder: the encoder class and the prefix of its weights in the state dict
ENCODER_PREFIX = ""
__all__ = ["NAFNet", "NAFNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
