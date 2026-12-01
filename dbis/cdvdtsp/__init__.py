"""CDVD-TSP and CDVD-TSPNL for inference: dbis-CDVD-TSP, dbis-CDVD-TSP-DVD (CDVD-TSP architecture), dbis-CDVD-TSPNL,
dbis-CDVD-TSPNL-BSD1, dbis-CDVD-TSPNL-DVD (CDVD-TSPNL architecture).

Credits and licenses
  CDVD-TSP    Jinshan Pan, Haoran Bai, Jinhui Tang, "Cascaded Deep Video Deblurring Using Temporal Sharpness Prior",
              CVPR 2020. https://github.com/csbhr/CDVD-TSP (commit b80f609). MIT License, Copyright (c) 2020 Haoran Bai.
              Architecture, inference procedure (code/inference.py) and the weights CDVD_TSP_GOPRO.pt,
              CDVD_TSP_DVD_Paper.pt are theirs. Its PWC-Net (model/flow_pwc.py) is sniklaus/pytorch-pwc (GPL-3.0 in that
              repository; here as shipped inside the MIT-licensed CDVD-TSP code), after Sun et al., CVPR 2018.
  CDVD-TSPNL  Jinshan Pan, Boming Xu, Haoran Bai, Jinhui Tang, Ming-Hsuan Yang, "Cascaded Deep Video Deblurring Using
              Temporal Sharpness Prior and Non-local Spatial-Temporal Similarity", TPAMI 2023.
              https://github.com/xuboming8/CDVD-TSPNL (commit f975d45). MIT License, Copyright (c) 2022 hippopmonkey
              (a BasicSR fork, BasicSR: Apache-2.0). Weights GOPRO.pth, BSD.pth, DVD.pth (experiments/pretrained_models).
This package is a re-implementation in plain PyTorch.

What differs from the authors' code
  * CDVD-TSP's PWC-Net cost volume is a CuPy kernel there; here plain PyTorch (blocks/correlation.py) with the kernel's
    order of roundings (32 strided partial sums with fused multiply-adds, emulated in float64, then summed in order).
  * Warps use grid_sample(align_corners=True), the PyTorch 0.4.1 behaviour both codes were written for (the benchmark
    adapter patches CDVD-TSP the same way; CDVD-TSPNL passes it explicitly).
  * CDVD-TSP's Sobel-gradient warp in Flow_PWC.forward is dropped: its result is never used.
  * restore() of CDVD-TSP also restores the first and last two frames of a clip, with the authors' --border windows;
    the benchmark ran without --border and scored only the other frames.
Benchmark preset: fp16 autocast for both (adapters' fp16 check within 0.05 dB). CDVD-TSP: 5-frame windows, centre
frame, whole frames (H, W multiples of 4). CDVD-TSPNL: 10-frame clips without overlap, the last one end-aligned, whole
frames padded to 16.

Layout
  net.py        CDVDTSP, CDVDTSPNL (restore()), fold()
  encoder.py    CDVDTSPEncoder (PWC-Net + the reconstruction U-Net), CDVDTSPNLEncoder (SpyNet, extractor, attention)
  blocks/       correlation.py, pwcnet.py, unet.py (RECONS_VIDEO, SRN), resblock.py, spynet.py, attention.py,
                propagation.py
"""
from .encoder import CDVDTSPEncoder, CDVDTSPNLEncoder
from .net import CDVDTSP, CDVDTSPNL, fold

ENCODER = "CDVDTSPEncoder"          # dbis.load_encoder: the encoder class and the prefix of its weights
ENCODER_PREFIX = ""
ENCODERS = {"CDVDTSP": "CDVDTSPEncoder", "CDVDTSPNL": "CDVDTSPNLEncoder"}
__all__ = ["CDVDTSP", "CDVDTSPNL", "CDVDTSPEncoder", "CDVDTSPNLEncoder", "fold", "ENCODER", "ENCODER_PREFIX",
           "ENCODERS"]
