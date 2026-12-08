# dbis and dbisf

Methods of the benchmark re-implemented in this repository, in the package `dbis/`.

- **dbis-*method*** is our code and weight file for the authors' network: plain PyTorch in one folder per method,
  every folder with the same layout (below), no training framework, weights as safetensors. It gives the same outputs as the authors' code: the largest
  difference of an output value is about 1e-5 and the mean PSNR on the test set is equal to the fourth decimal.
- **dbisf-*method*** is our fast and light version of it. Its mean PSNR is at most 0.05 dB below the authors' code on
  every test set of the benchmark; the tables below give every set.

## Models

| Model | Weights | Load | Per 720p frame | GoPro PSNR, dB |
|---|---:|---:|---:|---:|
| NAFNet-64, authors' code (TLC on) | 272 MB `.pth` | 3.06 s | 34.9 ms | 33.7103 |
| **dbis-NAFNet-64** | 271 MB `.safetensors` | 0.70 s | 33.5 ms | 33.7103 |
| **dbisf-NAFNet-64** | 66 MB `.wpk` | 0.77 s | 26.6 ms | 33.7041 (−0.006) |
| BSSTNet, authors' code (BSST + RAFT) | 209 MB, two `.pth` | 3.50 s | 25.6 s | 35.9662 |
| **dbis-BSSTNet** | 175 MB `.safetensors` | 1.66 s | 30.6 s | 35.9662 |
| **dbisf-BSSTNet** | 42 MB `.wpk` | 1.71 s | 4.6 s | 35.9425 (−0.024) |
| DSTNet+ L, authors' code | 56 MB `.pth` | 2.78 s | 3.01 s | 35.7078 |
| **dbis-DSTNetPlus-L** | 56 MB `.safetensors` | 0.54 s | 3.45 s | 35.7078 |
| **dbisf-DSTNetPlus-L** | 16 MB `.wpk` | 0.60 s | 0.58 s | 35.6999 (−0.008) |
| Turtle, authors' code (tiles 320, overlap 192) | 237 MB `.pth` | 0.69 s | 761 ms | 34.5598 |
| **dbis-Turtle** | 236 MB `.safetensors` | 0.75 s | 724 ms | 34.5598 |
| **dbisf-Turtle** | 68 MB `.wpk` | 0.83 s | 199 ms | 34.5316 (−0.028) |

Load: a fresh Python process, from CUDA ready to the network with its weights on the GPU (importing torch and starting
CUDA take another 2.3 s for every model). Time: the benchmark's latency harness on one A100, 1280x720, batch 1, the
three versions of a method on the same node. NAFNet: fp16 autocast, `torch.compile` max-autotune, CUDA graphs. BSSTNet:
as in the leaderboard, a window for every output frame (dbisf: 24 frames, the others 48), and each version in its
fastest mode that runs: the authors' code with fp16 autocast and `torch.compile` (20 minutes of compilation), dbis fp16
eager (`torch.compile` fails on it), dbisf fp16 with its heavy blocks compiled one by one (`net.compile_blocks()`; the
whole forward does not compile). Without compilation the three take 34.9, 30.6 and 6.6 s. DSTNet+ L: as in the
leaderboard, a 27-frame window for every output frame; the authors' code and dbis in float32 (the authors' CuPy kernel
has no float16), dbisf in float16 with its propagation blocks compiled (0.87 s without). Turtle: one frame per step
with the history carried, as the authors' tiled inference; the authors' code and dbis with fp16 autocast,
`torch.compile` max-autotune and CUDA graphs (13 minutes of compilation; in float32 without it 4.80 and 4.78 s), dbisf
with fp16 autocast and `torch.compile` in its default mode (max-autotune of the whole forward does not compile within
30 minutes; 0.41 s without compilation). PSNR: all 1111 GoPro test frames, 8-bit outputs. Every number is in
[`results/dbis/NAFNet-64.json`](results/dbis/NAFNet-64.json), [`results/dbis/BSSTNet.json`](results/dbis/BSSTNet.json),
[`results/dbis/DSTNetPlus-L.json`](results/dbis/DSTNetPlus-L.json) and [`results/dbis/Turtle.json`](results/dbis/Turtle.json).

**Anatomy.** The site's section 05 draws every network block by block: the scale each block works at, its
parameters and its FLOPs per 1280x720 frame, with a share matrix to compare networks. The numbers are
[`results/dbis/anatomy.json`](results/dbis/anatomy.json), made by `python tools/anatomy.py` (PyTorch's FLOP counter on
the meta device; BSSTNet on real GoPro frames, since its sparse attention picks its tokens by the blur).

<!-- ports:begin -->

### Every ported method (01.12)

383 more models of 99 methods, ported from their authors' code by the mass port of 28.11 to 01.12 (271 dbis, 112 dbisf), every one with the same `dbis.load(name)` and `net.restore(frames)`. Status of a dbis model: the equality check of its port against the authors' code on GoPro GOPR0384_11_00 (exact: largest difference of an output value 1e-4 or less and the same PSNR to 0.0005 dB; close: within 1e-2 and 0.01 dB, from float16 or a replaced CUDA kernel, exact in float32). Status of a dbisf model: done (within 0.05 dB of the authors on every set of its leaderboard row, latency measured) or partial (a number is missing). GoPro PSNR: the leaderboard row of the authors' code, which dbis reproduces; for dbisf the row plus its measured difference (in brackets). Per 720p frame: the latency harness of the benchmark on one A100, batch 1. Every number and its source: [`results/dbis/ports.json`](results/dbis/ports.json).

Terms: 81 models are for non-commercial use only and 86 come from repositories that state no license (the authors keep all rights; shared for research and evaluation). The column Terms marks both; each model's folder on Hugging Face has its `LICENSE.md`.

| Model | Method | Trained on | Size | GoPro PSNR, dB | Per 720p frame | Status | Terms |
|---|---|---|---:|---:|---:|---|---|
| [`dbis-AdaIR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-AdaIR) | AdaIR (ICLR 2025) | mix (all-in-one 5D: denoise, dehaze, derain, GoPro deblur, low light) | 115 MB | 28.1216 | – | exact | MIT |
| [`dbis-AdaRevD-B`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-AdaRevD-B) | AdaRevD (CVPR 2024) | GoPro | 610 MB | 33.4447 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-AdaRevD-Btiled`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-AdaRevD-Btiled) | AdaRevD (CVPR 2024) | GoPro | 610 MB | 34.5014 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-RevD-S`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-RevD-S) | AdaRevD (CVPR 2024) | GoPro | 433 MB | 33.3449 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-AdaRevD-B`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-AdaRevD-B) | AdaRevD (CVPR 2024) | GoPro | 148 MB | 33.4369 (−0.008) | 167.4 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-AdaRevD-Btiled`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-AdaRevD-Btiled) | AdaRevD (CVPR 2024) | GoPro | 148 MB | 34.4935 (−0.008) | 414.0 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-RevD-S`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-RevD-S) | AdaRevD (CVPR 2024) | GoPro | 105 MB | 33.3428 (−0.002) | 133.2 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-ALGNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ALGNet) | ALGNet (ACM MM 2024) | GoPro (authors' GoPro file; the benchmark notes say its training data are not GoPro-only, see fix2311/default_rows.md) | 133 MB | 32.8873 | 5.30 s | close | Apache-2.0 |
| [`dbis-ALGNet-RealBlur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ALGNet-RealBlur) | ALGNet (ACM MM 2024) | RealBlur (J or R not stated by the authors) | 133 MB | 25.2296 | 5.30 s | close | Apache-2.0 |
| [`dbis-ALGNetTLC`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ALGNetTLC) | ALGNet (ACM MM 2024) | GoPro (authors' GoPro file; the benchmark notes say its training data are not GoPro-only, see fix2311/default_rows.md) | 133 MB | 33.4942 | 5.31 s | close | Apache-2.0 |
| [`dbis-ALGNetTLC-RealBlur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ALGNetTLC-RealBlur) | ALGNet (ACM MM 2024) | RealBlur (J or R not stated by the authors) | 133 MB | 25.6684 | 5.30 s | close | Apache-2.0 |
| [`dbisf-ALGNet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-ALGNet) | ALGNet (ACM MM 2024) | GoPro (authors' GoPro file; the benchmark notes say its training data are not GoPro-only, see fix2311/default_rows.md) | 35 MB | 32.8874 (+0.000) | 86.0 ms | done | Apache-2.0 |
| [`dbisf-ALGNetTLC`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-ALGNetTLC) | ALGNet (ACM MM 2024) | GoPro (authors' GoPro file; the benchmark notes say its training data are not GoPro-only, see fix2311/default_rows.md) | 35 MB | 33.4933 (−0.001) | 90.1 ms | done | Apache-2.0 |
| [`dbis-BaryIR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-BaryIR) | BaryIR (TPAMI 2026) | mix | 214 MB | 29.4847 | – | exact | MIT |
| [`dbis-BasicVSRPlusPlus`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-BasicVSRPlusPlus) | BasicVSR++ (CVPR 2022) | GoPro | 39 MB | 34.0376 | 889.8 ms | exact | Apache-2.0 |
| [`dbis-BasicVSRPlusPlus-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-BasicVSRPlusPlus-DVD) | BasicVSR++ (CVPR 2022) | DVD | 39 MB | 31.3408 | 889.8 ms | exact | Apache-2.0 |
| [`dbisf-BasicVSRPlusPlus`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-BasicVSRPlusPlus) | BasicVSR++ (CVPR 2022) | GoPro | 9 MB | 34.0288 (−0.009) | 247.5 ms | done | Apache-2.0 |
| [`dbis-BioIR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-BioIR) | BioIR (NeurIPS 2025) | mix | 63 MB | 29.6069 | – | exact | MIT |
| [`dbis-BioIR-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-BioIR-UniMotionDeblur) | BioIR (UniMotionDeblur unified training) (NeurIPS 2025 (architecture); arXiv 2026 (UniMotionDeblur weights)) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur-J, RealBlur-R (unified UniMotionDeblur training set) | 63 MB | 33.1081 | – | exact | Apache-2.0 |
| [`dbis-CATF-BSD1`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-CATF-BSD1) | CATF (Sensors 2026) | BSD 1ms-8ms | 90 MB | 25.7737 | – | exact | **no license stated** |
| [`dbis-CATF-BSD3`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-CATF-BSD3) | CATF (Sensors 2026) | BSD 3ms-24ms | 90 MB | 26.6018 | – | exact | **no license stated** |
| [`dbis-CATF-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-CATF-DVD) | CATF (Sensors 2026) | DVD | 90 MB | 31.3929 | – | exact | **no license stated** |
| [`dbis-CDVD-TSP`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-CDVD-TSP) | CDVD-TSP (CVPR 2020) | GoPro | 65 MB | 31.6083 | – | close | MIT |
| [`dbis-CDVD-TSP-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-CDVD-TSP-DVD) | CDVD-TSP (CVPR 2020) | DVD | 65 MB | 29.7349 | – | close | MIT |
| [`dbisf-CDVD-TSP`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-CDVD-TSP) | CDVD-TSP (CVPR 2020) | GoPro | 18 MB | 31.5990 (−0.009) | 47.4 ms | done | MIT |
| [`dbis-CDVD-TSPNL`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-CDVD-TSPNL) | CDVD-TSPNL (TPAMI 2023) | GoPro | 22 MB | 32.9332 | – | close | MIT |
| [`dbis-CDVD-TSPNL-BSD1`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-CDVD-TSPNL-BSD1) | CDVD-TSPNL (TPAMI 2023) | BSD 1ms8ms | 22 MB | 26.0391 | – | close | MIT |
| [`dbis-CDVD-TSPNL-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-CDVD-TSPNL-DVD) | CDVD-TSPNL (TPAMI 2023) | DVD | 22 MB | 30.9662 | – | close | MIT |
| [`dbisf-CDVD-TSPNL`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-CDVD-TSPNL) | CDVD-TSPNL (TPAMI 2023) | GoPro | 6 MB | 32.9310 (−0.002) | 620.7 ms | done | MIT |
| [`dbis-ChaIR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ChaIR) | ChaIR (Knowledge-Based Systems 2023) | GoPro | 60 MB | 33.2527 | 54.9 ms | exact | MIT |
| [`dbisf-ChaIR`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-ChaIR) | ChaIR (Knowledge-Based Systems 2023) | GoPro | 16 MB | 33.2475 (−0.005) | 47.4 ms | done | MIT |
| [`dbisf-Concertormer`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-Concertormer) | Concertormer (ICCV 2025) | GoPro | 59 MB | 34.0725 (+0.002) | 334.8 ms | done | MIT |
| [`dbisf-Concertormer-TLC`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-Concertormer-TLC) | Concertormer (ICCV 2025) | GoPro | 59 MB | 34.4150 (+0.001) | 363.9 ms | done | MIT |
| [`dbisf-Concertormer-lite`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-Concertormer-lite) | Concertormer-lite (ICCV 2025) | GoPro | 34 MB | 33.8562 (−0.000) | 180.1 ms | done | MIT |
| [`dbisf-Concertormer-lite-TLC`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-Concertormer-lite-TLC) | Concertormer-lite (ICCV 2025) | GoPro | 34 MB | 34.1788 (−0.000) | 195.2 ms | done | MIT |
| [`dbis-ConvIR-L`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ConvIR-L) | ConvIR-L (IEEE TPAMI 2024) | GoPro | 59 MB | 33.2165 | 45.3 ms | exact | MIT |
| [`dbis-ConvIR-L-RSBlur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ConvIR-L-RSBlur) | ConvIR-L (IEEE TPAMI 2024) | RSBlur | 59 MB | 27.8099 | 45.3 ms | exact | MIT |
| [`dbisf-ConvIR-L`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-ConvIR-L) | ConvIR-L (IEEE TPAMI 2024) | GoPro | 17 MB | 33.2164 (−0.000) | 39.1 ms | done | MIT |
| [`dbis-DA-CLIP`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DA-CLIP) | DA-CLIP (IR-SDE ConditionalUNet, universal 10-degradation model) (ICLR 2024) | mix | 927 MB | 26.6835 | – | exact | MIT |
| [`dbis-DA-RCOT`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DA-RCOT) | DA-RCOT (IEEE TPAMI 2025) | mix | 209 MB | 29.0759 | – | exact | MIT |
| [`dbis-DATPRL-IR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DATPRL-IR) | DATPRL-IR (ICLR 2026) | mix | 170 MB | 29.7124 | – | exact | MIT |
| [`dbis-DBGAN`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DBGAN) | DBGAN (CVPR 2020) | learned-reblur | 46 MB | 31.1812 | – | exact | **no license stated** |
| [`dbis-DBN-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DBN-DVD) | DBN (CVPR 2017) | DVD | 61 MB | 28.3191 | – | exact | MIT |
| [`dbis-DCPT-NAFNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DCPT-NAFNet) | DCPT (NAFNet backbone) (ICLR 2025) | 5-task all-in-one mix (incl. GoPro) | 271 MB | 29.2198 | – | exact | **no license stated** |
| [`dbis-DCPT-Restormer`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DCPT-Restormer) | DCPT (Restormer) (ICLR 2025) | mix (all-in-one, 5 degradations) | 104 MB | 28.9474 | 154.1 ms | exact | **no license stated** |
| [`dbis-DeblurDiNAT-L`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeblurDiNAT-L) | DeblurDiNAT (arXiv 2024) | GoPro | 65 MB | 33.6259 | – | exact | MIT |
| [`dbisf-DeblurDiNAT-L`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeblurDiNAT-L) | DeblurDiNAT (arXiv 2024) | GoPro | 17 MB | 33.6200 (−0.006) | 143.1 ms | done | MIT |
| [`dbis-DeblurGANv2-Inception`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeblurGANv2-Inception) | DeblurGAN-v2 (ICCV 2019) | GoPro+DVD+NFS (mix) | 144 MB | 29.2134 | 7.9 ms | exact | BSD-3-Clause |
| [`dbis-DeblurGANv2-MobileNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeblurGANv2-MobileNet) | DeblurGAN-v2 (ICCV 2019) | GoPro+DVD+NFS (mix) | 9 MB | 23.6314 | 2.1 ms | exact | BSD-3-Clause |
| [`dbis-DeblurGANv2-MobileNet_bnfix`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeblurGANv2-MobileNet_bnfix) | DeblurGAN-v2 (ICCV 2019) | GoPro+DVD+NFS (mix) | 9 MB | – | 2.4 ms | exact | BSD-3-Clause |
| [`dbisf-DeblurGANv2-Inception`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeblurGANv2-Inception) | DeblurGAN-v2 (ICCV 2019) | GoPro+DVD+NFS (mix) | 37 MB | 29.2191 (+0.006) | 6.6 ms | done | BSD-3-Clause |
| [`dbisf-DeblurGANv2-MobileNet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeblurGANv2-MobileNet) | DeblurGAN-v2 (ICCV 2019) | GoPro+DVD+NFS (mix) | 4 MB | 23.6470 (+0.016) | 1.8 ms | done | BSD-3-Clause |
| [`dbisf-DeblurGANv2-MobileNet_bnfix`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeblurGANv2-MobileNet_bnfix) | DeblurGAN-v2 (ICCV 2019) | GoPro+DVD+NFS (mix) | 4 MB | 26.8499 (+0.000) | 2.1 ms | done | BSD-3-Clause |
| [`dbis-DeepDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepDeblur) | DeepDeblur (CVPR 2017) | GoPro | 47 MB | 27.8325 | 54.1 ms | exact | MIT |
| [`dbis-DeepDeblur-GoProREDS`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepDeblur-GoProREDS) | DeepDeblur (CVPR 2017) | GoPro+REDS (REDS, GoPro-pretrained) | 47 MB | 25.9790 | – | exact | MIT |
| [`dbis-DeepDeblur-REDS`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepDeblur-REDS) | DeepDeblur (CVPR 2017) | REDS | 47 MB | 25.9503 | – | exact | MIT |
| [`dbisf-DeepDeblur`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeepDeblur) | DeepDeblur (CVPR 2017) | GoPro | 13 MB | 27.8342 (+0.002) | 51.4 ms | done | MIT |
| [`dbisf-DeepDeblur-GoProREDS`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeepDeblur-GoProREDS) | DeepDeblur (CVPR 2017) | GoPro+REDS (REDS, GoPro-pretrained) | 13 MB | 25.9794 (+0.000) | 51.6 ms | done | MIT |
| [`dbis-DeepRFT`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFT) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro | 38 MB | 31.9135 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-DeepRFT-S`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFT-S) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro | 20 MB | 31.3617 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-DeepRFT-Swin`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFT-Swin) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro | 20 MB | 32.3021 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-DeepRFTPlus`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFTPlus) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro | 92 MB | 32.4475 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-DeepRFTPlus-GoProRealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFTPlus-GoProRealBlurJ) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro+RealBlur-J | 92 MB | 30.1220 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-DeepRFTPlus-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFTPlus-RealBlurJ) | DeepRFT (arXiv 2111.11745v1, 2021) | RealBlur-J | 92 MB | 24.6103 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-DeepRFTPlus-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFTPlus-RealBlurR) | DeepRFT (arXiv 2111.11745v1, 2021) | RealBlur-R | 92 MB | 25.8555 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-DeepRFTPluswin`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFTPluswin) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro | 92 MB | 33.2261 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-DeepRFTPluswin-GoProRealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFTPluswin-GoProRealBlurJ) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro+RealBlur-J | 92 MB | 31.4761 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-DeepRFTPluswin-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFTPluswin-RealBlurJ) | DeepRFT (arXiv 2111.11745v1, 2021) | RealBlur-J | 92 MB | 25.0459 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-DeepRFTPluswin-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFTPluswin-RealBlurR) | DeepRFT (arXiv 2111.11745v1, 2021) | RealBlur-R | 92 MB | 26.4751 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-DeepRFTwin`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFTwin) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro | 38 MB | 32.8169 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-DeepRFT`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeepRFT) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro | 10 MB | 31.9141 (+0.001) | 65.9 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-DeepRFT-S`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeepRFT-S) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro | 5 MB | 31.3569 (−0.005) | 34.5 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-DeepRFT-Swin`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeepRFT-Swin) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro | 5 MB | 32.2989 (−0.003) | 39.7 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-DeepRFTPlus`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeepRFTPlus) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro | 24 MB | 32.4459 (−0.002) | 160.0 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-DeepRFTPlus-GoProRealBlurJ`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeepRFTPlus-GoProRealBlurJ) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro+RealBlur-J | 24 MB | 30.1190 (−0.003) | 159.9 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-DeepRFTPluswin`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeepRFTPluswin) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro | 24 MB | 33.2249 (−0.001) | 185.1 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-DeepRFTPluswin-GoProRealBlurJ`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeepRFTPluswin-GoProRealBlurJ) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro+RealBlur-J | 24 MB | 31.4718 (−0.004) | 185.0 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-DeepRFTwin`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DeepRFTwin) | DeepRFT (arXiv 2111.11745v1, 2021) | GoPro | 10 MB | 32.8159 (−0.001) | 76.2 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-DeepRFT-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeepRFT-UniMotionDeblur) | DeepRFT (UniMotionDeblur unified training) (arXiv 2111.11745 (architecture); arXiv 2026 (UniMotionDeblur weights)) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur-J, RealBlur-R (unified UniMotionDeblur training set) | 38 MB | 30.4958 | – | exact | Apache-2.0 |
| [`dbis-DeMoE-AIOBlur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeMoE-AIOBlur) | DeMoE (arXiv 2025 (2508.06228)) | AIOBlur | 80 MB | 30.0600 | – | exact | **non-commercial**: CC BY-NC-SA 4.0, non-commercial |
| [`dbis-DeMoE-synthGM-AIOBlur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DeMoE-synthGM-AIOBlur) | DeMoE (arXiv 2025 (2508.06228)) | AIOBlur | 80 MB | 30.0600 | – | exact | **non-commercial**: CC BY-NC-SA 4.0, non-commercial |
| [`dbis-DFPIR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DFPIR) | DFPIR (CVPR 2025) | mix | 124 MB | 28.7958 | – | exact | **no license stated** |
| [`dbis-DGUNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DGUNet) | DGUNet (CVPR 2022) | GoPro | 69 MB | 32.7076 | – | exact | **no license stated** |
| [`dbisf-DGUNet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DGUNet) | DGUNet (CVPR 2022) | GoPro | 17 MB | 32.7051 (−0.002) | 187.1 ms | done | **no license stated** |
| [`dbis-DGUNet-plus`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DGUNet-plus) | DGUNet+ (CVPR 2022) | GoPro | 278 MB | 33.1731 | – | exact | **no license stated** |
| [`dbisf-DGUNet-plus`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DGUNet-plus) | DGUNet+ (CVPR 2022) | GoPro | 71 MB | 33.1711 (−0.002) | 242.4 ms | done | **no license stated** |
| [`dbis-DiffIR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DiffIR) | DiffIR (ICCV 2023) | GoPro | 108 MB | 33.3093 | – | exact | Apache-2.0 |
| [`dbisf-DiffIR`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DiffIR) | DiffIR (ICCV 2023) | GoPro | 27 MB | 33.3039 (−0.005) | 79.9 ms | done | Apache-2.0 |
| [`dbis-DiffUIR-L`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DiffUIR-L) | DiffUIR (CVPR 2024) | mix | 145 MB | 27.6895 | – | exact | MIT |
| [`dbis-DMPHN-1-2-4`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DMPHN-1-2-4) | DMPHN (CVPR 2019) | GoPro | 22 MB | 30.2058 | 16.9 ms | exact | **no license stated** |
| [`dbisf-DMPHN-1-2-4`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DMPHN-1-2-4) | DMPHN (CVPR 2019) | GoPro | 6 MB | 30.2030 (−0.003) | 13.4 ms | done | **no license stated** |
| [`dbis-DSTNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DSTNet) | DSTNet (CVPR 2023) | GoPro | 30 MB | – | – | exact | MIT |
| [`dbis-DSTNet-BSD1`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DSTNet-BSD1) | DSTNet (CVPR 2023) | BSD 1ms8ms | 30 MB | – | – | exact | MIT |
| [`dbis-DSTNet-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DSTNet-DVD) | DSTNet (CVPR 2023) | DVD | 30 MB | – | – | exact | MIT |
| [`dbisf-DSTNet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DSTNet) | DSTNet (CVPR 2023) | GoPro | 7 MB | – | – | partial | MIT |
| [`dbis-DSTNetPlus-base`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DSTNetPlus-base) | DSTNet+ base (TPAMI 2025) | GoPro | 16 MB | – | – | exact | Apache-2.0 |
| [`dbis-DSTNetPlus-base-BSD2`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DSTNetPlus-base-BSD2) | DSTNet+ base (TPAMI 2025) | BSD 2ms16ms | 16 MB | – | – | exact | Apache-2.0 |
| [`dbis-DSTNetPlus-base-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DSTNetPlus-base-DVD) | DSTNet+ base (TPAMI 2025) | DVD | 16 MB | – | – | exact | Apache-2.0 |
| [`dbisf-DSTNetPlus-base`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DSTNetPlus-base) | DSTNet+ base (TPAMI 2025) | GoPro | 4 MB | – | – | partial | Apache-2.0 |
| [`dbis-DSTNetPlus-L-BSD2`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DSTNetPlus-L-BSD2) | DSTNet+ L (TPAMI 2025) | BSD 2ms16ms | 56 MB | – | – | exact | Apache-2.0 |
| [`dbis-DSTNetPlus-L-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DSTNetPlus-L-DVD) | DSTNet+ L (TPAMI 2025) | DVD | 56 MB | – | – | exact | Apache-2.0 |
| [`dbis-EAMamba`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-EAMamba) | EAMamba (ICCV 2025) | GoPro | 101 MB | 33.5754 | – | exact | **no license stated** |
| [`dbisf-EAMamba`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-EAMamba) | EAMamba (ICCV 2025) | GoPro | 29 MB | 33.5735 (−0.002) | 166.9 ms | done | **no license stated** |
| [`dbis-EDVR-REDS`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-EDVR-REDS) | EDVR-L (deblur) (CVPR Workshops 2019) | REDS | 94 MB | 26.7964 | – | exact | Apache-2.0 |
| [`dbis-ESTRNN-BSD2`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ESTRNN-BSD2) | ESTRNN (IJCV 2023) | BSD 2ms16ms | 10 MB | 25.8016 | 8.5 ms | exact | MIT |
| [`dbis-ESTRNN-GoPro`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ESTRNN-GoPro) | ESTRNN (ECCV 2020) | GoPro | 10 MB | 30.8977 | 8.5 ms | exact | MIT |
| [`dbis-ESTRNN-REDS-ours`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ESTRNN-REDS-ours) | ESTRNN (ECCV 2020) | REDS | 10 MB | – | 8.5 ms | exact | MIT |
| [`dbisf-ESTRNN-GoPro`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-ESTRNN-GoPro) | ESTRNN (ECCV 2020) | GoPro | 2 MB | 30.8845 (−0.013) | 6.0 ms | done | MIT |
| [`dbis-EVSSM`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-EVSSM) | EVSSM (CVPR 2025) | GoPro | 69 MB | 34.5099 | – | close | MIT |
| [`dbis-EVSSM-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-EVSSM-RealBlurJ) | EVSSM (CVPR 2025) | RealBlur-J | 69 MB | 24.1844 | – | close | MIT |
| [`dbis-EVSSM-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-EVSSM-RealBlurR) | EVSSM (CVPR 2025) | RealBlur-R | 69 MB | 24.3062 | – | close | MIT |
| [`dbis-EVSSM-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-EVSSM-UniMotionDeblur) | EVSSM (CVPR 2025) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur | 69 MB | 33.2449 | – | exact | Apache-2.0 |
| [`dbisf-EVSSM`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-EVSSM) | EVSSM (CVPR 2025) | GoPro | 29 MB | 34.5095 (−0.000) | 302.2 ms | done | MIT |
| [`dbis-FNAFNet-32`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-FNAFNet-32) | F-NAFNet (AAAI 2023) | GoPro | 71 MB | 33.1235 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-FNAFNet-64`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-FNAFNet-64) | F-NAFNet (AAAI 2023) | GoPro | 272 MB | 33.8526 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-FFTformer`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-FFTformer) | FFTformer (CVPR 2023) | GoPro | 66 MB | 34.1559 | – | exact | MIT |
| [`dbis-FFTformer-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-FFTformer-RealBlurJ) | FFTformer (CVPR 2023) | RealBlur-J | 66 MB | 24.0838 | – | exact | MIT |
| [`dbis-FFTformer-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-FFTformer-RealBlurR) | FFTformer (CVPR 2023) | RealBlur-R | 66 MB | 24.2192 | – | exact | MIT |
| [`dbisf-FFTformer`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-FFTformer) | FFTformer (CVPR 2023) | GoPro | 28 MB | 34.1554 (−0.001) | 194.3 ms | done | MIT |
| [`dbis-IDBlau-FFTformer`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IDBlau-FFTformer) | FFTformer + ID-Blau (CVPR 2024) | GoPro | 66 MB | 34.2936 | – | exact | **no license stated** |
| [`dbis-IDBlau-FFTformer-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IDBlau-FFTformer-RealBlurJ) | FFTformer + ID-Blau (CVPR 2024) | RealBlur-J | 66 MB | 22.9137 | – | exact | **no license stated** |
| [`dbis-IDBlau-FFTformer-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IDBlau-FFTformer-RealBlurR) | FFTformer + ID-Blau (CVPR 2024) | RealBlur-R | 66 MB | 21.7172 | – | exact | **no license stated** |
| [`dbisf-IDBlau-FFTformer`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-IDBlau-FFTformer) | FFTformer + ID-Blau (CVPR 2024) | GoPro | 28 MB | 34.2935 (−0.000) | 196.9 ms | done | **no license stated** |
| [`dbis-FGST`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-FGST) | FGST (ICML 2022) | GoPro | 39 MB | 33.0336 | 1.94 s | exact | Apache-2.0 |
| [`dbis-FGST-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-FGST-DVD) | FGST (ICML 2022) | DVD | 39 MB | 31.0616 | 1.94 s | exact | Apache-2.0 |
| [`dbisf-FGST`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-FGST) | FGST (ICML 2022) | GoPro | 17 MB | 33.0337 (+0.000) | 216.2 ms | done | Apache-2.0 |
| [`dbis-F-MIMO`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMO) | FMIMO-UNet (AAAI 2023) | GoPro | 33 MB | 31.7755 | 137.1 ms | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMO-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMO-RealBlurJ) | FMIMO-UNet (AAAI 2023) | RealBlurJ | 33 MB | 23.8743 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMO-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMO-RealBlurR) | FMIMO-UNet (AAAI 2023) | RealBlurR | 33 MB | 23.3437 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMO-S`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMO-S) | FMIMO-UNet (AAAI 2023) | GoPro | 18 MB | 31.1979 | 73.5 ms | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMO-Stiled`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMO-Stiled) | FMIMO-UNet (AAAI 2023) | GoPro | 18 MB | 32.5027 | 109.7 ms | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMOPlus`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMOPlus) | FMIMO-UNet (AAAI 2023) | GoPro | 78 MB | 32.3782 | 328.6 ms | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMOPlus-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMOPlus-RealBlurJ) | FMIMO-UNet (AAAI 2023) | RealBlurJ | 78 MB | 24.0057 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMOPlus-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMOPlus-RealBlurR) | FMIMO-UNet (AAAI 2023) | RealBlurR | 78 MB | 23.6999 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMOPlustiled`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMOPlustiled) | FMIMO-UNet (AAAI 2023) | GoPro | 78 MB | 33.5252 | 495.5 ms | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMOPlustiled-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMOPlustiled-RealBlurJ) | FMIMO-UNet (AAAI 2023) | RealBlurJ | 78 MB | 24.6967 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMOPlustiled-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMOPlustiled-RealBlurR) | FMIMO-UNet (AAAI 2023) | RealBlurR | 78 MB | 24.6249 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMOtiled`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMOtiled) | FMIMO-UNet (AAAI 2023) | GoPro | 33 MB | 33.0809 | 206.3 ms | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMOtiled-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMOtiled-RealBlurJ) | FMIMO-UNet (AAAI 2023) | RealBlurJ | 33 MB | 24.4536 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-F-MIMOtiled-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-F-MIMOtiled-RealBlurR) | FMIMO-UNet (AAAI 2023) | RealBlurR | 33 MB | 23.6340 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-F-MIMO`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-F-MIMO) | FMIMO-UNet (AAAI 2023) | GoPro | 8 MB | 31.7724 (−0.003) | 62.8 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-F-MIMO-S`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-F-MIMO-S) | FMIMO-UNet (AAAI 2023) | GoPro | 5 MB | 31.1951 (−0.003) | 32.7 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-F-MIMO-Stiled`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-F-MIMO-Stiled) | FMIMO-UNet (AAAI 2023) | GoPro | 5 MB | 32.4961 (−0.007) | 49.8 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-F-MIMOPlus`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-F-MIMOPlus) | FMIMO-UNet (AAAI 2023) | GoPro | 20 MB | 32.3784 (+0.000) | 151.3 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-F-MIMOPlustiled`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-F-MIMOPlustiled) | FMIMO-UNet (AAAI 2023) | GoPro | 20 MB | 33.5267 (+0.001) | 226.9 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-F-MIMOtiled`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-F-MIMOtiled) | FMIMO-UNet (AAAI 2023) | GoPro | 8 MB | 33.0783 (−0.003) | 93.9 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-FSNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-FSNet) | FSNet (TPAMI 2024) | GoPro | 53 MB | 33.2609 | 247.7 ms | exact | MIT |
| [`dbisf-FSNet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-FSNet) | FSNet (TPAMI 2024) | GoPro | 13 MB | 33.2629 (+0.002) | 66.1 ms | done | MIT |
| [`dbis-Ghost-DeblurGAN`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Ghost-DeblurGAN) | Ghost-DeblurGAN (IROS 2022) | GoPro | 6 MB | 27.5582 | – | exact | MIT |
| [`dbisf-Ghost-DeblurGAN`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-Ghost-DeblurGAN) | Ghost-DeblurGAN (IROS 2022) | GoPro | 2 MB | 27.5558 (−0.002) | 2.5 ms | done | MIT |
| [`dbis-GRL-B`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-GRL-B) | GRL (CVPR 2023) | GoPro | 79 MB | 33.6588 | – | exact | MIT |
| [`dbis-GRL-B-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-GRL-B-RealBlurJ) | GRL (CVPR 2023) | RealBlur-J | 79 MB | 25.1276 | – | exact | MIT |
| [`dbis-GRL-B-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-GRL-B-RealBlurR) | GRL (CVPR 2023) | RealBlur-R | 79 MB | 23.7689 | – | exact | MIT |
| [`dbis-GRL-Btiled`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-GRL-Btiled) | GRL (CVPR 2023) | GoPro | 79 MB | 33.9263 | – | exact | MIT |
| [`dbis-GRL-Btiled-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-GRL-Btiled-RealBlurJ) | GRL (CVPR 2023) | RealBlur-J | 79 MB | 25.1064 | – | exact | MIT |
| [`dbis-GRL-Btiled-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-GRL-Btiled-RealBlurR) | GRL (CVPR 2023) | RealBlur-R | 79 MB | 24.4102 | – | exact | MIT |
| [`dbisf-GRL-B`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-GRL-B) | GRL (CVPR 2023) | GoPro | 24 MB | 33.6576 (−0.001) | 1.30 s | done | MIT |
| [`dbisf-GRL-Btiled`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-GRL-Btiled) | GRL (CVPR 2023) | GoPro | 24 MB | 33.9250 (−0.001) | 1.83 s | done | MIT |
| [`dbis-HI-Diff`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-HI-Diff) | HI-Diff (NeurIPS 2023) | GoPro | 114 MB | 33.3243 | – | exact | Apache-2.0 |
| [`dbis-HI-Diff-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-HI-Diff-RealBlurJ) | HI-Diff (NeurIPS 2023) | RealBlur-J | 97 MB | 24.1088 | – | exact | Apache-2.0 |
| [`dbis-HI-Diff-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-HI-Diff-RealBlurR) | HI-Diff (NeurIPS 2023) | RealBlur-R | 97 MB | 24.6498 | – | exact | Apache-2.0 |
| [`dbisf-HI-Diff`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-HI-Diff) | HI-Diff (NeurIPS 2023) | GoPro | 28 MB | 33.3210 (−0.003) | 95.2 ms | done | Apache-2.0 |
| [`dbis-HINet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-HINet) | HINet (CVPR Workshops 2021) | GoPro | 355 MB | 32.9013 | – | exact | MIT |
| [`dbis-HINet-REDSjpeg`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-HINet-REDSjpeg) | HINet (CVPR Workshops 2021) | REDS | 355 MB | 26.7577 | – | exact | MIT |
| [`dbisf-HINet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-HINet) | HINet (CVPR Workshops 2021) | GoPro | 79 MB | 32.8931 (−0.008) | 27.4 ms | done | MIT |
| [`dbis-HOGformer`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-HOGformer) | HOGformer (arXiv 2025) | mix | 67 MB | 28.6162 | – | exact | MIT |
| [`dbis-IDBlau-Restormer`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IDBlau-Restormer) | ID-Blau (Restormer) (CVPR 2024) | GoPro | 105 MB | 33.5110 | 154.1 ms | exact | **no license stated** |
| [`dbis-IDBlau-Restormer-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IDBlau-Restormer-RealBlurJ) | ID-Blau (Restormer) (CVPR 2024) | RealBlur-J | 105 MB | 24.7043 | 154.1 ms | exact | **no license stated** |
| [`dbis-IDBlau-Restormer-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IDBlau-Restormer-RealBlurR) | ID-Blau (Restormer) (CVPR 2024) | RealBlur-R | 105 MB | 25.1253 | 154.1 ms | exact | **no license stated** |
| [`dbisf-IDBlau-Restormer`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-IDBlau-Restormer) | ID-Blau (Restormer) (CVPR 2024) | GoPro | 26 MB | 33.5040 (−0.007) | 103.3 ms | done | **no license stated** |
| [`dbis-InstructIR-7D`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-InstructIR-7D) | InstructIR (ECCV 2024) | mix | 63 MB | 29.6043 | – | exact | MIT |
| [`dbis-IR-SDE`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IR-SDE) | IR-SDE (ICML 2023) | GoPro | 549 MB | 27.9819 | – | exact | MIT |
| [`dbisf-IR-SDE`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-IR-SDE) | IR-SDE (ICML 2023) | GoPro | 232 MB | 27.9622 (−0.020) | 6.35 s | done | MIT |
| [`dbis-IRNeXt`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IRNeXt) | IRNeXt (ICML 2023) | GoPro | 53 MB | 33.0861 | – | exact | MIT |
| [`dbis-IRNeXt-N16`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IRNeXt-N16) | IRNeXt (ICML 2023) | GoPro | 59 MB | 33.1203 | – | exact | MIT |
| [`dbisf-IRNeXt`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-IRNeXt) | IRNeXt (ICML 2023) | GoPro | 12 MB | 33.0845 (−0.002) | 32.7 ms | done | MIT |
| [`dbisf-IRNeXt-N16`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-IRNeXt-N16) | IRNeXt (ICML 2023) | GoPro | 13 MB | 33.1145 (−0.006) | 36.1 ms | done | MIT |
| [`dbis-LaKDNet-L`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-LaKDNet-L) | LaKDNet (arXiv 2023 (2302.02234)) | GoPro | 150 MB | 33.7222 | – | exact | AGPL-3.0 |
| [`dbis-LaKDNet-L-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-LaKDNet-L-RealBlurJ) | LaKDNet (arXiv 2023 (2302.02234)) | RealBlur-J | 150 MB | 24.7348 | – | exact | AGPL-3.0 |
| [`dbis-LaKDNet-L-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-LaKDNet-L-RealBlurR) | LaKDNet (arXiv 2023 (2302.02234)) | RealBlur-R | 150 MB | 25.6346 | – | exact | AGPL-3.0 |
| [`dbis-LaKDNet-S`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-LaKDNet-S) | LaKDNet (arXiv 2023 (2302.02234)) | GoPro | 69 MB | 33.3524 | – | exact | AGPL-3.0 |
| [`dbis-LaKDNet-S-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-LaKDNet-S-RealBlurJ) | LaKDNet (arXiv 2023 (2302.02234)) | RealBlur-J | 69 MB | 25.1944 | – | exact | AGPL-3.0 |
| [`dbis-LaKDNet-S-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-LaKDNet-S-RealBlurR) | LaKDNet (arXiv 2023 (2302.02234)) | RealBlur-R | 69 MB | 26.0221 | – | exact | AGPL-3.0 |
| [`dbisf-LaKDNet-L`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-LaKDNet-L) | LaKDNet (arXiv 2023 (2302.02234)) | GoPro | 44 MB | 33.7186 (−0.004) | 194.0 ms | done | AGPL-3.0 |
| [`dbisf-LaKDNet-S`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-LaKDNet-S) | LaKDNet (arXiv 2023 (2302.02234)) | GoPro | 20 MB | 33.3463 (−0.006) | 127.5 ms | done | AGPL-3.0 |
| [`dbis-LoFormer-L`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-LoFormer-L) | LoFormer (ACM MM 2024) | GoPro | 196 MB | 33.3514 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-LoFormer-L-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-LoFormer-L-RealBlurJ) | LoFormer (ACM MM 2024) | RealBlur-J | 196 MB | 24.5680 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-LoFormer-L-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-LoFormer-L-RealBlurR) | LoFormer (ACM MM 2024) | RealBlur-R | 196 MB | 24.9694 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-LoFormer-L-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-LoFormer-L-UniMotionDeblur) | LoFormer (ACM MM 2024) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur | 196 MB | 29.5535 | – | exact | Apache-2.0 |
| [`dbis-LoFormer-Ltiled-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-LoFormer-Ltiled-UniMotionDeblur) | LoFormer (ACM MM 2024) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur | 196 MB | 32.0187 | – | exact | Apache-2.0 |
| [`dbisf-LoFormer-L`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-LoFormer-L) | LoFormer (ACM MM 2024) | GoPro | 45 MB | 33.3284 (−0.023) | 181.2 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-M3SNet-32`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-M3SNet-32) | M3SNet (arXiv 2305.05146, 2023) | GoPro | 67 MB | 32.3243 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-M3SNet-32-TLC`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-M3SNet-32-TLC) | M3SNet (arXiv 2305.05146, 2023) | GoPro | 67 MB | – | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-M3SNet-64`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-M3SNet-64) | M3SNet (arXiv 2305.05146, 2023) | GoPro | 265 MB | 33.0904 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-M3SNet-64-TLC`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-M3SNet-64-TLC) | M3SNet (arXiv 2305.05146, 2023) | GoPro | 265 MB | – | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-M3SNet-32`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-M3SNet-32) | M3SNet (arXiv 2305.05146, 2023) | GoPro | 29 MB | 32.3241 (−0.000) | 14.5 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-M3SNet-32-TLC`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-M3SNet-32-TLC) | M3SNet (arXiv 2305.05146, 2023) | GoPro | 29 MB | 32.9024 (+0.005) | 15.7 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-M3SNet-64`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-M3SNet-64) | M3SNet (arXiv 2305.05146, 2023) | GoPro | 114 MB | 33.0901 (−0.000) | 31.7 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-M3SNet-64-TLC`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-M3SNet-64-TLC) | M3SNet (arXiv 2305.05146, 2023) | GoPro | 114 MB | 33.7267 (+0.002) | 33.9 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-MaIR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MaIR) | MaIR (CVPR 2025) | GoPro | 105 MB | 33.6856 | 19.87 s | close | **no license stated** |
| [`dbisf-MaIR`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MaIR) | MaIR (CVPR 2025) | GoPro | 31 MB | 33.6867 (+0.001) | 622.7 ms | done | **no license stated** |
| [`dbis-MAXIM-3S`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MAXIM-3S) | MAXIM (CVPR 2022) | GoPro | 89 MB | 32.9002 | 148.7 ms | exact | Apache-2.0 |
| [`dbis-MAXIM-3S-REDSjpeg`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MAXIM-3S-REDSjpeg) | MAXIM (CVPR 2022) | REDS (JPEG-compressed blur, NTIRE 2021 track 2) | 89 MB | 25.6329 | 148.7 ms | exact | Apache-2.0 |
| [`dbis-MAXIM-3S-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MAXIM-3S-RealBlurJ) | MAXIM (CVPR 2022) | RealBlur-J | 89 MB | 24.5367 | 148.7 ms | exact | Apache-2.0 |
| [`dbis-MAXIM-3S-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MAXIM-3S-RealBlurR) | MAXIM (CVPR 2022) | RealBlur-R | 89 MB | 23.0543 | 148.7 ms | exact | Apache-2.0 |
| [`dbisf-MAXIM-3S`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MAXIM-3S) | MAXIM (CVPR 2022) | GoPro | 26 MB | 32.8950 (−0.005) | 108.7 ms | done | Apache-2.0 |
| [`dbis-MemDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MemDeblur) | MemDeblur (CVPR 2022) | GoPro | 28 MB | 31.7837 | 6.03 s | exact | MIT |
| [`dbisf-MemDeblur`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MemDeblur) | MemDeblur (CVPR 2022) | GoPro | 6 MB | 31.7765 (−0.007) | 174.7 ms | done | MIT |
| [`dbis-MIMO-UNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MIMO-UNet) | MIMO-UNet (ICCV 2021) | GoPro | 27 MB | 31.7249 | 20.8 ms | exact | **no license stated** |
| [`dbisf-MIMO-UNet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MIMO-UNet) | MIMO-UNet (ICCV 2021) | GoPro | 6 MB | 31.7188 (−0.006) | 17.0 ms | done | **no license stated** |
| [`dbis-MIMO-UNet-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MIMO-UNet-UniMotionDeblur) | MIMO-UNet (UniMotionDeblur unified training) (ICCV 2021 (architecture); arXiv 2026 (UniMotionDeblur weights)) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur-J, RealBlur-R (unified UniMotionDeblur training set) | 27 MB | 30.4596 | – | exact | Apache-2.0 |
| [`dbis-MIMO-UNetPlus`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MIMO-UNetPlus) | MIMO-UNet+ (ICCV 2021) | GoPro | 64 MB | 32.4428 | 46.5 ms | exact | **no license stated** |
| [`dbis-MIMO-UNetPlus-RealBlur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MIMO-UNetPlus-RealBlur) | MIMO-UNet+ (ICCV 2021) | RealBlur (J or R not stated by the authors) | 64 MB | 31.4619 | – | exact | **no license stated** |
| [`dbisf-MIMO-UNetPlus`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MIMO-UNetPlus) | MIMO-UNet+ (ICCV 2021) | GoPro | 15 MB | 32.4380 (−0.005) | 38.8 ms | done | **no license stated** |
| [`dbis-IDBlau-MIMO-UNetPlus`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IDBlau-MIMO-UNetPlus) | MIMO-UNet+ + ID-Blau (CVPR 2024) | GoPro | 64 MB | 32.9309 | 46.6 ms | exact | **no license stated** |
| [`dbis-IDBlau-MIMO-UNetPlus-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IDBlau-MIMO-UNetPlus-RealBlurJ) | MIMO-UNet+ + ID-Blau (CVPR 2024) | RealBlur-J | 64 MB | 24.1617 | – | exact | **no license stated** |
| [`dbis-IDBlau-MIMO-UNetPlus-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IDBlau-MIMO-UNetPlus-RealBlurR) | MIMO-UNet+ + ID-Blau (CVPR 2024) | RealBlur-R | 64 MB | 32.4198 | – | exact | **no license stated** |
| [`dbisf-IDBlau-MIMO-UNetPlus`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-IDBlau-MIMO-UNetPlus) | MIMO-UNet+ + ID-Blau (CVPR 2024) | GoPro | 15 MB | 32.9209 (−0.010) | 38.8 ms | done | **no license stated** |
| [`dbis-MIRAGE-S`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MIRAGE-S) | MIRAGE (ICLR 2026) | mix | 39 MB | 28.1977 | – | exact | MIT |
| [`dbis-MIRAGE-T`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MIRAGE-T) | MIRAGE (ICLR 2026) | mix | 25 MB | 27.8718 | – | exact | MIT |
| [`dbis-MISCFilter`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MISCFilter) | MISCFilter (CVPR 2024) | GoPro | 59 MB | 32.0218 | 291.8 ms | close | MIT |
| [`dbis-MISCFilter-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MISCFilter-RealBlurJ) | MISCFilter (CVPR 2024) | RealBlur-J | 59 MB | 25.3175 | 291.8 ms | close | MIT |
| [`dbis-MISCFilter-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MISCFilter-RealBlurR) | MISCFilter (CVPR 2024) | RealBlur-R | 59 MB | 24.8530 | 291.8 ms | close | MIT |
| [`dbis-MISCFiltertiled`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MISCFiltertiled) | MISCFilter (CVPR 2024) | GoPro | 59 MB | 33.3445 | 291.8 ms | close | MIT |
| [`dbis-MISCFiltertiled-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MISCFiltertiled-RealBlurJ) | MISCFilter (CVPR 2024) | RealBlur-J | 59 MB | 25.5928 | 291.8 ms | close | MIT |
| [`dbis-MISCFiltertiled-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MISCFiltertiled-RealBlurR) | MISCFilter (CVPR 2024) | RealBlur-R | 59 MB | 25.1464 | 291.8 ms | close | MIT |
| [`dbisf-MISCFilter`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MISCFilter) | MISCFilter (CVPR 2024) | GoPro | 17 MB | 32.0170 (−0.005) | 136.6 ms | done | MIT |
| [`dbisf-MISCFiltertiled`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MISCFiltertiled) | MISCFilter (CVPR 2024) | GoPro | 17 MB | 33.3392 (−0.005) | 88.8 ms | done | MIT |
| [`dbis-MLWNet-B`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MLWNet-B) | MLWNet (CVPR 2024) | GoPro | 380 MB | 33.3744 | – | exact | MIT |
| [`dbis-MLWNet-B-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MLWNet-B-RealBlurJ) | MLWNet (CVPR 2024) | RealBlur-J | 380 MB | 24.4884 | – | exact | MIT |
| [`dbis-MLWNet-B-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MLWNet-B-RealBlurR) | MLWNet (CVPR 2024) | RealBlur-R | 380 MB | 23.8238 | – | exact | MIT |
| [`dbis-MLWNet-BTLC`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MLWNet-BTLC) | MLWNet (CVPR 2024) | GoPro | 380 MB | 33.8258 | – | exact | MIT |
| [`dbis-MLWNet-BTLC-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MLWNet-BTLC-RealBlurJ) | MLWNet (CVPR 2024) | RealBlur-J | 380 MB | 24.6047 | – | exact | MIT |
| [`dbis-MLWNet-BTLC-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MLWNet-BTLC-RealBlurR) | MLWNet (CVPR 2024) | RealBlur-R | 380 MB | 24.1093 | – | exact | MIT |
| [`dbisf-MLWNet-B`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MLWNet-B) | MLWNet (CVPR 2024) | GoPro | 163 MB | 33.3744 (−0.000) | 49.0 ms | done | MIT |
| [`dbisf-MLWNet-BTLC`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MLWNet-BTLC) | MLWNet (CVPR 2024) | GoPro | 163 MB | 33.8258 (+0.000) | 59.3 ms | done | MIT |
| [`dbis-MMP-RNN-BSD2`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MMP-RNN-BSD2) | MMP-RNN (ECCV 2022) | BSD2 | 16 MB | 25.8731 | 20.0 ms | exact | MIT |
| [`dbis-MMP-RNN-GoPro`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MMP-RNN-GoPro) | MMP-RNN (ECCV 2022) | GoPro | 16 MB | 29.9521 | 20.0 ms | exact | MIT |
| [`dbis-MMP-RNN-REDSours`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MMP-RNN-REDSours) | MMP-RNN (ECCV 2022) | REDS | 16 MB | 26.7664 | 20.0 ms | exact | MIT |
| [`dbisf-MMP-RNN-GoPro`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MMP-RNN-GoPro) | MMP-RNN (ECCV 2022) | GoPro | 4 MB | 29.9566 (+0.004) | 13.2 ms | done | MIT |
| [`dbis-MoCE-IR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MoCE-IR) | MoCE-IR (CVPR 2025) | mix (all-in-one 5D: denoise, dehaze, derain, GoPro deblur, low light) | 102 MB | 30.0401 | – | exact | **non-commercial**: CC BY-NC-SA 4.0, non-commercial |
| [`dbis-MoCE-IR-S`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MoCE-IR-S) | MoCE-IR (CVPR 2025) | mix (all-in-one 5D: denoise, dehaze, derain, GoPro deblur, low light) | 46 MB | 28.8961 | – | exact | **non-commercial**: CC BY-NC-SA 4.0, non-commercial |
| [`dbis-MoCE-IR-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MoCE-IR-UniMotionDeblur) | MoCE-IR (UniMotionDeblur unified training) (CVPR 2025 (architecture); arXiv 2026 (UniMotionDeblur weights)) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur-J, RealBlur-R (unified UniMotionDeblur training set) | 102 MB | 32.3512 | – | exact | Apache-2.0 |
| [`dbis-Motion-ETR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Motion-ETR) | Motion-ETR (TPAMI 2021) | GoPro | 27 MB | 31.0736 | 76.1 ms | exact | **no license stated** |
| [`dbisf-Motion-ETR`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-Motion-ETR) | Motion-ETR (TPAMI 2021) | GoPro | 6 MB | 31.0522 (−0.021) | 18.9 ms | done | **no license stated** |
| [`dbis-MPRNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MPRNet) | MPRNet (CVPR 2021) | GoPro | 81 MB | 32.6580 | – | exact | **non-commercial**: Academic Public License, non-commercial |
| [`dbisf-MPRNet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MPRNet) | MPRNet (CVPR 2021) | GoPro | 21 MB | 32.6565 (−0.002) | 143.0 ms | done | **non-commercial**: Academic Public License, non-commercial |
| [`dbis-MSDI-Net`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MSDI-Net) | MSDI-Net (ECCV 2022) | GoPro | 988 MB | 32.5892 | 162.9 ms | exact | **no license stated** |
| [`dbis-MSDI-Nettiled`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MSDI-Nettiled) | MSDI-Net (ECCV 2022) | GoPro | 988 MB | 33.2752 | 179.7 ms | exact | **no license stated** |
| [`dbisf-MSDI-Net`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MSDI-Net) | MSDI-Net (ECCV 2022) | GoPro | 201 MB | 32.5857 (−0.003) | 60.7 ms | done | **no license stated** |
| [`dbisf-MSDI-Nettiled`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MSDI-Nettiled) | MSDI-Net (ECCV 2022) | GoPro | 201 MB | 33.2666 (−0.009) | 69.8 ms | done | **no license stated** |
| [`dbis-MSFS-Net`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MSFS-Net) | MSFS-Net (IEEE TCSVT 2023) | GoPro | 86 MB | 32.7166 | 46.8 ms | close | Apache-2.0 |
| [`dbis-MSFS-Net-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MSFS-Net-RealBlurJ) | MSFS-Net (IEEE TCSVT 2023) | RealBlur-J | 86 MB | 24.7701 | 46.8 ms | close | Apache-2.0 |
| [`dbis-MSFS-Net-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MSFS-Net-RealBlurR) | MSFS-Net (IEEE TCSVT 2023) | RealBlur-R | 86 MB | 24.6002 | 46.8 ms | close | Apache-2.0 |
| [`dbis-MSFS-NetTLC`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MSFS-NetTLC) | MSFS-Net (IEEE TCSVT 2023) | GoPro | 86 MB | 33.4439 | 69.0 ms | close | Apache-2.0 |
| [`dbis-MSFS-NetTLC-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MSFS-NetTLC-RealBlurJ) | MSFS-Net (IEEE TCSVT 2023) | RealBlur-J | 86 MB | 25.0801 | 46.8 ms | close | Apache-2.0 |
| [`dbis-MSFS-NetTLC-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MSFS-NetTLC-RealBlurR) | MSFS-Net (IEEE TCSVT 2023) | RealBlur-R | 86 MB | 25.0214 | 46.8 ms | close | Apache-2.0 |
| [`dbisf-MSFS-Net`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MSFS-Net) | MSFS-Net (IEEE TCSVT 2023) | GoPro | 25 MB | 32.7147 (−0.002) | 38.1 ms | done | Apache-2.0 |
| [`dbisf-MSFS-NetTLC`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MSFS-NetTLC) | MSFS-Net (IEEE TCSVT 2023) | GoPro | 25 MB | 33.4410 (−0.003) | 44.6 ms | done | Apache-2.0 |
| [`dbis-MSSNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MSSNet) | MSSNet (ECCV Workshops 2022) | GoPro | 62 MB | 33.0098 | 59.9 ms | exact | **no license stated** |
| [`dbis-MSSNet-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MSSNet-RealBlurJ) | MSSNet (ECCV Workshops 2022) | RealBlur-J | 62 MB | 31.9447 | – | exact | **no license stated** |
| [`dbis-MSSNet-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MSSNet-RealBlurR) | MSSNet (ECCV Workshops 2022) | RealBlur-R | 62 MB | 31.9577 | – | exact | **no license stated** |
| [`dbis-MSSNet-small`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MSSNet-small) | MSSNet (ECCV Workshops 2022) | GoPro | 27 MB | 32.0227 | 24.5 ms | exact | **no license stated** |
| [`dbisf-MSSNet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MSSNet) | MSSNet (ECCV Workshops 2022) | GoPro | 14 MB | 32.9898 (−0.020) | 43.6 ms | done | **no license stated** |
| [`dbisf-MSSNet-small`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MSSNet-small) | MSSNet (ECCV Workshops 2022) | GoPro | 7 MB | 32.0218 (−0.001) | 18.7 ms | done | **no license stated** |
| [`dbis-MT-RNN`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MT-RNN) | MT-RNN (ECCV 2020) | GoPro | 11 MB | 31.1253 | 98.2 ms | exact | **no license stated** |
| [`dbisf-MT-RNN`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MT-RNN) | MT-RNN (ECCV 2020) | GoPro | 4 MB | 31.1263 (+0.001) | 40.9 ms | done | **no license stated** |
| [`dbis-MVSSM`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MVSSM) | MVSSM (CVPR 2026 Findings) | GoPro | 51 MB | 34.2687 | 24.75 s | exact | MIT |
| [`dbis-MVSSM-BSD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MVSSM-BSD) | MVSSM (CVPR 2026 Findings) | BSD | 51 MB | 25.4859 | – | exact | MIT |
| [`dbis-MVSSM-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MVSSM-DVD) | MVSSM (CVPR 2026 Findings) | DVD | 51 MB | 29.8804 | – | exact | MIT |
| [`dbisf-MVSSM`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MVSSM) | MVSSM (CVPR 2026 Findings) | GoPro | 12 MB | 34.2573 (−0.011) | 502.1 ms | done | MIT |
| [`dbis-MVSSM-L`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MVSSM-L) | MVSSM-L (CVPR 2026 Findings) | GoPro | 121 MB | 35.2734 | – | exact | MIT |
| [`dbis-MVSSM-L-BSD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MVSSM-L-BSD) | MVSSM-L (CVPR 2026 Findings) | BSD | 121 MB | 25.5042 | – | exact | MIT |
| [`dbis-MVSSM-L-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-MVSSM-L-DVD) | MVSSM-L (CVPR 2026 Findings) | DVD | 121 MB | 29.2157 | – | exact | MIT |
| [`dbisf-MVSSM-L`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-MVSSM-L) | MVSSM-L (CVPR 2026 Findings) | GoPro | 27 MB | 35.2621 (−0.011) | 812.3 ms | done | MIT |
| [`dbis-NAFNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-NAFNet) | NAFNet (ECCV 2022) | GoPro | 271 MB | 33.7100 | – | exact | MIT |
| [`dbis-NAFNet-REDSjpeg`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-NAFNet-REDSjpeg) | NAFNet (ECCV 2022) | REDS (jpeg blur) | 271 MB | 26.7602 | – | exact | MIT |
| [`dbis-NAFNet32`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-NAFNet32) | NAFNet (ECCV 2022) | GoPro | 68 MB | 32.8705 | – | exact | MIT |
| [`dbis-NAFNet32plain`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-NAFNet32plain) | NAFNet (ECCV 2022) | GoPro | 68 MB | 32.2939 | – | exact | MIT |
| [`dbis-NAFNet64plain`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-NAFNet64plain) | NAFNet (ECCV 2022) | GoPro | 271 MB | 33.0804 | – | exact | MIT |
| [`dbis-NAFNet64plain-REDSjpeg`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-NAFNet64plain-REDSjpeg) | NAFNet (ECCV 2022) | REDS (jpeg blur) | 271 MB | 26.9395 | – | exact | MIT |
| [`dbis-NAFNetPlusORNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-NAFNetPlusORNet) | NAFNet+ORNet (CVPR 2026) | GoPro | 343 MB | 31.1919 | – | close | **no license stated** (no license stated; MIT) |
| [`dbis-NAFNet-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-NAFNet-UniMotionDeblur) | NAFNet-64 (UniMotionDeblur unified training) (ECCV 2022 (architecture); arXiv 2026 (UniMotionDeblur weights)) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur-J, RealBlur-R (unified UniMotionDeblur training set) | 271 MB | 32.8018 | – | exact | Apache-2.0 |
| [`dbis-NAFNet64plain-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-NAFNet64plain-UniMotionDeblur) | NAFNet-64 (UniMotionDeblur unified training) (ECCV 2022 (architecture); arXiv 2026 (UniMotionDeblur weights)) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur-J, RealBlur-R (unified UniMotionDeblur training set) | 271 MB | 32.3628 | – | exact | Apache-2.0 |
| [`dbis-PromptIR-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-PromptIR-UniMotionDeblur) | PromptIR (UniMotionDeblur unified training) (NeurIPS 2023 (architecture); arXiv 2026 (UniMotionDeblur weights)) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur-J, RealBlur-R (unified UniMotionDeblur training set) | 142 MB | 31.9244 | – | exact | Apache-2.0 |
| [`dbis-DCPT-PromptIR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DCPT-PromptIR) | PromptIR + DCPT pre-training (ICLR 2025 (DCPT); NeurIPS 2023 (PromptIR)) | mix | 142 MB | 28.8436 | – | exact | **no license stated** |
| [`dbis-ProRes`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ProRes) | ProRes (arXiv 2306.13653 (2023)) | mix | 1485 MB | 27.0070 | – | exact | MIT |
| [`dbis-PSS-NSC`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-PSS-NSC) | PSS-NSC (CVPR 2019) | GoPro | 15 MB | 30.9914 | 76.5 ms | exact | **no license stated** |
| [`dbisf-PSS-NSC`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-PSS-NSC) | PSS-NSC (CVPR 2019) | GoPro | 3 MB | 30.9939 (+0.003) | 54.8 ms | done | **no license stated** |
| [`dbis-PVDNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-PVDNet) | PVDNet (ACM TOG 2021) | GoPro | 42 MB | 28.8135 | 62.5 ms | close | AGPL-3.0 |
| [`dbis-PVDNet-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-PVDNet-DVD) | PVDNet (ACM TOG 2021) | DVD | 42 MB | 29.1009 | 62.5 ms | close | AGPL-3.0 |
| [`dbisf-PVDNet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-PVDNet) | PVDNet (ACM TOG 2021) | GoPro | 11 MB | 28.8172 (+0.004) | 18.9 ms | done | AGPL-3.0 |
| [`dbis-R2R`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-R2R) | R2R (CVPR 2026) | mix (5D all-in-one: denoise, derain, dehaze, deblur GoPro, lowlight) | 118 MB | 30.0108 | – | exact | **no license stated** |
| [`dbis-R2R-TLC`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-R2R-TLC) | R2R (CVPR 2026) | mix (5D all-in-one: denoise, derain, dehaze, deblur GoPro, lowlight) | 118 MB | – | – | exact | **no license stated** |
| [`dbis-RAMPlusPlus`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-RAMPlusPlus) | RAM++ (arXiv 2509.12039 (2025)) | mix | 2600 MB | 28.3425 | – | exact | **non-commercial**: Pi-Lab License 1.0, non-commercial; Apache-2.0 |
| [`dbis-RealVDeblur-OmniBlur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-RealVDeblur-OmniBlur) | RealVDeblur (arXiv 2026 (2607.20628)) | OmniBlur | 6542 MB | 28.8772 | – | exact | **no license stated** (no license stated; Apache-2.0) |
| [`dbis-RestoreVAR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-RestoreVAR) | RestoreVAR (ICLR 2026) | mix | 1625 MB | 23.6382 | – | exact | **no license stated** |
| [`dbis-Restormer`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Restormer) | Restormer (CVPR 2022) | GoPro | 105 MB | 32.9176 | 154.1 ms | exact | MIT |
| [`dbisf-Restormer`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-Restormer) | Restormer (CVPR 2022) | GoPro | 26 MB | 32.9175 (−0.000) | 103.4 ms | done | MIT |
| [`dbis-RNN-MBP`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-RNN-MBP) | RNN-MBP (AAAI 2022) | GoPro | 65 MB | 33.3564 | 3.54 s | exact | **no license stated** |
| [`dbisf-RNN-MBP`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-RNN-MBP) | RNN-MBP (AAAI 2022) | GoPro | 15 MB | 33.3300 (−0.026) | 311.2 ms | done | **no license stated** |
| [`dbis-RT-Focuser`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-RT-Focuser) | RT-Focuser (arXiv 2025) | GoPro | 24 MB | 28.3033 | 13.8 ms | exact | MIT |
| [`dbisf-RT-Focuser`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-RT-Focuser) | RT-Focuser (arXiv 2025) | GoPro | 6 MB | 28.3163 (+0.013) | 8.7 ms | done | MIT |
| [`dbis-RealTimeVDBLR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-RealTimeVDBLR) | RT-VDBLR (Pacific Graphics 2022) | GoPro | 4 MB | 28.0389 | 83.9 ms | exact | AGPL-3.0 |
| [`dbis-RealTimeVDBLR-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-RealTimeVDBLR-DVD) | RT-VDBLR (Pacific Graphics 2022) | DVD | 4 MB | 28.4136 | 83.9 ms | exact | AGPL-3.0 |
| [`dbis-RealTimeVDBLR-REDS`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-RealTimeVDBLR-REDS) | RT-VDBLR (Pacific Graphics 2022) | REDS | 4 MB | 26.0534 | 83.9 ms | exact | AGPL-3.0 |
| [`dbisf-RealTimeVDBLR`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-RealTimeVDBLR) | RT-VDBLR (Pacific Graphics 2022) | GoPro | 1 MB | 28.0342 (−0.005) | 6.2 ms | done | AGPL-3.0 |
| [`dbis-rvrt`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-rvrt) | RVRT (NeurIPS 2022) | GoPro | 57 MB | 34.9174 | 3.87 s | exact | **non-commercial**: CC BY-NC 4.0, non-commercial |
| [`dbis-rvrt-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-rvrt-DVD) | RVRT (NeurIPS 2022) | DVD | 57 MB | 31.9407 | 3.87 s | exact | **non-commercial**: CC BY-NC 4.0, non-commercial |
| [`dbisf-rvrt`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-rvrt) | RVRT (NeurIPS 2022) | GoPro | 16 MB | 34.9159 (−0.002) | 423.1 ms | done | **non-commercial**: CC BY-NC 4.0, non-commercial |
| [`dbis-SelfHVD-HVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-SelfHVD-HVD) | SelfHVD (CVPR 2026) | HVD | 39 MB | 26.0499 | 889.8 ms | exact | Apache-2.0 |
| [`dbis-SFNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-SFNet) | SFNet (ICLR 2023) | GoPro | 53 MB | 32.7705 | – | exact | MIT |
| [`dbis-SFNetTLC`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-SFNetTLC) | SFNet (ICLR 2023) | GoPro | 53 MB | 33.2252 | – | exact | MIT |
| [`dbisf-SFNet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-SFNet) | SFNet (ICLR 2023) | GoPro | 14 MB | 32.7891 (+0.019) | 42.7 ms | done | MIT |
| [`dbis-Shift-NetPlus`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Shift-NetPlus) | Shift-Net+ (CVPR 2023) | GoPro | 52 MB | – | – | exact | **no license stated** |
| [`dbis-Shift-NetPlus-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Shift-NetPlus-DVD) | Shift-Net+ (CVPR 2023) | DVD | 52 MB | – | – | exact | **no license stated** |
| [`dbisf-Shift-NetPlus`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-Shift-NetPlus) | Shift-Net+ (CVPR 2023) | GoPro | 13 MB | 35.6356 (−0.010) | 1.18 s | done | **no license stated** |
| [`dbis-ShuffleFormer`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ShuffleFormer) | ShuffleFormer (ICML 2023) | GoPro | 203 MB | 32.9025 | 551.6 ms | exact | **no license stated** |
| [`dbis-ShuffleFormerr1`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ShuffleFormerr1) | ShuffleFormer (ICML 2023) | GoPro | 203 MB | 32.8646 | 123.4 ms | exact | **no license stated** |
| [`dbis-ShuffleFormertiled`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-ShuffleFormertiled) | ShuffleFormer (ICML 2023) | GoPro | 203 MB | 33.3825 | 1.10 s | exact | **no license stated** |
| [`dbisf-ShuffleFormer`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-ShuffleFormer) | ShuffleFormer (ICML 2023) | GoPro | 40 MB | 32.8952 (−0.007) | 65.4 ms | done | **no license stated** |
| [`dbisf-ShuffleFormerr1`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-ShuffleFormerr1) | ShuffleFormer (ICML 2023) | GoPro | 40 MB | 32.8570 (−0.008) | 43.3 ms | done | **no license stated** |
| [`dbisf-ShuffleFormertiled`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-ShuffleFormertiled) | ShuffleFormer (ICML 2023) | GoPro | 40 MB | 33.3727 (−0.010) | 99.2 ms | done | **no license stated** |
| [`dbis-SIUN`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-SIUN) | SIUN (IEEE Access 2020) | GoPro | 25 MB | 30.2669 | 24.8 ms | exact | **no license stated** |
| [`dbisf-SIUN`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-SIUN) | SIUN (IEEE Access 2020) | GoPro | 6 MB | 30.2575 (−0.009) | 20.3 ms | done | **no license stated** |
| [`dbis-SLAIR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-SLAIR) | SLAIR (None) | mix | 3119 MB | – | – | close | MIT |
| [`dbis-StarIR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-StarIR) | StarIR (not stated in the repo) | GoPro | 75 MB | 33.7192 | 342.5 ms | exact | MIT |
| [`dbis-StarIR-TLC`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-StarIR-TLC) | StarIR (not stated in the repo) | GoPro | 75 MB | – | – | exact | MIT |
| [`dbisf-StarIR`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-StarIR) | StarIR (not stated in the repo) | GoPro | 32 MB | 33.7191 (−0.000) | 175.6 ms | done | MIT |
| [`dbisf-StarIR-TLC`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-StarIR-TLC) | StarIR (not stated in the repo) | GoPro | 32 MB | 34.2687 (−0.000) | 220.9 ms | done | MIT |
| [`dbis-STDAN`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-STDAN) | STDAN (ECCV 2022) | GoPro | 55 MB | 32.5114 | 436.6 ms | close | MIT |
| [`dbis-STDAN-BSD2`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-STDAN-BSD2) | STDAN (ECCV 2022) | BSD 2ms-16ms | 55 MB | 25.9330 | – | close | MIT |
| [`dbis-STDAN-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-STDAN-DVD) | STDAN (ECCV 2022) | DVD | 55 MB | 29.9222 | – | close | MIT |
| [`dbisf-STDAN`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-STDAN) | STDAN (ECCV 2022) | GoPro | 16 MB | 32.5150 (+0.004) | 44.7 ms | done | MIT |
| [`dbis-STDANetPP`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-STDANetPP) | STDANet++ (TCSVT 2025) | GoPro | 46 MB | 28.3592 | – | close | MIT |
| [`dbis-STDANetPP-BSD2`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-STDANetPP-BSD2) | STDANet++ (TCSVT 2025) | BSD 2ms-16ms | 46 MB | 25.5009 | – | close | MIT |
| [`dbis-STDANetPP-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-STDANetPP-DVD) | STDANet++ (TCSVT 2025) | DVD | 46 MB | 29.3196 | – | close | MIT |
| [`dbis-STDANetPPtiled`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-STDANetPPtiled) | STDANet++ (TCSVT 2025) | GoPro | 46 MB | 35.2865 | – | close | MIT |
| [`dbis-STDANetPPtiled-BSD2`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-STDANetPPtiled-BSD2) | STDANet++ (TCSVT 2025) | BSD 2ms-16ms | 46 MB | 25.4642 | – | close | MIT |
| [`dbis-STDANetPPtiled-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-STDANetPPtiled-DVD) | STDANet++ (TCSVT 2025) | DVD | 46 MB | 31.5411 | – | close | MIT |
| [`dbisf-STDANetPP`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-STDANetPP) | STDANet++ (TCSVT 2025) | GoPro | 13 MB | 28.3984 (+0.039) | 5.78 s | done | MIT |
| [`dbisf-STDANetPPtiled`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-STDANetPPtiled) | STDANet++ (TCSVT 2025) | GoPro | 13 MB | 35.2839 (−0.003) | 7.13 s | done | MIT |
| [`dbis-Stoformer`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Stoformer) | Stoformer (NeurIPS 2022) | GoPro | 203 MB | 33.1910 | – | exact | **no license stated** |
| [`dbis-Stoformertiled`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Stoformertiled) | Stoformer (NeurIPS 2022) | GoPro | 203 MB | 33.2303 | – | exact | **no license stated** |
| [`dbisf-Stoformer`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-Stoformer) | Stoformer (NeurIPS 2022) | GoPro | 46 MB | 33.1859 (−0.005) | 153.4 ms | done | **no license stated** |
| [`dbisf-Stoformertiled`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-Stoformertiled) | Stoformer (NeurIPS 2022) | GoPro | 46 MB | 33.2240 (−0.006) | 180.2 ms | done | **no license stated** |
| [`dbis-Stripformer`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Stripformer) | Stripformer (ECCV 2022) | GoPro | 79 MB | 33.0833 | 75.6 ms | exact | **non-commercial**: MIT-style, non-commercial |
| [`dbis-Stripformer-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Stripformer-RealBlurJ) | Stripformer (ECCV 2022) | RealBlur-J | 79 MB | 24.6349 | 75.6 ms | exact | **non-commercial**: MIT-style, non-commercial |
| [`dbis-Stripformer-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Stripformer-RealBlurR) | Stripformer (ECCV 2022) | RealBlur-R | 79 MB | 24.6472 | 75.6 ms | exact | **non-commercial**: MIT-style, non-commercial |
| [`dbisf-Stripformer`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-Stripformer) | Stripformer (ECCV 2022) | GoPro | 19 MB | 33.0794 (−0.004) | 55.2 ms | done | **non-commercial**: MIT-style, non-commercial |
| [`dbis-IDBlau-Stripformer`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IDBlau-Stripformer) | Stripformer + ID-Blau (CVPR 2024) | GoPro | 79 MB | 33.6576 | – | exact | **no license stated** |
| [`dbis-IDBlau-Stripformer-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IDBlau-Stripformer-RealBlurJ) | Stripformer + ID-Blau (CVPR 2024) | RealBlur-J | 79 MB | 24.5953 | 75.6 ms | exact | **no license stated** |
| [`dbis-IDBlau-Stripformer-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-IDBlau-Stripformer-RealBlurR) | Stripformer + ID-Blau (CVPR 2024) | RealBlur-R | 79 MB | 24.9299 | 75.6 ms | exact | **no license stated** |
| [`dbisf-IDBlau-Stripformer`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-IDBlau-Stripformer) | Stripformer + ID-Blau (CVPR 2024) | GoPro | 23 MB | 33.6568 (−0.001) | 55.2 ms | done | **no license stated** |
| [`dbis-DCPT-SwinIR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DCPT-SwinIR) | SwinIR (DCPT all-in-one pre-training) (ICLR 2025) | mix | 46 MB | 26.4191 | – | exact | **no license stated** |
| [`dbis-TSRN-RTVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-TSRN-RTVD) | TSRN-RTVD (arXiv 2026) | GoPro | 20 MB | 30.0702 | 12.1 ms | exact | BSD-3-Clause |
| [`dbisf-TSRN-RTVD`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-TSRN-RTVD) | TSRN-RTVD (arXiv 2026) | GoPro | 5 MB | 30.0678 (−0.002) | 6.8 ms | done | BSD-3-Clause |
| [`dbis-TUR-TransWeather`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-TUR-TransWeather) | TUR (TransWeather) (AAAI 2025) | mix | 151 MB | 26.6241 | – | exact | weights CC BY 4.0 (code: no license stated) |
| [`dbis-UFPNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-UFPNet) | UFPNet (CVPR 2023) | GoPro | 321 MB | 33.4578 | – | exact | **no license stated** |
| [`dbis-UFPNet-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-UFPNet-RealBlurJ) | UFPNet (CVPR 2023) | RealBlur-J | 321 MB | 24.6098 | – | exact | **no license stated** |
| [`dbis-UFPNet-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-UFPNet-RealBlurR) | UFPNet (CVPR 2023) | RealBlur-R | 321 MB | 23.9857 | – | exact | **no license stated** |
| [`dbis-UFPNetTLC`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-UFPNetTLC) | UFPNet (CVPR 2023) | GoPro | 321 MB | 34.0856 | – | exact | **no license stated** |
| [`dbis-UFPNetTLC-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-UFPNetTLC-RealBlurJ) | UFPNet (CVPR 2023) | RealBlur-J | 321 MB | 24.8829 | – | exact | **no license stated** |
| [`dbis-UFPNetTLC-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-UFPNetTLC-RealBlurR) | UFPNet (CVPR 2023) | RealBlur-R | 321 MB | 24.3029 | – | exact | **no license stated** |
| [`dbis-UniDeblur-B-k123-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-UniDeblur-B-k123-UniMotionDeblur) | UniDeblur (DeepRFTv3) (arXiv 2610.12941 (2026)) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur | 55 MB | 28.5422 | – | exact | weights: Apache-2.0 |
| [`dbis-UniDeblur-B-k3-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-UniDeblur-B-k3-UniMotionDeblur) | UniDeblur (DeepRFTv3) (arXiv 2610.12941 (2026)) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur | 54 MB | 33.2095 | – | exact | weights: Apache-2.0 |
| [`dbis-UniDeblur-L-k123-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-UniDeblur-L-k123-UniMotionDeblur) | UniDeblur (DeepRFTv3) (arXiv 2610.12941 (2026)) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur | 75 MB | 31.0188 | – | exact | weights: Apache-2.0 |
| [`dbis-UniDeblur-L-k3-UniMotionDeblur`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-UniDeblur-L-k3-UniMotionDeblur) | UniDeblur (DeepRFTv3) (arXiv 2610.12941 (2026)) | GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur | 73 MB | 33.6990 | – | exact | weights: Apache-2.0 |
| [`dbis-VDTR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-VDTR) | VDTR (IEEE TCSVT 2022) | GoPro | 93 MB | 33.1869 | 121.9 ms | exact | MIT |
| [`dbis-VDTR-BSD2`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-VDTR-BSD2) | VDTR (IEEE TCSVT 2022) | BSD 2ms-16ms | 93 MB | 25.8804 | 121.9 ms | exact | MIT |
| [`dbis-VDTR-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-VDTR-DVD) | VDTR (IEEE TCSVT 2022) | DVD | 93 MB | 30.5064 | 121.9 ms | exact | MIT |
| [`dbisf-VDTR`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-VDTR) | VDTR (IEEE TCSVT 2022) | GoPro | 24 MB | 33.1862 (−0.001) | 29.9 ms | done | MIT |
| [`dbis-VLU-Net`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-VLU-Net) | VLU-Net (CVPR 2025) | mix | 496 MB | 27.4933 | – | exact | **no license stated** |
| [`dbisf-VRNN`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-VRNN) | VRNN (Pattern Recognition 2023) | GoPro (released demo checkpoint; full train set or the 2-sequence demo subset not stated) | 5 MB | 31.8017 (−0.010) | 62.2 ms | done | **no license stated** |
| [`dbis-VRT`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-VRT) | VRT (IEEE TIP 2024 (arXiv 2201.12288)) | GoPro | 106 MB | 34.8082 | – | exact | **non-commercial**: CC BY-NC 4.0, non-commercial |
| [`dbis-VRT-DVD`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-VRT-DVD) | VRT (IEEE TIP 2024 (arXiv 2201.12288)) | DVD | 106 MB | 31.5948 | – | exact | **non-commercial**: CC BY-NC 4.0, non-commercial |
| [`dbis-VRT-REDS`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-VRT-REDS) | VRT (IEEE TIP 2024 (arXiv 2201.12288)) | REDS | 106 MB | 27.6179 | – | exact | **non-commercial**: CC BY-NC 4.0, non-commercial |
| [`dbis-X-Restormer`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-X-Restormer) | X-Restormer (ECCV 2024) | GoPro | 104 MB | 33.3657 | 214.8 ms | exact | MIT |
| [`dbisf-X-Restormer`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-X-Restormer) | X-Restormer (ECCV 2024) | GoPro | 24 MB | 33.3654 (−0.000) | 162.7 ms | done | MIT |
| [`dbis-XYScanNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-XYScanNet) | XYScanNet (CVPR 2025 Workshops (NTIRE)) | GoPro | 254 MB | 33.9071 | – | exact | **non-commercial**: MIT-style, non-commercial |
| [`dbis-XYScanNet-RealBlurJ`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-XYScanNet-RealBlurJ) | XYScanNet (CVPR 2025 Workshops (NTIRE)) | RealBlur-J | 254 MB | 24.5207 | – | exact | **non-commercial**: MIT-style, non-commercial |
| [`dbis-XYScanNet-RealBlurR`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-XYScanNet-RealBlurR) | XYScanNet (CVPR 2025 Workshops (NTIRE)) | RealBlur-R | 254 MB | 24.1620 | – | exact | **non-commercial**: MIT-style, non-commercial |
| [`dbisf-XYScanNet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-XYScanNet) | XYScanNet (CVPR 2025 Workshops (NTIRE)) | GoPro | 73 MB | 33.9068 (−0.000) | 281.8 ms | done | **non-commercial**: MIT-style, non-commercial |

<!-- ports:end -->

## dbisf on every test set

Mean PSNR difference to the authors' code, dB.

**NAFNet-64** (the same run for all versions: float32, TF32 off, 8-bit outputs; RealBlur without the ECC alignment of
its official evaluation, so only the differences are comparable with the leaderboard)

| Test set | Frames | Authors, dB | dbisf-NAFNet-64 | first dbisf (76 MB) |
|---|---:|---:|---:|---:|
| GoPro | 1111 | 33.7103 | −0.006 | −0.000 |
| REDS val | 3000 | 26.6543 | −0.010 | −0.011 |
| BSD 2ms/16ms | 3000 | 25.3429 | +0.044 | −0.049 |
| DVD | 1000 | 29.6117 | −0.027 | −0.018 |
| RealBlur-J | 980 | 26.3325 | −0.019 | −0.006 |
| RealBlur-R | 980 | 33.6260 | −0.006 | −0.018 |

Outside GoPro, the training set of these weights, the network is sensitive to small changes of its weights. The fast TLC
alone (with float32 weights) stays within 0.004 dB of the authors on every set; the differences above come from the
weight rounding, and two roundings of the same weights move the mean in opposite directions on BSD. On 59 frames of
REDS, 27 of BSD and 3 of RealBlur one of the two versions is more than 1 dB from the authors (up to 21 dB); on some of
these BSD frames the authors' own output scores 4.5 to 8 dB. These frames are counted in the means above.

**BSSTNet** (the four video test sets; the authors' code as the leaderboard runs it: fp16 autocast, windows of 48
frames that overlap by 4; dbisf the same way with windows of 24 frames and its heavy blocks compiled, as timed)

| Test set | Frames | Authors, dB | dbisf-BSSTNet | Frames with black patches | dbisf without them | first dbisf (48 frames) |
|---|---:|---:|---:|---:|---:|---:|
| GoPro | 1111 | 35.9662 | −0.024 | 0 | −0.024 | −0.010 |
| REDS val | 3000 | 24.3901 | +3.357 | 466 | −0.031 | +3.351 |
| BSD 2ms/16ms | 3000 | 22.7700 | +1.777 | 376 | +0.037 | +1.808 |
| DVD | 1000 | 32.6798 | −0.034 | 0 | −0.034 | −0.013 |

**DSTNet+ L** (the four video test sets; the authors' code as the leaderboard runs it: float32, clips of 50 frames that
do not overlap, the last one moved back; dbisf the same way, with its propagation blocks compiled, as timed)

| Test set | Frames | Authors, dB | dbisf-DSTNetPlus-L | Frames the authors break | dbisf without them | first dbisf (25.11) |
|---|---:|---:|---:|---:|---:|---:|
| GoPro | 1111 | 35.7078 | −0.008 | 0 | −0.008 | −0.008 |
| REDS val | 3000 | 27.0689 | +0.007 | 0 | +0.007 | +0.006 |
| BSD 2ms/16ms | 3000 | 23.2542 | +0.020 | 23 | +0.015 | +0.019 |
| DVD | 1000 | 32.0308 | +0.013 | 0 | +0.013 | +0.013 |

On 23 BSD frames the authors' output itself scores 4.8 to 13.9 dB; the rule is checked without them as well.

**Turtle** (the four video test sets; the authors' tiled inference as the leaderboard runs it: tiles of 320 px with
192 px overlap, each with its own history, one pass per sequence; every frame compared with the leaderboard's own row
of that frame; dbisf compiled, as timed)

| Test set | Frames | Authors, dB | dbisf-Turtle (15 tiles) | 18 tiles | 45 tiles, float16 and dbisf's weights |
|---|---:|---:|---:|---:|---:|
| GoPro | 1111 | 34.5598 | −0.028 | −0.023 | −0.000 |
| REDS val | 3000 | 27.3461 | −0.028 | −0.014 | +0.006 |
| BSD 2ms/16ms | 3000 | 27.8414 | −0.021 | −0.016 | +0.006 |
| DVD | 1000 | 31.1838 | −0.006 | −0.009 | +0.005 |

dbis-Turtle gives the authors' PSNR on every one of the 8,111 frames. All of dbisf's difference comes from the fewer
tiles (15 at 1280x720 instead of 45, 6 at 640x480 instead of 12): with the authors' 45 tiles, float16 and the rounded
weights stay within 0.006 dB. 12 tiles cost 0.22 dB on GoPro; 15 tiles with 64 px overlap instead of 80 cost up to
0.038 dB at the same speed.

On REDS and BSD the authors' code writes NaN into some 256 px patches, which become black tiles in the 8-bit output.
Two causes: float16 overflow, and the recurrent backward propagation, whose features grow out of the GoPro range until
a LayerNorm overflows in float32 as well (the leaderboard's BSD row is the authors' code in float32, 23.7607 dB, and
still has such tiles). dbisf-BSSTNet runs a patch whose fp16 output is not finite again in float32, without autocast
(the first dbisf: REDS 117 patches, BSD 29), and keeps the blurry input where the float32 result is not finite either
(115 and 14 of them), so no frame has a black tile. This is why dbisf scores higher on these two sets; on the other
frames it is within 0.05 dB of the authors, and the rule is checked on those frames too. Without the redo the first
dbisf's rounded weights give −0.010, +0.070, −0.027 and −0.013 dB, with the black tiles in both outputs.

## Use

The weight files are on Hugging Face in two repositories, [Illaitar/dbis](https://huggingface.co/Illaitar/dbis) for dbis
and [Illaitar/dbisf](https://huggingface.co/Illaitar/dbisf) for dbisf (`dbis.repo(name)`), one folder per model named as
the model (`dbis.path(name)`, for example
[dbisf-NAFNet-64/](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-NAFNet-64)), each with the terms of its source and a
card; `dbis.load` fetches only the model's own file. The package (`dbis`, distributed as `deblurring-is-solved`)
installs with pip from this repository, and `python -m dbis.run` restores an image, a folder of frames or a video file:

```bash
pip install "deblurring-is-solved @ git+https://github.com/illaitar/deblurring-is-solved"   # BSSTNet: "deblurring-is-solved[bsst] @ ..."
python -m dbis.run dbisf-NAFNet-64 blurry.png sharp.png
python -m dbis.run dbisf-DSTNetPlus-L blurry_frames/ sharp_frames/     # a folder: one clip, frames in name order
python -m dbis.run dbisf-Turtle blurry.mp4 sharp.mp4                     # video files through ffmpeg (on PATH)
```

`dbis.load(name)` fetches a missing weight file on first use and checks its sha256 (`dbis.download(name)` does only
that; `fetch=False` turns it off). The files are kept in `$DBIS_WEIGHTS` if it is set, else in `weights/dbis/` of a
checkout of this repository, else in `~/.cache/dbis`; `$HF_ENDPOINT` selects a mirror of Hugging Face. To make the files
yourself from the authors' checkpoints:

```bash
pip install torch numpy safetensors zstandard   # BSSTNet: torchvision too
# NAFNet-GoPro-width64.pth from https://github.com/megvii-research/NAFNet (MIT License)
python -m dbis.convert NAFNet-64 NAFNet-GoPro-width64.pth      # writes weights/dbis/, about 10 s
# BSST_gopro.pth from https://github.com/huicongzhang/BSSTNet, raft-things.pth from https://github.com/princeton-vl/RAFT
python -m dbis.convert BSSTNet BSST_gopro.pth raft-things.pth
# DSTNetPlus_L_gopro.pth from https://github.com/sunny2109/DSTNet-plus/releases/tag/v0.1.0 (Apache License 2.0)
python -m dbis.convert DSTNetPlus-L DSTNetPlus_L_gopro.pth
# GoPro_Deblur.pth from https://github.com/Ascend-Research/Turtle (MIT License)
python -m dbis.convert Turtle GoPro_Deblur.pth
```

Every model has the same inference call, `net.restore(frames, **options)` ([`dbis/restore.py`](dbis/restore.py)):

```python
import dbis
net = dbis.load("dbisf-BSSTNet")          # any model: dbis-/dbisf-NAFNet-64, dbis-/dbisf-BSSTNet; eval mode, on the GPU
out = net.restore(frames)                 # frames: a clip [T, 3, H, W], clips [B, T, 3, H, W] or an image [3, H, W],
                                          # uint8 or float in [0, 1], any device, any H and W -> the same shape
out = net.restore(frames, tile=512, tile_overlap=32, batch=4, precision="fp16", compile=True, out="uint8")
print(net.defaults)                       # the model's own setting of every option
```

| Option | Meaning | NAFNet-64 | BSSTNet | DSTNet+ L | Turtle |
|---|---|---|---|---|---|
| `tile` | tile size, int or (h, w) | whole frame | 256 only (its patches) | whole frame only | 320, square, a multiple of 8; `None`: whole frame |
| `tile_overlap` | pixels shared by neighbouring tiles, int or (rows, columns); outputs averaged | 32 | 64 | not used | dbis 192, dbisf 80 |
| `window` | frames per window, laid out as the benchmark runs the authors' code | not used | dbis 48, dbisf 24, overlap 4 | 50, clips that do not overlap | `None`: one pass over the clip; n: the history starts again every n frames |
| `batch` | tiles per network call (no tiles: frames per call) | 1 | 1 dbis, 14 dbisf | 10 frames through the full-size layers | 1 dbis, 15 dbisf (each tile keeps its own history) |
| `precision` | `"fp32"` or `"fp16"` (autocast) | fp32 | fp16 | dbis fp32, dbisf fp16 | dbis fp32, dbisf fp16 (on the CPU use fp32) |
| `compile` | `False`, `True` or a `torch.compile` mode, on the first call | the network | its heavy blocks | its propagation blocks (dbisf: the dynamic conv with max-autotune) | the network |
| `out` | `"float"` (float32, not clamped) or `"uint8"` (rounded as the benchmark) | float | float | float | float |

Turtle is causal: frame t is restored from blurry frame t and the history of the frames before it, so it also runs as
a stream, `out, state = net.step(frame, state)` (`state=None` at the first frame), with the same options.

A long clip can stay on the CPU: `restore` moves one window (or frame) at a time to the GPU and writes the output on
the device of `frames`. Frames are padded where a network needs it (BSSTNet: multiples of 16, at least 256) and the
padding is cropped. `net(x)` is the bare network (NAFNet: [B, 3, H, W]; BSSTNet: one window [B, T, 3, H, W]).

The converter checks the md5 of each checkpoint, reads it with `weights_only=True`, folds it and writes each model's
file with a JSON card. It compares the file's sha256 with the one recorded in `dbis/__init__.py`; another BLAS can
change the last bit of a folded bias, which the card reports. The hosted files are the ones this converter wrote.

dbisf-BSSTNet takes 18 GiB of GPU memory at 1280x720 (the authors' code 9.4 GiB, the first dbisf with 48-frame windows
36 GiB). On a smaller card give fewer patches per call, `net.restore(frames, batch=4)` for example; it changes only
float rounding.

## Training

`python -m dbis.train` ([`dbis/train.py`](dbis/train.py)) trains every model with one script: from the released
weights (a fine-tune, the default) or from scratch, on one GPU or several, on any folder of blurry and sharp frames.
A plan fitted to the machine is made once, and the training follows it:

```bash
python -m dbis.train dbisf-Turtle --plan --data DIR --out runs/turtle --cache runs/turtle/cache   # once, a minute or two
torchrun --nproc-per-node 8 -m dbis.train dbisf-Turtle --data DIR --out runs/turtle                # or python -m ... on one GPU
```

The download dialog on the site writes this as a script file for any model.

**Data** ([`dbis/data.py`](dbis/data.py)). The folder layout is found by itself: a blurry frame is an image whose path
has `blur`, `Blur`, `input_noise` or `input` in it, and its sharp frame is the same path with `sharp`, `Sharp`,
`target`, `GT` or `gt` there instead, so GoPro, REDS, BSD, DVD, RealBlur, GS-Blur and MIORe work as downloaded
(`python -m dbis.data find DIR` shows what it finds). The frames of one folder are one sequence; video models train on
clips of consecutive frames of one sequence. `--list` and `--exclude` keep or drop frames and sequences by name.
A training sample needs only a crop, but a PNG is decoded whole: 7 to 9 crops (blurry and sharp) per second and process
at 1920x1080, 17 to 21 at 1280x720. The cache (`python -m dbis.data cache DIR CACHE`, or the plan when decoding cannot
keep up) decodes every frame once into an uncompressed `.npy` file that is opened as a memory map, so a crop reads only
its rows: 198 crops per second and process at 1920x1080, 22 times the fastest decoder. `python -m dbis.data bench DIR`
times every reader on a machine.

**One recipe per model, the authors' own.** The numbers are those of each method's GoPro training config at the commit
we ported (`RECIPES` in `dbis/train.py` names the config file of each). A fine-tune from the released weights takes
10 % of the steps at 10 % of the learning rate unless `--steps` and `--lr` say otherwise.

| | NAFNet-64 | BSSTNet | DSTNet+ L | Turtle |
|---|---|---|---|---|
| crop, frames per clip | 256, 1 | 256, 24 | 256, 15 | 192, 5 |
| global batch | 64 | 8 | 8 | 16 |
| steps | 400k | 600k | 600k | 200k |
| AdamW lr, betas, weight decay | 1e-3, (0.9, 0.9), 1e-3 | 4e-4, (0.9, 0.99), 0 | 2e-4, (0.9, 0.999), 1e-4 | 4e-4, (0.9, 0.99), 0 |
| schedule | cosine to 1e-7 | 1000 warmup steps, cosine to 1e-7; lr x0.1 flow completion, x0.25 offsets, x0.5 soft split | cosine to 1e-7 | cosine to 1e-7 |
| loss | PSNR loss | L1 over all frames | Charbonnier + 0.1 x mean modulus of the rfft2 difference | L1 per frame |
| gradient-norm clip | 0.01 | 0.01 | 0.01 | none |
| kept fixed | | RAFT (its flows without gradients) | | |

What is the same for all, and was not in every original: bfloat16 autocast by default (NAFNet and DSTNet+ trained in
float32, BSSTNet and Turtle in float16 with a loss scaler; `--precision fp16` adds the scaler, `fp32` turns autocast off)
and one set of augmentations, the 8 flips and transposes chosen uniformly with the crop at the same place in every frame
of a clip and in both frames of a pair (`--reverse` also plays clips backwards; no original did). Each network's
`train_forward` is the function `restore` runs: checked on GoPro frames, NAFNet, BSSTNet and Turtle give the same
outputs bit for bit, DSTNet+ within 8e-7 (the dynamic convolution's rounding).

**Losses** ([`dbis/losses.py`](dbis/losses.py)): the training losses of the benchmark's methods, each as its authors'
code computes it and checked against that code; `--loss "l1_mean+0.1*fft_l1_full"` trains with any composition.

**The plan.** `--plan` measures, on one GPU of the machine, what the training will use:

- the largest batch per GPU that fits, by real training steps (forward, backward and the AdamW step), with and without
  activation checkpointing (each block of `net.train_checkpoint` recomputed in the backward pass), keeping the faster;
- bfloat16 where the GPU has it, else float16 with a loss scaler;
- with `--compile-probe`, whether `torch.compile` is faster;
- every frame reader on the data, and the data workers per GPU that keep up with the GPU, building the cache when
  decoding cannot.

It writes `OUT/plan.json`; the global batch stays the recipe's (gradient accumulation), so a plan changes the speed,
not the training. On one A100 80 GB, NAFNet-64 on GoPro: batch 64 in one step, bfloat16, the torchvision reader with 4
workers, 57.5 samples per second.

**Feeding the GPU.** After `torch.compile`, one A100 trains NAFNet-64 on about 106 crops per second, more than a few
PNG decoders give. Three ways round it, measured with 2 data workers on GoPro (crops of 256, pairs per second):

| Reader | Pairs per second | |
|---|---:|---|
| PNG (torchvision) | 42 | |
| PNG, `--echo 2` / `4` / `8` | 80 / 151 / 274 | every clip read feeds 2, 4 or 8 batches, each time with a new crop and flips |
| cache (`--cache`) | 557 | uncompressed `.npy` memory maps |
| `--reader ram` | 1,477 | every frame in memory (per GPU process) |
| `--reader gpu` | 74,000 | every frame on the GPU (GoPro: 10.8 GiB), the batch cut there in 0.86 ms, no data workers |

With PNG and 2 workers a 15-minute NAFNet-64 run makes 511 steps (the GPU busy 36 % of the time, GoPro 25.70 dB);
with `--echo 4` 1,465 steps (99 %, 26.28 dB). Echo factors up to 8 cost nothing we could measure (26.24 dB against
25.94 and 25.97 without echo, at the same number of steps). Two crops of one read never share a batch.

**Options that change the training** (off by default). Measured on NAFNet-64 from scratch, one A100, 15 minutes,
GoPro test PSNR (the benchmark's evaluation, 1,111 frames):

| Option | What it does | Steps | PSNR | With EMA |
|---|---|---:|---:|---:|
| (none, batch 64) | the recipe's batch | 1,480 | 26.16 ± 0.25 (11 runs) | ±0.04 |
| `--batch-per-gpu 8 --accum 1` | batch 8 | 9,101 | 26.98 | 27.41 |
| `--noise-every 10 --adapt-batch 8,64` | batch 8, raised with the gradient noise scale | 3,497 | 26.95 | 27.04 |
| `--shuffle perm` | random reshuffling: a new permutation of the clips every epoch | 1,481 | 26.16 | 26.10 |
| `--rho 2` / `--rho 4` | RHO-LOSS (Mindermann et al. 2022): train on the half / quarter of 2x / 4x candidates whose loss is highest relative to the released weights' loss | 1,054 / 821 | 26.35 / 25.78 | 26.30 / 26.12 |

- `--ema 0.99,0.999` keeps averages of the weights (`OUT/ema_<decay>.pt`, loadable like `last.pt`; the decay ramps
  as min(d, (1 + t) / (10 + t)), so after 1,500 steps every decay above 0.994 is the same). `--export-ema` exports the
  first average at the end. The average helps when the steps are many and noisy (batch 8: +0.43 dB), not at batch 64.
- `--noise-every N` measures the gradient noise scale B = tr(Σ) / |G|² (McCandlish et al. 2018, "An Empirical Model of
  Large-Batch Training") from the gradients of the two halves and of the whole batch, every N steps, into
  `OUT/noise.tsv`. Below B, doubling the batch halves the steps a result needs; above it, samples go to waste. On
  NAFNet-64 it grows from 1-3 at the start to 10-20 after 15 minutes, so early on the recipe's batch 64 spends most of
  its samples for nothing, and batch 8 wins. `--adapt-batch MIN,MAX` starts at MIN and raises the batch to the largest
  power of two not above the measured scale (after 3 measurements in a row, never down); the run above used an earlier,
  jumpier rule, which reached 64 after 9 minutes. The scale keeps growing over a full run, so these numbers say
  nothing yet about 400k steps.
- Runs with the same data and initial weights differ by up to 0.8 dB at this length (the GPU's nondeterministic
  kernels), so differences below about 0.5 dB in this table are noise.
- `--adapt-batch`, `--rho` and `--shuffle perm` need `--reader gpu`; `--noise-every` and `--adapt-batch` run on one GPU
  without gradient accumulation.

**Our table of settings** (`python -m dbis.train MODEL --sweep` -> [`dbis/train_configs.json`](dbis/train_configs.json),
which the plan starts from): for each model the recipe's crop and frames and smaller ones, in bfloat16, float16 and
float32, with and without checkpointing, the largest batch up to 64 on an A100 80 GB, the peak memory as fixed + per
sample, and the time per sample. At the recipe's crop, in bfloat16:

| Model | Crop, frames | Per sample | Per sample, checkpointing | Time per sample (checkpointing) | One sample fits in |
|---|---|---:|---:|---:|---:|
| NAFNet-64 | 256, 1 | 1.12 GiB | 0.30 GiB | 17 ms (22 ms) | 4 GB |
| DSTNet+ L | 256, 15 | 8.6 GiB | 4.1 GiB | 317 ms (299 ms) | 8 GB |
| Turtle | 192, 5 | 14.8 GiB | 1.2 GiB | 300 ms (317 ms) | 4 GB |
| BSSTNet | 256, 24 | 34.8 GiB | 8.5 GiB | 1256 ms (2279 ms) | 16 GB |

So with checkpointing every model trains with its own recipe on a 16 GB card (the last column: fixed + one sample
with checkpointing, with room for the CUDA context); only the time per step grows.

Output in `--out`: `plan.json`, `last.pt` (a stopped run resumes from it), `log.tsv`, `best.pt` (with `--val`: the best
validation PSNR, frames restored with `net.restore` and rounded to 8 bits as the benchmark scores them) and, at the end,
the weight files of the model in the stores of `dbis.MODELS` (`dbis-<source>.safetensors`, `dbisf-<source>.wpk`), which
`dbis.load(name, weights_dir=OUT)` reads.

## Layout of a method and its encoder

Every method has the same folder, `dbis/<method>/`:

```
dbis/<method>/
  __init__.py     credits and licenses; exports the network, its encoder and fold
  net.py          the full network (restore() comes from dbis/restore.py) and fold(), which turns the authors'
                  checkpoint into our weights
  encoder.py      the encoder: the full network subclasses it, so its weights keep their names and load on their own
  blocks/         the building blocks, one file per part
```

The encoder of a model loads alone from the model's weight file, without the rest of the network:

```python
enc = dbis.load_encoder("dbisf-NAFNet-64")   # or any other model
feats = enc(x)                              # x: [N, 3, H, W] in [0, 1] -> a list of feature maps, finest first
enc.feature_info                            # channels, reduction and source module of each (as timm's features_only)
```

| Model | Encoder | Features (channels at reduction) | Parameters |
|---|---|---|---:|
| NAFNet-64 | intro conv, the four encoder stages, the middle blocks | 64 at 1, 128 at 2, 256 at 4, 512 at 8, 1024 at 16 | 62.5 M of 67.8 M |
| BSSTNet | the per-frame encoder of BSST, before the temporal propagation | 64 at 1, 64 at 2, 192 at 4 | 1.9 M of 43.7 M |
| DSTNet+ L | the first conv, the Haar split and the high-frequency branch, before the propagation | 96 at 1, 96 (low band) and 288 (high bands) at 2 | 0.06 M of 14.1 M |
| Turtle | the input conv and the three encoder levels, which carry no history, and the last downsampling | 64 at 1, 128 at 2, 256 at 4, 512 at 8 | 9.0 M of 59.1 M |

NAFNet's encoder pads the input to a multiple of 16 as the network does; BSSTNet's needs H and W multiples of 4. Both
are the same modules with the same weights as in the full network (checked: equal features).

## What changed

**dbis-NAFNet-64**
- The network is [`dbis/nafnet/`](dbis/nafnet) (network, encoder, NAFBlock with TLC) instead of three files inside the
  basicsr package. Its import takes 6 ms instead of 1.6 s.
- The scale and shift of both LayerNorms of a block are folded into the next 1x1 conv, the residual scales beta and
  gamma into conv3 and conv5. The folding is exact up to float rounding and removes 216 of 664 tensors.
- TLC (Chu et al., ECCV 2022) averages the channel-attention input over a window 1.5 times the training crop. The
  authors find the window sizes by running a random image through the network when it is built; here they are
  computed from the training crop.
- The network is built on the meta device and takes the weights as they are read, so there is no random
  initialisation and no copy.

**dbisf-NAFNet-64**
- Fast TLC. Most of TLC's cost is the attention's 1x1 conv, which TLC applies to a full-resolution map in every block.
  The window mean is now taken on the map pooled into 2x2 to 8x8 cells (at least 12 cells per window). The 1x1 conv
  runs on that small map before the bilinear upsampling, which is the same function because both are linear and the
  upsampling weights sum to 1. Cost on GoPro: +0.003 dB; the authors' own fast TLC (`fast_imp`) costs −0.019 dB.
- Weights rounded per output channel to std(channel) / 48 and entropy coded with [`dbis/wpack.py`](dbis/wpack.py)
  (tier `qc`): 66 MB. The first dbisf used one step per tensor, std / 128, at 76 MB; one step per tensor at 67 MB
  (std / 64) costs −0.017 dB on 56 GoPro frames, one step per channel at 65 MB −0.006 dB.
- Together: 26.6 ms instead of 34.9 (−24 %), 0.7 ms above NAFNet without TLC, which is 0.63 dB worse on GoPro.

**dbis-BSSTNet**
- BSST, its RAFT optical flow and the authors' inference (flows on half-size frames, then BSST on 256 px patches with
  64 px overlap under fp16 autocast) are [`dbis/bsst/`](dbis/bsst), plain PyTorch, instead of the basicsr package
  with mmcv. With one patch per BSST call, as the authors, the flows, every patch and whole windows are bit for bit the
  authors' in fp16 and in fp32 (checked on two GoPro windows); on the four test sets dbis-BSSTNet gives the authors'
  outputs, black tiles included.
- The checkpoint holds modules that the forward pass never calls (8.3 M values); they are dropped, 175 MB instead of
  209 MB for both checkpoints. Index tables and coordinate grids are rebuilt once per shape, and the CPU syncs of the
  authors' code (a mirror check whose flag is never read, the nonzero() calls of the sparse attention) are gone.
- In fp16 eager a window takes 30.6 s instead of 34.9 (−12 %). `torch.compile` of the whole forward fails on this code
  (an AssertionError of PyTorch 2.10, "incorrect out shape after application of ViewMeta sequence"), so in the harness
  it runs eager and is 20 % slower than the authors' compiled code.

**dbisf-BSSTNet**
- 24-frame windows instead of 48: half the work for every output frame (the leaderboard's sliding window, emitted at
  position 2, now looks 21 frames ahead instead of 45). On the test sets this costs 0.014 dB on GoPro and 0.021 dB on
  DVD against 48-frame windows; 32-frame windows cost less (0.003 and 0.009 dB) but save less (table below).
- RAFT flows reused between windows. The sliding window moves by one frame, so the flows of all frame pairs but the
  newest are those of the previous window; RAFT computes every pair on its own, so this changes nothing but the batch
  size of its kernels. `net.restore()` reuses the pairs where its windows overlap.
- TF32 for the float32 matrix products: torchvision's deformable convolution runs in float32 inside autocast and its
  GEMMs, like RAFT's correlation, use full float32 under PyTorch's default flags. The sparse attention and the Swin
  window attention call `scaled_dot_product_attention` (the same function as the authors' matrix products and softmax).
- The heavy blocks compiled one by one (`net.restore(frames, compile=True)`: encoder, decoder, propagation backbones and offset
  convs, Swin reconstruction, fusion); the whole forward does not compile. 1.44 times faster in the harness (1.33 on a
  window without the flow cache), after about 3.5 minutes of compilation in torch's default mode.
- 14 patches per BSST call: a 720p window has 28 patches, so two calls instead of 28. Inside a call the recurrent
  parts (flow completion, the four propagation branches) run on all 14 patches at once and the feed-forward stages in
  groups of 4. The computation of each patch is the same; batched kernels only round differently.
- Weights rounded per output channel to std(channel) / 48 (tier `qc` of `dbis/wpack.py`): 42 MB, 4.9 times smaller
  than the two checkpoints.
- Patches that are not finite are redone in float32, or kept as the input (above). The check costs one sync per call.
- Together: 4.6 s per frame in the harness instead of 25.6 s for the authors' compiled code (5.6 times faster), 6.6 s
  instead of 34.9 s without compilation. The first dbisf of the same day (48-frame windows, patches in batches,
  eager) took 16.0 s.

What we tried for dbisf-BSSTNet. Time: one GoPro window on an A100, fp16 eager, against the first dbisf (16.1 s);
with the flow cache, the window after the first one. Below the bold row, every line is on top of TF32, the attention
call and the flow cache. Rule: the worst mean difference to the authors over the four test sets, on all frames and on
the frames without black tiles (it must stay above −0.05 dB).

| Change | Faster | Worst difference, dB | |
|---|---:|---:|---|
| TF32 for float32 matrix products | 1.09× | | |
| deformable convolution in float16 (torchvision) | 1.08× | | |
| deformable convolution as grid_sample + one float16 1x1 conv | 1.06× | | |
| `scaled_dot_product_attention` | 1.02× | | |
| TF32 + `scaled_dot_product_attention` | 1.12× | −0.027 | passes |
| + flow cache | 1.22× | −0.027 | passes |
| + 32-frame windows | 1.82× | −0.036 | passes |
| **+ 24-frame windows** | **2.44×** | **−0.034** | **dbisf** |
| patch overlap 24: 18 patches instead of 28 | 1.91× | −0.067 (GoPro) | fails |
| 32-frame windows, overlap 48: 24 patches | 2.12× | −0.041 | passes |
| 32-frame windows, overlap 24 / 64 (rows / columns): 21 patches | 2.39× | −0.046 | passes |
| 24-frame windows, 24 patches | 2.83× | −0.055 (REDS) | fails |
| 24-frame windows, 21 patches | 3.19× | −0.051 (DVD) | fails |
| 24-frame windows, heavy blocks compiled (in the harness) | 1.44× more | −0.034 | passes |
| channels_last convolutions | does not run with the patch code's views | | |

**dbis-DSTNetPlus-L**
- The network is [`dbis/dstnetplus/`](dbis/dstnetplus), plain PyTorch, instead of the basicsr package with CuPy. On the
  first 50-frame GoPro clip its outputs are bit for bit the authors' (float32, as the benchmark runs them).
- The authors apply the dynamic depthwise conv (a 3x3 kernel predicted for every pixel and channel) with a CuPy kernel
  that has no float16. Here it is nine `addcmul`. The kernel adds the products with fused multiply-adds; plain
  `addcmul` rounds twice, 1 unit in the last place per call, which the 50-frame recurrence grows to 1.4e-3. dbis forms
  the product in float64 and rounds the sum to float32 once, which matches the kernel bit for bit and costs 14 % of the
  time (3.45 s per frame in the harness against the authors' 3.01 s).
- The fixed Haar weights, which the authors keep as a parameter, are rebuilt in code; the weight file holds the rest.

**dbisf-DSTNetPlus-L**
- Float16 autocast, which the CuPy kernel prevented, and the dynamic conv with plain `addcmul`: 1.65 times faster.
- The propagation blocks (fusion, dynamic conv, residual blocks) compiled with `torch.compile`: 2.3 times faster
  than dbis on a 27-frame window.
- Only the emitted frame is computed (`net(x, keep=(0, 1))`). The leaderboard's sliding window emits its oldest frame
  and the forward propagation is causal, so one forward step instead of 27 gives the same output for that frame.
- The encoder folded into two convs. The first conv (3x3), the Haar split (2x2, stride 2) and the first 1x1 conv of the
  high bands are linear with no activation between them, so the low band and the high bands are each one 4x4
  stride-2 conv of the frame. The 96-channel full-resolution map (177 MB per 720p frame in float16) is never formed:
  the encoder of a 27-frame window takes 11 ms instead of 161 ms, and the high bands are made only for the emitted
  frame. In float32 the outputs stay within 2e-6 of the plain path.
- The propagation in channels_last, its dynamic conv compiled with max-autotune: one propagation step in 20.1 ms
  instead of 23.1 ms. Of these, the 25 residual blocks take 14.9 ms at 128 TFLOPS, the speed of a matrix multiply of
  the same size on the A100. In float16 the 28 steps of a window therefore cannot take less than about 0.42 s.
- Weights rounded per output channel to std(channel) / 128: 16 MB, 3.5 times smaller than the checkpoint. The step
  std / 48 of the other dbisf models costs 0.031 dB on GoPro for this 14 M-parameter network.
- Clips stay 50 frames. Shorter clips would be faster but cost too much (27 frames: −0.043 dB on GoPro, −0.073 dB on
  BSD; 10 frames: −0.24 dB on GoPro).
- Together: 0.58 s per frame in the harness instead of 3.01 s (5.2 times faster), 3.8 GiB of GPU memory instead of
  18.8 GiB, loading in 0.60 s instead of 2.78 s. The first dbisf (25.11, without the folded encoder, channels_last and
  max-autotune) took 0.76 s and 12.3 GiB.

What we tried for dbisf-DSTNetPlus-L. Time: one 27-frame GoPro window on an A100 against dbis (3.67 s); rule: the four
test sets with clips of 50 frames unless stated.

| Change | Faster | Worst difference, dB | |
|---|---:|---:|---|
| dynamic conv with plain `addcmul` (float32) | 1.11× | | |
| float16 autocast | 1.65× | | |
| float16, channels_last | 1.53× | | no gain |
| float16, propagation blocks compiled | 2.31× | | |
| only the emitted frame (keep), float16, compiled | 4.14× | | the same output for that frame |
| + the encoder folded into two convs | 5.80× | | the same maths |
| + the propagation in channels_last | 5.83× | | |
| + the dynamic conv compiled with max-autotune | 6.29× | −0.008 | **dbisf** (26.11) |
| CUDA graphs over a whole propagation step | | | no gain (0.5 %) |
| channels_last for the whole network | | | slower (the encoder) |
| fused dynamic conv: the kernel values made at the three low resolutions and upsampled inside the application, so the 864-channel kernel map is never written | | | slower: 9.5 ms compiled from PyTorch, 6.2 ms with a Triton kernel (a second Triton kernel was slower still), against 4.4 ms |
| float16, float16 weights (24 MB) | | −0.0001 | passes |
| float16, weights std / 128 (16 MB) | | −0.008 | weights of **dbisf** |
| float16, weights std / 48 (14 MB) | | −0.031 | passes, less margin |
| clips of 27 / 20 / 15 / 10 frames (float16 weights) | | −0.073 / −0.087 / −0.135 / −0.235 | fails |

**dbis-Turtle**
- The network is [`dbis/turtle/`](dbis/turtle) (network, encoder, blocks), plain PyTorch without einops and basicsr:
  the authors' `Turtle_t1` in its GoPro configuration. Only the current frame enters this configuration, so the
  previous blurry frame, which the authors' forward also takes, is not passed.
- The local attention mask of SAB (token pairs at L1 distance 4 or less on its 20x20 grid) is made once and kept on
  the GPU. The authors build it on the CPU with `torch.cdist` and copy it to the GPU in every call, 135 times per 720p
  frame. The caches of every tile stay on the GPU; the authors move them to the CPU and back after each frame.
- The authors' outputs bit for bit: the network alone over four steps (its output and all eight caches), and every
  frame of the four video test sets.
- 724 ms per frame instead of 761 ms in the same mode, 1.98 s instead of 2.24 s in fp16 without compilation.

**dbisf-Turtle**
- All tiles of a frame in one network call. Every tile keeps its own history, so this is the same computation with a
  larger batch: in float32 2.0 s per frame instead of 4.8 s, the output values within 2e-3 of the authors' (76 to 81
  dB between the two).
- Float16 autocast and `torch.compile`: 0.57 s per frame with the authors' 45 tiles, within 0.006 dB of the authors
  on every set (with dbisf's rounded weights). SAB's top-5 and local masks are applied in one product, the same values.
- 15 tiles of 320 px with 80 px overlap at 1280x720 (6 at 640x480) instead of 45 with 192 px (12). The authors'
  tiling averages 5 predictions per pixel and costs three times the compute; dbisf averages 1.7. This is all of
  dbisf's difference: −0.028 dB on GoPro and REDS, −0.021 on BSD, −0.006 on DVD.
- Weights rounded per output channel to std(channel) / 128: 68 MB instead of 237 MB. The step std / 48 (58 MB) fails:
  −0.067 dB on BSD.
- Together: 199 ms per frame in the harness instead of 761 ms (3.8 times faster; 24 times the authors' code in
  float32), 6.4 GiB of GPU memory instead of 7.9 GiB.

What we tried for dbisf-Turtle. Time: 30 consecutive GoPro frames on an A100, one frame per step (dbis: 4.78 s per
frame); rule: the four test sets.

| Change | Per 720p frame | Worst difference, dB | |
|---|---:|---:|---|
| all 45 tiles in one call (float32) | 2.02 s | | |
| float16 autocast | 1.19 s | −0.001 | |
| float16, compiled (mode default) | 571 ms | −0.001 | |
| float16, compiled with max-autotune | 534 ms | | 59 minutes of compilation |
| float16, compiled, channels_last or cudnn.benchmark | 570 ms | | no gain |
| float16, compiled, 45 tiles, weights std / 128 | 577 ms (harness) | +0.006 | |
| 18 tiles (overlap 128), weights std / 128 | 317 ms | −0.023 | passes; 18 tiles take 1.6 times as long as 15 at every batch size |
| 15 tiles (overlap 64) | 196 ms | −0.038 | passes, less margin |
| 15 tiles (overlap 80), weights std / 128 | 199 ms (harness) | −0.028 | **dbisf** |
| 15 tiles (overlap 64), weights std / 48 | | −0.067 | fails |
| 12 tiles | about 165 ms | −0.220 | fails |
| whole frames (the authors' do_patched=False) | | −1.09 (authors' code) | fails; does not compile in this env |

**Credits.** BSSTNet (Zhang, Xie and Yao, CVPR 2024; MIT License stated in its README) reuses code of ProPainter
(Zhou et al., ICCV 2023; S-Lab License 1.0, non-commercial use only) for its sparse transformer and flow completion,
of Shift-Net (Li et al., CVPR 2023), of RAFT (Teed and Deng, ECCV 2020; BSD 3-Clause) and of BasicVSR++ and RVRT.
[`dbis/bsst/`](dbis/bsst) re-implements these parts; its `__init__.py` lists what comes from where, and the header of
every file in `blocks/` names its source and license.

DSTNet+ (Pan, Sun, Xu, Dong and Tang, TPAMI 2025; Apache License 2.0) is re-implemented in [`dbis/dstnetplus/`](dbis/dstnetplus);
the CuPy kernel of its dynamic conv is replaced by PyTorch ops.

Turtle (Ghasemabadi, Janjua, Salameh and Niu, NeurIPS 2024; MIT License, Copyright (c) 2024 Huawei Technologies Co.,
Ltd.) is re-implemented in [`dbis/turtle/`](dbis/turtle).

Not in the leaderboard yet: dbis and dbisf are not rows of the tables.
