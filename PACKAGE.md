# deblurring-is-solved

Motion deblurring networks in plain PyTorch, from the benchmark
[deblurring is solved](https://deblurring.io/) ([code](https://github.com/illaitar/deblurring-is-solved)).
The package is `dbis`. Every model has the same calls, `dbis.load(name)` and `net.restore(frames)`, and its weight
file comes from Hugging Face on first use, checked by sha256.

- **dbis-&lt;method&gt;**: our code and weight file, the same outputs as the authors' code.
- **dbisf-&lt;method&gt;**: fast and light: a shorter run time and a smaller file, at most 0.05 dB below the authors'
  mean PSNR on every test set of the benchmark.

```bash
pip install deblurring-is-solved           # BSSTNet: pip install "deblurring-is-solved[bsst]" (torchvision)
python -m dbis.run dbisf-NAFNet-64 blurry.png sharp.png          # an image
python -m dbis.run dbisf-Turtle blurry.mp4 sharp.mp4             # a video file (ffmpeg on PATH) or a folder of frames
```

```python
import dbis
net = dbis.load("dbisf-NAFNet-64")      # eval mode, on the GPU; the weight file is fetched once into ~/.cache/dbis
out = net.restore(frames)               # frames [T, 3, H, W], [B, T, 3, H, W] or [3, H, W], uint8 or float in [0, 1]
out = net.restore(frames, tile=512, precision="fp16", out="uint8")
enc = dbis.load_encoder("dbisf-NAFNet-64")   # the encoder alone: a list of feature maps
```

The paper: [Deblurring Is Solved: An Open Framework for Making Motion Deblurring Reproducible and Accessible](https://arxiv.org/abs/2612.10878) (arXiv:2612.10878).

## Models

All are the authors' GoPro-trained checkpoints. PSNR: the 1,111 GoPro test frames; time: one A100, 1280x720, batch 1.

| Model | Method | File | GoPro PSNR, dB | Per frame | Terms |
|---|---|---:|---:|---:|---|
| [`dbis-NAFNet-64`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-NAFNet-64) / [`dbisf-NAFNet-64`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-NAFNet-64) | NAFNet (ECCV 2022) | 271 / 66 MB | 33.7103 / 33.7041 | 33.5 / 26.6 ms | MIT |
| [`dbis-BSSTNet`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-BSSTNet) / [`dbisf-BSSTNet`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-BSSTNet) | BSSTNet (CVPR 2024), video | 175 / 42 MB | 35.9662 / 35.9425 | 30.6 / 4.6 s | MIT; RAFT BSD-3-Clause |
| [`dbis-DSTNetPlus-L`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-DSTNetPlus-L) / [`dbisf-DSTNetPlus-L`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-DSTNetPlus-L) | DSTNet+ L (TPAMI 2025), video | 56 / 16 MB | 35.7078 / 35.6999 | 3.45 / 0.58 s | Apache 2.0 |
| [`dbis-Turtle`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Turtle) / [`dbisf-Turtle`](https://huggingface.co/Illaitar/dbisf/tree/main/dbisf-Turtle) | Turtle (NeurIPS 2024), video | 236 / 68 MB | 34.5598 / 34.5316 | 724 / 199 ms | MIT |
| [`dbis-Concertormer`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Concertormer), [`dbis-Concertormer-lite`](https://huggingface.co/Illaitar/dbis/tree/main/dbis-Concertormer-lite) | Concertormer (ICCV 2025) | 202, 116 MB | the authors' outputs | | MIT |

The weight files are in two Hugging Face repositories, [Illaitar/dbis](https://huggingface.co/Illaitar/dbis) for dbis and
[Illaitar/dbisf](https://huggingface.co/Illaitar/dbisf) for dbisf, each model in a folder
named as the model, and `dbis.load` fetches only that model's file. Each weight file keeps the terms of the checkpoint it is made from (the LICENSE.md of its folder); cite the
method's paper when you use it. `python -m dbis.convert` makes the files from the authors' checkpoints instead.

<!-- ports:begin -->

And 383 more models of 99 methods (01.12; numbers in [DBIS.md](https://github.com/illaitar/deblurring-is-solved/blob/main/DBIS.md)). 81 of them are for non-commercial use only and 86 come from repositories that state no license: the column Terms says which.

| Method | Models | Terms |
|---|---|---|
| AdaIR (ICLR 2025) | `dbis-AdaIR` | MIT |
| AdaRevD (CVPR 2024) | `dbis-AdaRevD-B`, `dbis-AdaRevD-Btiled`, `dbis-RevD-S`, `dbisf-AdaRevD-B`, `dbisf-AdaRevD-Btiled`, `dbisf-RevD-S` | **non-commercial**: Academic Public License, non-commercial |
| ALGNet (ACM MM 2024) | `dbis-ALGNet`, `dbis-ALGNetTLC`, `dbis-ALGNet-RealBlur`, `dbis-ALGNetTLC-RealBlur`, `dbisf-ALGNet`, `dbisf-ALGNetTLC` | Apache-2.0 |
| BaryIR (TPAMI 2026) | `dbis-BaryIR` | MIT |
| BasicVSR++ (CVPR 2022) | `dbis-BasicVSRPlusPlus`, `dbis-BasicVSRPlusPlus-DVD`, `dbisf-BasicVSRPlusPlus`, `dbis-SelfHVD-HVD` | Apache-2.0 |
| BioIR (NeurIPS 2025) | `dbis-BioIR`, `dbis-BioIR-UniMotionDeblur` | MIT; Apache-2.0 |
| CATF (Sensors 2026) | `dbis-CATF-DVD`, `dbis-CATF-BSD1`, `dbis-CATF-BSD3` | **no license stated** |
| CDVD-TSP (CVPR 2020) | `dbis-CDVD-TSP`, `dbis-CDVD-TSP-DVD`, `dbis-CDVD-TSPNL`, `dbis-CDVD-TSPNL-BSD1`, `dbis-CDVD-TSPNL-DVD`, `dbisf-CDVD-TSP`, `dbisf-CDVD-TSPNL` | MIT |
| ChaIR (Knowledge-Based Systems 2023) | `dbis-ChaIR`, `dbisf-ChaIR` | MIT |
| Concertormer (ICCV 2025) | `dbisf-Concertormer`, `dbisf-Concertormer-lite`, `dbisf-Concertormer-TLC`, `dbisf-Concertormer-lite-TLC` | MIT |
| ConvIR-L (IEEE TPAMI 2024) | `dbis-ConvIR-L`, `dbis-ConvIR-L-RSBlur`, `dbisf-ConvIR-L` | MIT |
| DA-CLIP (IR-SDE ConditionalUNet, universal 10-degradation model) (ICLR 2024) | `dbis-DA-CLIP` | MIT |
| DA-RCOT (IEEE TPAMI 2025) | `dbis-DA-RCOT` | MIT |
| DATPRL-IR (ICLR 2026) | `dbis-DATPRL-IR` | MIT |
| DBGAN (CVPR 2020) | `dbis-DBGAN` | **no license stated** |
| DBN (CVPR 2017) | `dbis-DBN-DVD` | MIT |
| DeblurDiNAT (arXiv 2024) | `dbis-DeblurDiNAT-L`, `dbisf-DeblurDiNAT-L` | MIT |
| DeblurGAN-v2 (ICCV 2019) | `dbis-DeblurGANv2-Inception`, `dbis-DeblurGANv2-MobileNet`, `dbis-DeblurGANv2-MobileNet_bnfix`, `dbisf-DeblurGANv2-Inception`, `dbisf-DeblurGANv2-MobileNet`, `dbisf-DeblurGANv2-MobileNet_bnfix` | BSD-3-Clause |
| DeepDeblur (CVPR 2017) | `dbis-DeepDeblur`, `dbis-DeepDeblur-REDS`, `dbis-DeepDeblur-GoProREDS`, `dbisf-DeepDeblur`, `dbisf-DeepDeblur-GoProREDS` | MIT |
| DeepRFT (arXiv 2111.11745v1, 2021) | `dbis-DeepRFT-S`, `dbis-DeepRFT-Swin`, `dbis-DeepRFT`, `dbis-DeepRFTwin`, `dbis-DeepRFTPlus`, `dbis-DeepRFTPluswin`, `dbis-DeepRFTPlus-GoProRealBlurJ`, `dbis-DeepRFTPluswin-GoProRealBlurJ`, `dbis-DeepRFTPlus-RealBlurJ`, `dbis-DeepRFTPluswin-RealBlurJ`, `dbis-DeepRFTPlus-RealBlurR`, `dbis-DeepRFTPluswin-RealBlurR`, `dbisf-DeepRFT-S`, `dbisf-DeepRFT-Swin`, `dbisf-DeepRFT`, `dbisf-DeepRFTwin`, `dbisf-DeepRFTPlus`, `dbisf-DeepRFTPluswin`, `dbisf-DeepRFTPlus-GoProRealBlurJ`, `dbisf-DeepRFTPluswin-GoProRealBlurJ`, `dbis-DeepRFT-UniMotionDeblur` | **non-commercial**: Academic Public License, non-commercial; Apache-2.0 |
| DeMoE (arXiv 2025 (2508.06228)) | `dbis-DeMoE-AIOBlur`, `dbis-DeMoE-synthGM-AIOBlur` | **non-commercial**: CC BY-NC-SA 4.0, non-commercial |
| DFPIR (CVPR 2025) | `dbis-DFPIR` | **no license stated** |
| DGUNet (CVPR 2022) | `dbis-DGUNet`, `dbis-DGUNet-plus`, `dbisf-DGUNet`, `dbisf-DGUNet-plus` | **no license stated** |
| DiffIR (ICCV 2023) | `dbis-DiffIR`, `dbisf-DiffIR` | Apache-2.0 |
| DiffUIR (CVPR 2024) | `dbis-DiffUIR-L` | MIT |
| DMPHN (CVPR 2019) | `dbis-DMPHN-1-2-4`, `dbisf-DMPHN-1-2-4` | **no license stated** |
| DSTNet (CVPR 2023) | `dbis-DSTNet`, `dbis-DSTNet-BSD1`, `dbis-DSTNet-DVD`, `dbisf-DSTNet` | MIT |
| DSTNet+ base (TPAMI 2025) | `dbis-DSTNetPlus-base`, `dbis-DSTNetPlus-base-BSD2`, `dbis-DSTNetPlus-base-DVD`, `dbis-DSTNetPlus-L-BSD2`, `dbis-DSTNetPlus-L-DVD`, `dbisf-DSTNetPlus-base` | Apache-2.0 |
| EAMamba (ICCV 2025) | `dbis-EAMamba`, `dbisf-EAMamba` | **no license stated** |
| EDVR-L (deblur) (CVPR Workshops 2019) | `dbis-EDVR-REDS` | Apache-2.0 |
| ESTRNN (ECCV 2020) | `dbis-ESTRNN-GoPro`, `dbis-ESTRNN-BSD2`, `dbis-ESTRNN-REDS-ours`, `dbisf-ESTRNN-GoPro` | MIT |
| EVSSM (CVPR 2025) | `dbis-EVSSM`, `dbis-EVSSM-RealBlurJ`, `dbis-EVSSM-RealBlurR`, `dbisf-EVSSM`, `dbis-EVSSM-UniMotionDeblur` | MIT; Apache-2.0 |
| F-NAFNet (AAAI 2023) | `dbis-FNAFNet-32`, `dbis-FNAFNet-64` | **non-commercial**: Academic Public License, non-commercial |
| FFTformer (CVPR 2023) | `dbis-FFTformer`, `dbis-FFTformer-RealBlurJ`, `dbis-FFTformer-RealBlurR`, `dbis-IDBlau-FFTformer`, `dbis-IDBlau-FFTformer-RealBlurJ`, `dbis-IDBlau-FFTformer-RealBlurR`, `dbisf-FFTformer`, `dbisf-IDBlau-FFTformer` | MIT; **no license stated** |
| FGST (ICML 2022) | `dbis-FGST`, `dbis-FGST-DVD`, `dbisf-FGST` | Apache-2.0 |
| FMIMO-UNet (AAAI 2023) | `dbis-F-MIMO-S`, `dbis-F-MIMO-Stiled`, `dbis-F-MIMO`, `dbis-F-MIMOtiled`, `dbis-F-MIMO-RealBlurJ`, `dbis-F-MIMOtiled-RealBlurJ`, `dbis-F-MIMO-RealBlurR`, `dbis-F-MIMOtiled-RealBlurR`, `dbis-F-MIMOPlus`, `dbis-F-MIMOPlustiled`, `dbis-F-MIMOPlus-RealBlurJ`, `dbis-F-MIMOPlustiled-RealBlurJ`, `dbis-F-MIMOPlus-RealBlurR`, `dbis-F-MIMOPlustiled-RealBlurR`, `dbisf-F-MIMO-S`, `dbisf-F-MIMO-Stiled`, `dbisf-F-MIMO`, `dbisf-F-MIMOtiled`, `dbisf-F-MIMOPlus`, `dbisf-F-MIMOPlustiled` | **non-commercial**: Academic Public License, non-commercial |
| FSNet (TPAMI 2024) | `dbis-FSNet`, `dbisf-FSNet` | MIT |
| Ghost-DeblurGAN (IROS 2022) | `dbis-Ghost-DeblurGAN`, `dbisf-Ghost-DeblurGAN` | MIT |
| GRL (CVPR 2023) | `dbis-GRL-B`, `dbis-GRL-Btiled`, `dbisf-GRL-B`, `dbisf-GRL-Btiled`, `dbis-GRL-B-RealBlurJ`, `dbis-GRL-Btiled-RealBlurJ`, `dbis-GRL-B-RealBlurR`, `dbis-GRL-Btiled-RealBlurR` | MIT |
| HI-Diff (NeurIPS 2023) | `dbis-HI-Diff`, `dbis-HI-Diff-RealBlurJ`, `dbis-HI-Diff-RealBlurR`, `dbisf-HI-Diff` | Apache-2.0 |
| HINet (CVPR Workshops 2021) | `dbis-HINet`, `dbis-HINet-REDSjpeg`, `dbisf-HINet` | MIT |
| HOGformer (arXiv 2025) | `dbis-HOGformer` | MIT |
| InstructIR (ECCV 2024) | `dbis-InstructIR-7D` | MIT |
| IR-SDE (ICML 2023) | `dbis-IR-SDE`, `dbisf-IR-SDE` | MIT |
| IRNeXt (ICML 2023) | `dbis-IRNeXt`, `dbis-IRNeXt-N16`, `dbisf-IRNeXt`, `dbisf-IRNeXt-N16` | MIT |
| LaKDNet (arXiv 2023 (2302.02234)) | `dbis-LaKDNet-S`, `dbis-LaKDNet-S-RealBlurJ`, `dbis-LaKDNet-S-RealBlurR`, `dbis-LaKDNet-L`, `dbis-LaKDNet-L-RealBlurJ`, `dbis-LaKDNet-L-RealBlurR`, `dbisf-LaKDNet-S`, `dbisf-LaKDNet-L` | AGPL-3.0 |
| LoFormer (ACM MM 2024) | `dbis-LoFormer-L`, `dbis-LoFormer-L-RealBlurJ`, `dbis-LoFormer-L-RealBlurR`, `dbisf-LoFormer-L`, `dbis-LoFormer-L-UniMotionDeblur`, `dbis-LoFormer-Ltiled-UniMotionDeblur` | **non-commercial**: Academic Public License, non-commercial; Apache-2.0 |
| M3SNet (arXiv 2305.05146, 2023) | `dbis-M3SNet-32`, `dbis-M3SNet-32-TLC`, `dbis-M3SNet-64`, `dbis-M3SNet-64-TLC`, `dbisf-M3SNet-32`, `dbisf-M3SNet-32-TLC`, `dbisf-M3SNet-64`, `dbisf-M3SNet-64-TLC` | **non-commercial**: Academic Public License, non-commercial |
| MaIR (CVPR 2025) | `dbis-MaIR`, `dbisf-MaIR` | **no license stated** |
| MAXIM (CVPR 2022) | `dbis-MAXIM-3S`, `dbis-MAXIM-3S-REDSjpeg`, `dbis-MAXIM-3S-RealBlurJ`, `dbis-MAXIM-3S-RealBlurR`, `dbisf-MAXIM-3S` | Apache-2.0 |
| MemDeblur (CVPR 2022) | `dbis-MemDeblur`, `dbisf-MemDeblur` | MIT |
| MIMO-UNet (ICCV 2021) | `dbis-MIMO-UNet`, `dbis-MIMO-UNetPlus`, `dbis-MIMO-UNetPlus-RealBlur`, `dbis-IDBlau-MIMO-UNetPlus`, `dbis-IDBlau-MIMO-UNetPlus-RealBlurJ`, `dbis-IDBlau-MIMO-UNetPlus-RealBlurR`, `dbisf-MIMO-UNet`, `dbisf-MIMO-UNetPlus`, `dbisf-IDBlau-MIMO-UNetPlus`, `dbis-MIMO-UNet-UniMotionDeblur` | **no license stated**; Apache-2.0 |
| MIRAGE (ICLR 2026) | `dbis-MIRAGE-S`, `dbis-MIRAGE-T` | MIT |
| MISCFilter (CVPR 2024) | `dbis-MISCFilter`, `dbis-MISCFiltertiled`, `dbis-MISCFilter-RealBlurJ`, `dbis-MISCFiltertiled-RealBlurJ`, `dbis-MISCFilter-RealBlurR`, `dbis-MISCFiltertiled-RealBlurR`, `dbisf-MISCFilter`, `dbisf-MISCFiltertiled` | MIT |
| MLWNet (CVPR 2024) | `dbis-MLWNet-B`, `dbis-MLWNet-BTLC`, `dbis-MLWNet-B-RealBlurJ`, `dbis-MLWNet-BTLC-RealBlurJ`, `dbis-MLWNet-B-RealBlurR`, `dbis-MLWNet-BTLC-RealBlurR`, `dbisf-MLWNet-B`, `dbisf-MLWNet-BTLC` | MIT |
| MMP-RNN (ECCV 2022) | `dbis-MMP-RNN-GoPro`, `dbis-MMP-RNN-BSD2`, `dbis-MMP-RNN-REDSours`, `dbisf-MMP-RNN-GoPro` | MIT |
| MoCE-IR (CVPR 2025) | `dbis-MoCE-IR`, `dbis-MoCE-IR-S`, `dbis-MoCE-IR-UniMotionDeblur` | **non-commercial**: CC BY-NC-SA 4.0, non-commercial; Apache-2.0 |
| Motion-ETR (TPAMI 2021) | `dbis-Motion-ETR`, `dbisf-Motion-ETR` | **no license stated** |
| MPRNet (CVPR 2021) | `dbis-MPRNet`, `dbisf-MPRNet` | **non-commercial**: Academic Public License, non-commercial |
| MSDI-Net (ECCV 2022) | `dbis-MSDI-Net`, `dbis-MSDI-Nettiled`, `dbisf-MSDI-Net`, `dbisf-MSDI-Nettiled` | **no license stated** |
| MSFS-Net (IEEE TCSVT 2023) | `dbis-MSFS-Net`, `dbis-MSFS-Net-RealBlurJ`, `dbis-MSFS-Net-RealBlurR`, `dbis-MSFS-NetTLC`, `dbis-MSFS-NetTLC-RealBlurJ`, `dbis-MSFS-NetTLC-RealBlurR`, `dbisf-MSFS-Net`, `dbisf-MSFS-NetTLC` | Apache-2.0 |
| MSSNet (ECCV Workshops 2022) | `dbis-MSSNet`, `dbis-MSSNet-small`, `dbis-MSSNet-RealBlurJ`, `dbis-MSSNet-RealBlurR`, `dbisf-MSSNet`, `dbisf-MSSNet-small` | **no license stated** |
| MT-RNN (ECCV 2020) | `dbis-MT-RNN`, `dbisf-MT-RNN` | **no license stated** |
| MVSSM (CVPR 2026 Findings) | `dbis-MVSSM`, `dbis-MVSSM-BSD`, `dbis-MVSSM-DVD`, `dbis-MVSSM-L`, `dbis-MVSSM-L-BSD`, `dbis-MVSSM-L-DVD`, `dbisf-MVSSM`, `dbisf-MVSSM-L` | MIT |
| NAFNet (ECCV 2022) | `dbis-NAFNet`, `dbis-NAFNet64plain`, `dbis-NAFNet32`, `dbis-NAFNet32plain`, `dbis-DCPT-NAFNet`, `dbis-NAFNet64plain-REDSjpeg`, `dbis-NAFNet-REDSjpeg`, `dbis-NAFNet64plain-UniMotionDeblur`, `dbis-NAFNet-UniMotionDeblur` | MIT; **no license stated**; Apache-2.0 |
| NAFNet+ORNet (CVPR 2026) | `dbis-NAFNetPlusORNet` | **no license stated** (no license stated; MIT) |
| PromptIR + DCPT pre-training (ICLR 2025 (DCPT); NeurIPS 2023 (PromptIR)) | `dbis-DCPT-PromptIR`, `dbis-PromptIR-UniMotionDeblur` | **no license stated**; Apache-2.0 |
| ProRes (arXiv 2306.13653 (2023)) | `dbis-ProRes` | MIT |
| PSS-NSC (CVPR 2019) | `dbis-PSS-NSC`, `dbisf-PSS-NSC` | **no license stated** |
| PVDNet (ACM TOG 2021) | `dbis-PVDNet`, `dbis-PVDNet-DVD`, `dbisf-PVDNet` | AGPL-3.0 |
| R2R (CVPR 2026) | `dbis-R2R`, `dbis-R2R-TLC` | **no license stated** |
| RAM++ (arXiv 2509.12039 (2025)) | `dbis-RAMPlusPlus` | **non-commercial**: Pi-Lab License 1.0, non-commercial; Apache-2.0 |
| RealVDeblur (arXiv 2026 (2607.20628)) | `dbis-RealVDeblur-OmniBlur` | **no license stated** (no license stated; Apache-2.0) |
| RestoreVAR (ICLR 2026) | `dbis-RestoreVAR` | **no license stated** |
| Restormer (CVPR 2022) | `dbis-Restormer`, `dbis-IDBlau-Restormer`, `dbis-IDBlau-Restormer-RealBlurJ`, `dbis-IDBlau-Restormer-RealBlurR`, `dbis-DCPT-Restormer`, `dbisf-Restormer`, `dbisf-IDBlau-Restormer` | MIT; **no license stated** |
| RNN-MBP (AAAI 2022) | `dbis-RNN-MBP`, `dbisf-RNN-MBP` | **no license stated** |
| RT-Focuser (arXiv 2025) | `dbis-RT-Focuser`, `dbisf-RT-Focuser` | MIT |
| RT-VDBLR (Pacific Graphics 2022) | `dbis-RealTimeVDBLR`, `dbis-RealTimeVDBLR-DVD`, `dbis-RealTimeVDBLR-REDS`, `dbisf-RealTimeVDBLR` | AGPL-3.0 |
| RVRT (NeurIPS 2022) | `dbis-rvrt`, `dbis-rvrt-DVD`, `dbisf-rvrt` | **non-commercial**: CC BY-NC 4.0, non-commercial |
| SFNet (ICLR 2023) | `dbis-SFNet`, `dbis-SFNetTLC`, `dbisf-SFNet` | MIT |
| Shift-Net+ (CVPR 2023) | `dbis-Shift-NetPlus`, `dbis-Shift-NetPlus-DVD`, `dbisf-Shift-NetPlus` | **no license stated** |
| ShuffleFormer (ICML 2023) | `dbis-ShuffleFormer`, `dbis-ShuffleFormertiled`, `dbis-ShuffleFormerr1`, `dbisf-ShuffleFormer`, `dbisf-ShuffleFormertiled`, `dbisf-ShuffleFormerr1` | **no license stated** |
| SIUN (IEEE Access 2020) | `dbis-SIUN`, `dbisf-SIUN` | **no license stated** |
| SLAIR (None) | `dbis-SLAIR` | MIT |
| StarIR (not stated in the repo) | `dbis-StarIR`, `dbis-StarIR-TLC`, `dbisf-StarIR`, `dbisf-StarIR-TLC` | MIT |
| STDAN (ECCV 2022) | `dbis-STDAN`, `dbis-STDANetPP`, `dbis-STDANetPPtiled`, `dbis-STDAN-BSD2`, `dbis-STDANetPP-BSD2`, `dbis-STDANetPPtiled-BSD2`, `dbis-STDAN-DVD`, `dbis-STDANetPP-DVD`, `dbis-STDANetPPtiled-DVD`, `dbisf-STDAN`, `dbisf-STDANetPP`, `dbisf-STDANetPPtiled` | MIT |
| Stoformer (NeurIPS 2022) | `dbis-Stoformer`, `dbis-Stoformertiled`, `dbisf-Stoformer`, `dbisf-Stoformertiled` | **no license stated** |
| Stripformer (ECCV 2022) | `dbis-Stripformer`, `dbis-Stripformer-RealBlurJ`, `dbis-Stripformer-RealBlurR`, `dbis-IDBlau-Stripformer`, `dbis-IDBlau-Stripformer-RealBlurJ`, `dbis-IDBlau-Stripformer-RealBlurR`, `dbisf-Stripformer`, `dbisf-IDBlau-Stripformer` | **non-commercial**: MIT-style, non-commercial; **no license stated** |
| SwinIR (DCPT all-in-one pre-training) (ICLR 2025) | `dbis-DCPT-SwinIR` | **no license stated** |
| TSRN-RTVD (arXiv 2026) | `dbis-TSRN-RTVD`, `dbisf-TSRN-RTVD` | BSD-3-Clause |
| TUR (TransWeather) (AAAI 2025) | `dbis-TUR-TransWeather` | weights CC BY 4.0 (code: no license stated) |
| UFPNet (CVPR 2023) | `dbis-UFPNet`, `dbis-UFPNet-RealBlurJ`, `dbis-UFPNet-RealBlurR`, `dbis-UFPNetTLC`, `dbis-UFPNetTLC-RealBlurJ`, `dbis-UFPNetTLC-RealBlurR` | **no license stated** |
| UniDeblur (DeepRFTv3) (arXiv 2610.12941 (2026)) | `dbis-UniDeblur-B-k3-UniMotionDeblur`, `dbis-UniDeblur-B-k123-UniMotionDeblur`, `dbis-UniDeblur-L-k3-UniMotionDeblur`, `dbis-UniDeblur-L-k123-UniMotionDeblur` | weights: Apache-2.0 |
| VDTR (IEEE TCSVT 2022) | `dbis-VDTR`, `dbis-VDTR-BSD2`, `dbis-VDTR-DVD`, `dbisf-VDTR` | MIT |
| VLU-Net (CVPR 2025) | `dbis-VLU-Net` | **no license stated** |
| VRNN (Pattern Recognition 2023) | `dbisf-VRNN` | **no license stated** |
| VRT (IEEE TIP 2024 (arXiv 2201.12288)) | `dbis-VRT`, `dbis-VRT-DVD`, `dbis-VRT-REDS` | **non-commercial**: CC BY-NC 4.0, non-commercial |
| X-Restormer (ECCV 2024) | `dbis-X-Restormer`, `dbisf-X-Restormer` | MIT |
| XYScanNet (CVPR 2025 Workshops (NTIRE)) | `dbis-XYScanNet`, `dbis-XYScanNet-RealBlurJ`, `dbis-XYScanNet-RealBlurR`, `dbisf-XYScanNet` | **non-commercial**: MIT-style, non-commercial |

<!-- ports:end -->

## Training

One script for every model: the authors' recipe, a plan fitted to the machine once (the largest batch that fits,
precision, activation checkpointing, `torch.compile`, the frame reader and data workers), then the training:

```bash
python -m dbis.train dbisf-NAFNet-64 --plan --data DIR --out runs/naf      # once per machine
python -m dbis.train dbisf-NAFNet-64 --data DIR --out runs/naf             # or: torchrun --nproc-per-node 8 -m dbis.train ...
```

The layout of DIR is found by itself (GoPro, REDS, BSD, DVD, RealBlur, GS-Blur, MIORe as downloaded). Options:
the training losses of the methods (`--loss`), weight averages (`--ema`), the gradient noise scale and a batch that
follows it (`--noise-every`, `--adapt-batch`), data echoing (`--echo`), frames held in memory or on the GPU
(`--reader ram|gpu`). What each does and what it measured: [DBIS.md](https://github.com/illaitar/deblurring-is-solved/blob/main/DBIS.md).

Requires Python 3.9+ and PyTorch; numpy, safetensors, zstandard and pillow come with the package.

## Citation

```bibtex
@misc{alutis2026deblurring,
  title         = {Deblurring Is Solved: An Open Framework for Making Motion Deblurring Reproducible and Accessible},
  author        = {Alutis, Nikita and Chistov, Egor and Vatolin, Dmitriy},
  year          = {2026},
  eprint        = {2612.10878},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.10878}
}
```

## License

Our code is under the MIT License. The networks re-implement their authors' code and keep its terms, listed per
folder in NOTICE: MIT (NAFNet, Concertormer, Turtle, BSSTNet), Apache 2.0 (DSTNet+), BSD 3-Clause (RAFT in
BSSTNet), and the S-Lab License 1.0 for the three ProPainter blocks that BSSTNet reuses, which allows only
non-commercial use.
