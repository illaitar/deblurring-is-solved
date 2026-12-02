# deblurring is solved: motion deblurring leaderboards (2026-12-02)

Every released checkpoint of a motion deblurring method, one protocol, one A100. Full tables: https://illaitar.github.io/deblurring-is-solved/leaderboard/index.html

## GoPro (top 20 of 291)

| # | Method | Variant | Trained on | PSNR | SSIM | LPIPS | Latency |
|---|---|---|---|---|---|---|---|
| 1 | BSSTNet | clip | GoPro | 35.97 | 0.966 | 0.057 | 25.5 s |
| 2 | DSTNet+ L | clip,large | GoPro | 35.71 | 0.964 | 0.059 | 3.0 s |
| 3 | Shift-Net+ | clip | GoPro | 35.65 | 0.964 | 0.059 | 3.0 s |
| 4 | STDANet++ | clip,tiled | GoPro | 35.29 | 0.961 | 0.065 | 40.3 s |
| 5 | MVSSM-L | clip,large | GoPro | 35.27 | 0.960 | 0.065 | 7.5 s |
| 6 | RVRT | clip | GoPro | 34.92 | 0.959 | 0.067 | 6.0 s |
| 7 | VRT | clip | GoPro | 34.81 | 0.957 | 0.069 | 103.8 s |
| 8 | Turtle | tiled | GoPro | 34.56 | 0.955 | 0.072 | 761 ms |
| 9 | EVSSM | whole | GoPro | 34.51 | 0.954 | 0.068 | 2.7 s |
| 10 | AdaRevD-B | tiled | GoPro | 34.50 | 0.954 | 0.073 | 931 ms |
| 11 | DSTNet+ base | clip | GoPro | 34.49 | 0.955 | 0.073 | 2.0 s |
| 12 | Concertormer | TLC | GoPro | 34.41 | 0.954 | 0.070 | 449 ms |
| 13 | FFTformer + ID-Blau | whole | GoPro | 34.29 | 0.953 | 0.069 | 727 ms |
| 14 | StarIR | TLC | GoPro | 34.27 | 0.953 | 0.071 | 365 ms |
| 15 | MVSSM | clip | GoPro | 34.27 | 0.952 | 0.076 | 4.6 s |
| 16 | Concertormer-lite | TLC,small | GoPro | 34.18 | 0.952 | 0.072 | 245 ms |
| 17 | FFTformer | whole | GoPro | 34.16 | 0.952 | 0.071 | 728 ms |
| 18 | DSTNet | clip | GoPro | 34.16 | 0.952 | 0.073 | 903 ms |
| 19 | UFPNet | TLC | GoPro | 34.09 | 0.950 | 0.076 | 122 ms |
| 20 | Concertormer | whole | GoPro | 34.07 | 0.951 | 0.073 | 920 ms |

## REDS (top 20 of 289)

| # | Method | Variant | Trained on | PSNR | SSIM | LPIPS | Latency |
|---|---|---|---|---|---|---|---|
| 1 | VRT | clip | REDS | 37.38 | 0.967 | 0.034 | 103.8 s |
| 2 | EDVR-L (REDS weights) | window | REDS | 35.51 | 0.950 | 0.048 | 73.1 ms |
| 3 | UniDeblur-L (k3) | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 34.82 | 0.943 | 0.056 | 381 ms |
| 4 | EVSSM | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 34.66 | 0.942 | 0.060 | 332 ms |
| 5 | BioIR | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 34.51 | 0.941 | 0.058 | 531 ms |
| 6 | UniDeblur-B (k3) | whole,small | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 34.22 | 0.938 | 0.062 | 206 ms |
| 7 | MMP-RNN | recurrent | REDS (retrained by us) | 33.80 | 0.932 | 0.065 | 20.6 ms |
| 8 | NAFNet-64 | TLC | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 33.64 | 0.928 | 0.077 | 39.2 ms |
| 9 | MoCE-IR | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 33.27 | 0.924 | 0.074 | 271 ms |
| 10 | LoFormer-L | tiled | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 33.19 | 0.923 | 0.084 | 243 ms |
| 11 | PromptIR | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 33.01 | 0.920 | 0.080 | 163 ms |
| 12 | NAFNet-64 | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 33.00 | 0.919 | 0.084 | 29.1 ms |
| 13 | DeepDeblur | whole | GoPro + REDS | 32.98 | 0.920 | 0.086 | 54.1 ms |
| 14 | DeepDeblur | whole | REDS | 32.76 | 0.917 | 0.089 | 54.1 ms |
| 15 | UniDeblur-L (k123) | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 32.26 | 0.890 | 0.166 | 459 ms |
| 16 | MIMO-UNet | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 32.13 | 0.906 | 0.107 | 20.7 ms |
| 17 | ESTRNN | recurrent | REDS (retrained by us) | 32.01 | 0.901 | 0.115 | 9.0 ms |
| 18 | RT-VDBLR | recurrent | REDS | 31.28 | 0.884 | 0.137 | 11.3 ms |
| 19 | LoFormer-L | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 31.23 | 0.884 | 0.137 | 401 ms |
| 20 | DeepRFT | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 30.78 | 0.873 | 0.158 | 116 ms |

## BSD (top 20 of 289)

| # | Method | Variant | Trained on | PSNR | SSIM | LPIPS | Latency |
|---|---|---|---|---|---|---|---|
| 1 | STDANet++ | clip,tiled | BSD 2ms/16ms | 34.52 | 0.950 | 0.074 | 40.3 s |
| 2 | STDANet++ | clip,whole | BSD 2ms/16ms | 34.35 | 0.950 | 0.074 | 35.9 s |
| 3 | DSTNet+ L | clip,large | BSD 2ms/16ms | 33.75 | 0.947 | 0.079 | 3.0 s |
| 4 | CATF (DVD weights) | recurrent | BSD 1ms/8ms | 33.22 | 0.939 | 0.087 | 175 ms |
| 5 | STDAN | window | BSD 2ms/16ms | 33.14 | 0.941 | 0.091 | 253 ms |
| 6 | DSTNet+ base | clip | BSD 2ms/16ms | 32.92 | 0.938 | 0.091 | 2.0 s |
| 7 | MMP-RNN | recurrent | BSD 2ms/16ms | 32.89 | 0.935 | 0.091 | 20.6 ms |
| 8 | Turtle | tiled | BSD 3ms/24ms | 32.85 | 0.939 | 0.087 | 761 ms |
| 9 | CATF (DVD weights) | recurrent | BSD 3ms/24ms | 32.84 | 0.938 | 0.081 | 175 ms |
| 10 | VDTR | window | BSD 2ms/16ms | 32.81 | 0.931 | 0.086 | 118 ms |
| 11 | CDVD-TSPNL | clip | BSD 1ms/8ms | 32.57 | 0.930 | 0.104 | 1.2 s |
| 12 | DSTNet | clip | BSD 1ms/8ms | 32.28 | 0.923 | 0.106 | 903 ms |
| 13 | ESTRNN | recurrent | BSD 2ms/16ms | 32.03 | 0.925 | 0.112 | 9.0 ms |
| 14 | MVSSM-L | clip,large | BSD (exposure not stated) | 32.01 | 0.924 | 0.113 | 7.5 s |
| 15 | BioIR | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 31.10 | 0.924 | 0.124 | 531 ms |
| 16 | DeepRFT | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 31.02 | 0.918 | 0.102 | 116 ms |
| 17 | LoFormer-L | tiled | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 31.00 | 0.918 | 0.111 | 243 ms |
| 18 | LoFormer-L | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 31.00 | 0.913 | 0.114 | 401 ms |
| 19 | UniDeblur-B (k3) | whole,small | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 30.96 | 0.922 | 0.129 | 206 ms |
| 20 | NAFNet-64 | TLC | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 30.81 | 0.924 | 0.120 | 39.2 ms |

## DVD (top 20 of 291)

| # | Method | Variant | Trained on | PSNR | SSIM | LPIPS | Latency |
|---|---|---|---|---|---|---|---|
| 1 | BSSTNet | clip | DVD | 34.84 | 0.956 | 0.060 | 25.5 s |
| 2 | STDANet++ | clip,tiled | DVD | 34.66 | 0.953 | 0.066 | 40.3 s |
| 3 | DSTNet+ L | clip,large | DVD | 34.58 | 0.953 | 0.065 | 3.0 s |
| 4 | RVRT | clip | DVD | 34.35 | 0.952 | 0.066 | 6.0 s |
| 5 | BasicVSR++ | clip | DVD | 34.28 | 0.951 | 0.066 | 1.0 s |
| 6 | VRT | clip | DVD | 34.27 | 0.950 | 0.071 | 103.8 s |
| 7 | MVSSM-L | clip,large | DVD | 34.18 | 0.947 | 0.077 | 7.5 s |
| 8 | DSTNet+ base | clip | DVD | 33.92 | 0.946 | 0.076 | 2.0 s |
| 9 | DSTNet | clip | DVD | 33.79 | 0.946 | 0.075 | 903 ms |
| 10 | MVSSM | clip | DVD | 33.55 | 0.940 | 0.089 | 4.6 s |
| 11 | FGST | window | DVD | 33.50 | 0.945 | 0.075 | 2.1 s |
| 12 | CATF (DVD weights) | recurrent | DVD | 33.47 | 0.941 | 0.082 | 175 ms |
| 13 | CDVD-TSPNL | clip | DVD | 33.39 | 0.942 | 0.079 | 1.2 s |
| 14 | VDTR | window | DVD | 33.12 | 0.935 | 0.087 | 118 ms |
| 15 | Shift-Net+ | clip | DVD | 33.07 | 0.938 | 0.088 | 3.0 s |
| 16 | STDAN | window | DVD | 33.00 | 0.937 | 0.086 | 253 ms |
| 17 | BSSTNet | clip | GoPro | 32.68 | 0.934 | 0.079 | 25.5 s |
| 18 | RVRT | clip | GoPro | 32.60 | 0.934 | 0.081 | 6.0 s |
| 19 | VRT | clip | GoPro | 32.34 | 0.929 | 0.082 | 103.8 s |
| 20 | STDANet++ | clip,tiled | GoPro | 32.32 | 0.931 | 0.080 | 40.3 s |

## RealBlur-J (top 20 of 223)

| # | Method | Variant | Trained on | PSNR | SSIM | LPIPS | Latency |
|---|---|---|---|---|---|---|---|
| 1 | MISCFilter | tiled | GoPro + RealBlur (inferred, not stated by the authors) | 35.13 | 0.945 | 0.082 | 255 ms |
| 2 | EVSSM | whole | RealBlur-J | 34.32 | 0.945 | 0.076 | 2.7 s |
| 3 | ALGNet | TLC | RealBlur (subset not stated) | 34.25 | 0.936 | 0.099 | 156 ms |
| 4 | MISCFilter | tiled | RealBlur-J | 33.88 | 0.938 | 0.094 | 255 ms |
| 5 | MLWNet-B | TLC | RealBlur-J | 33.83 | 0.940 | 0.086 | 99.1 ms |
| 6 | Stripformer + ID-Blau | whole | RealBlur-J | 33.80 | 0.940 | 0.078 | 76.0 ms |
| 7 | MISCFilter | whole | GoPro + RealBlur (inferred, not stated by the authors) | 33.59 | 0.938 | 0.094 | 269 ms |
| 8 | Concertormer | TLC | RealBlur-J | 33.51 | 0.945 | 0.077 | 449 ms |
| 9 | UFPNet | TLC | RealBlur-J | 33.44 | 0.936 | 0.093 | 122 ms |
| 10 | ALGNet | whole | RealBlur (subset not stated) | 33.30 | 0.931 | 0.105 | 153 ms |
| 11 | MSFS-Net | TLC | RealBlur-J | 33.30 | 0.928 | 0.104 | 64.6 ms |
| 12 | HI-Diff | whole | RealBlur-J | 33.20 | 0.938 | 0.088 | 139 ms |
| 13 | Restormer + ID-Blau | whole | RealBlur-J | 33.11 | 0.937 | 0.094 | 153 ms |
| 14 | MLWNet-B | whole | RealBlur-J | 32.98 | 0.936 | 0.090 | 86.3 ms |
| 15 | MISCFilter | whole | RealBlur-J | 32.90 | 0.930 | 0.108 | 269 ms |
| 16 | MAXIM-3S | whole | RealBlur-J | 32.88 | 0.936 | 0.094 | 427 ms |
| 17 | ALGNet | TLC | GoPro + RealBlur (inferred, not stated by the authors) | 32.87 | 0.929 | 0.113 | 156 ms |
| 18 | FFTformer + ID-Blau | whole | RealBlur-J | 32.86 | 0.934 | 0.090 | 727 ms |
| 19 | GRL-B | whole | RealBlur-J | 32.84 | 0.932 | 0.102 | 4.1 s |
| 20 | GRL-B | tiled | RealBlur-J | 32.82 | 0.932 | 0.102 | 11.0 s |

## RealBlur-R (top 20 of 223)

| # | Method | Variant | Trained on | PSNR | SSIM | LPIPS | Latency |
|---|---|---|---|---|---|---|---|
| 1 | ALGNet | TLC | RealBlur (subset not stated) | 42.54 | 0.982 | 0.030 | 156 ms |
| 2 | MISCFilter | tiled | GoPro + RealBlur (inferred, not stated by the authors) | 42.48 | 0.982 | 0.025 | 255 ms |
| 3 | ALGNet | whole | RealBlur (subset not stated) | 41.72 | 0.980 | 0.033 | 153 ms |
| 4 | MISCFilter | whole | GoPro + RealBlur (inferred, not stated by the authors) | 41.33 | 0.980 | 0.031 | 269 ms |
| 5 | EVSSM | whole | RealBlur-R | 41.26 | 0.978 | 0.029 | 2.7 s |
| 6 | Stripformer + ID-Blau | whole | RealBlur-R | 41.08 | 0.977 | 0.029 | 76.0 ms |
| 7 | Concertormer | TLC | RealBlur-R | 40.78 | 0.977 | 0.030 | 449 ms |
| 8 | MLWNet-B | TLC | RealBlur-R | 40.69 | 0.976 | 0.033 | 99.1 ms |
| 9 | UFPNet | TLC | RealBlur-R | 40.68 | 0.977 | 0.037 | 122 ms |
| 10 | HI-Diff | whole | RealBlur-R | 40.63 | 0.977 | 0.033 | 139 ms |
| 11 | MISCFilter | tiled | RealBlur-R | 40.61 | 0.975 | 0.039 | 255 ms |
| 12 | MSFS-Net | TLC | RealBlur-R | 40.60 | 0.975 | 0.037 | 64.6 ms |
| 13 | ALGNet | TLC | GoPro + RealBlur (inferred, not stated by the authors) | 40.51 | 0.975 | 0.041 | 156 ms |
| 14 | LoFormer-L | whole | RealBlur-R | 40.47 | 0.975 | 0.038 | 840 ms |
| 15 | FFTformer + ID-Blau | whole | RealBlur-R | 40.45 | 0.975 | 0.035 | 727 ms |
| 16 | Restormer + ID-Blau | whole | RealBlur-R | 40.32 | 0.974 | 0.037 | 153 ms |
| 17 | LaKDNet-L | whole | RealBlur-R | 40.25 | 0.975 | 0.035 | 259 ms |
| 18 | UFPNet | whole | RealBlur-R | 40.24 | 0.975 | 0.039 | 113 ms |
| 19 | Concertormer | whole | RealBlur-R | 40.23 | 0.975 | 0.037 | 920 ms |
| 20 | MISCFilter | whole | RealBlur-R | 40.20 | 0.974 | 0.043 | 269 ms |

## GS-Blur (top 20 of 223)

| # | Method | Variant | Trained on | PSNR | SSIM | LPIPS | Latency |
|---|---|---|---|---|---|---|---|
| 1 | BioIR | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 27.64 | 0.824 | 0.250 | 531 ms |
| 2 | ConvIR-L | whole | RSBlur | 27.61 | 0.807 | 0.266 | 45.5 ms |
| 3 | UniDeblur-B (k3) | whole,small | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 27.41 | 0.812 | 0.263 | 206 ms |
| 4 | NAFNet-64 | TLC | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 27.25 | 0.817 | 0.268 | 39.2 ms |
| 5 | Concertormer | TLC | REDS | 27.23 | 0.798 | 0.297 | 449 ms |
| 6 | Concertormer | whole | REDS | 27.21 | 0.797 | 0.299 | 920 ms |
| 7 | MoCE-IR | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 27.20 | 0.804 | 0.276 | 271 ms |
| 8 | NAFNet-64 | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 27.16 | 0.811 | 0.276 | 29.1 ms |
| 9 | LoFormer-L | tiled | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 27.10 | 0.802 | 0.274 | 243 ms |
| 10 | DeepRFT | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 27.01 | 0.791 | 0.290 | 116 ms |
| 11 | LoFormer-L | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 26.88 | 0.790 | 0.294 | 401 ms |
| 12 | HINet | whole | REDS with JPEG (NTIRE 2021) | 26.68 | 0.783 | 0.311 | 29.5 ms |
| 13 | NAFNet-64 | TLC | REDS with JPEG (NTIRE 2021) | 26.65 | 0.786 | 0.297 | 35.0 ms |
| 14 | NAFNet-64 | whole | REDS with JPEG (NTIRE 2021) | 26.60 | 0.784 | 0.299 | 26.0 ms |
| 15 | PromptIR | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 26.60 | 0.797 | 0.283 | 163 ms |
| 16 | UniDeblur-L (k3) | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 26.54 | 0.816 | 0.279 | 381 ms |
| 17 | EVSSM | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 26.45 | 0.796 | 0.317 | 332 ms |
| 18 | DeepDeblur | whole | GoPro + REDS | 26.13 | 0.787 | 0.282 | 54.1 ms |
| 19 | ALGNet | TLC | GoPro + RealBlur (inferred, not stated by the authors) | 26.09 | 0.789 | 0.287 | 156 ms |
| 20 | DeepDeblur | whole | REDS | 25.98 | 0.784 | 0.283 | 54.1 ms |

## MIORe (top 20 of 223)

| # | Method | Variant | Trained on | PSNR | SSIM | LPIPS | Latency |
|---|---|---|---|---|---|---|---|
| 1 | DeepRFT+ | TLC,large | GoPro | 33.39 | 0.886 | 0.172 | 285 ms |
| 2 | F-MIMO+ | tiled,large | GoPro | 33.32 | 0.886 | 0.183 | 487 ms |
| 3 | UniDeblur-L (k3) | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 33.20 | 0.883 | 0.200 | 381 ms |
| 4 | DeepRFT | TLC | GoPro | 33.19 | 0.883 | 0.182 | 121 ms |
| 5 | ShuffleFormer | tiled | GoPro | 33.14 | 0.879 | 0.189 | 1.3 s |
| 6 | ShuffleFormer | whole | GoPro | 33.07 | 0.877 | 0.191 | 578 ms |
| 7 | ShuffleFormer (1 pass) | whole,1pass | GoPro | 33.06 | 0.877 | 0.191 | 126 ms |
| 8 | UniDeblur-B (k3) | whole,small | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 33.03 | 0.879 | 0.202 | 206 ms |
| 9 | DeepRFT+ | whole,large | GoPro | 33.00 | 0.877 | 0.188 | 286 ms |
| 10 | MAXIM-3S | whole | GoPro | 32.99 | 0.879 | 0.185 | 427 ms |
| 11 | MaIR | whole | GoPro | 32.94 | 0.875 | 0.198 | 11.6 s |
| 12 | Stripformer + ID-Blau | whole | GoPro | 32.90 | 0.875 | 0.170 | 76.0 ms |
| 13 | F-MIMO+ | whole,large | GoPro | 32.88 | 0.877 | 0.197 | 342 ms |
| 14 | F-MIMO | tiled | GoPro | 32.88 | 0.875 | 0.207 | 203 ms |
| 15 | Restormer | whole | GoPro | 32.87 | 0.871 | 0.200 | 153 ms |
| 16 | BioIR | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 32.87 | 0.875 | 0.208 | 531 ms |
| 17 | HI-Diff | whole | GoPro | 32.86 | 0.875 | 0.203 | 139 ms |
| 18 | DeepRFT | whole | GoPro | 32.81 | 0.874 | 0.197 | 122 ms |
| 19 | X-Restormer | whole | GoPro | 32.80 | 0.872 | 0.203 | 215 ms |
| 20 | NAFNet-64 | whole | GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur) | 32.80 | 0.876 | 0.210 | 29.1 ms |
