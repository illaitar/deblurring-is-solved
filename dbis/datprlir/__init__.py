"""DATPRL-IR (Dong et al., "Learning Domain-Aware Task Prompt Representations for Multi-Domain All-in-One Image
Restoration", ICLR 2026, arXiv 2603.01725) for inference: dbis-DATPRL-IR.

Architecture and weights by the authors: https://github.com/GuangluDong0728/DATPRL-IR, commit
5de576443c8f59465bff6545810498752fbee6a9. License: MIT (All_in_One/LICENSE, "Copyright (c) 2024 Yuning Cui", inherited
from the code base it builds on; the repository root has no separate license file). This package is a re-implementation
in plain PyTorch of DualPromptRestormerv3_only_task_prompt (All_in_One/net/promptrestormerv3_arch.py, with the Restormer
parts of restormer_arch.py and the prompt pool of promptpoolnafnetv3_arch.py); no einops.

Checkpoint: Natural-AiOIR-5T, 5task_epoch=131-step=2695780.ckpt (Lightning; the network under "net."), an all-in-one
model trained on five tasks (denoise, derain, dehaze, deblur on GoPro, low light), blind (task prompts retrieved from
the image). Benchmark preset: whole frame, batch 1, replicate pad to 32, fp16 autocast.

Layout:
  net.py        DATPRLIR (restore()), fold()
  encoder.py    DATPRLIREncoder: patch embedding, encoder levels 1-3, down3_4
  blocks/       restormer.py (MDTA, GDFN, LayerNorm, up/down), prompt.py (prompt pool, mapper, prompt-enhanced block)
"""
from .encoder import DATPRLIREncoder
from .net import DATPRLIR, fold

ENCODER = "DATPRLIREncoder"
ENCODER_PREFIX = ""
__all__ = ["DATPRLIR", "DATPRLIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
