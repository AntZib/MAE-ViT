import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import masked_autoencoder, self_attention, vision_transformer


def test_import_modules():
    assert hasattr(self_attention, "MultiHeadSelfAttention")
    assert hasattr(vision_transformer, "ViTClassifier")
    assert hasattr(masked_autoencoder, "TinyMAE")


def test_self_attention_forward_shape():
    model = self_attention.MultiHeadSelfAttention(d_model=16, num_heads=4)
    x = torch.randn(2, 16, 16)
    y = model(x)
    assert y.shape == x.shape


def test_vit_classifier_forward_shape():
    model = vision_transformer.ViTClassifier(
        d_model=16, num_heads=4, use_cls_token=False, pos_emb=None, patchify=False
    )
    x = torch.randn(2, 16, 16)
    y = model(x)
    assert y.shape[0] == 2


def test_mae_forward_shape():
    mae = masked_autoencoder.TinyMAE(d_model=16, patch_size=4, masking="random", mask_ratio=0.5)
    x = torch.randn(2, 1, 16, 16)
    y, mask = mae(x)
    assert y.shape[0] == 2
    assert mask.shape[0] == 2
