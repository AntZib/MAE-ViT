# Vision Transformers and Masked Autoencoders

PyTorch implementation from scratch of Multi-Head Self-Attention, Vision Transformer (ViT), and Masked Autoencoder (MAE), reproducing key results from the original papers on a controlled binary classification task.

> Implements: [Dosovitskiy et al., 2020](https://arxiv.org/abs/2010.11929) · [He et al., 2021](https://arxiv.org/abs/2111.06377) · [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)


## What's in there: 

### 1. Multi-Head Self-Attention
Scaled dot-product attention with H independent heads, Q/K/V linear projections, and output projection : no use of `nn.MultiheadAttention`. Attention weights are stored for visualization.

The heatmap below shows a near-identity pattern when the attention layer is initialized to copy its input.

### 2. Vision transformer classifier

Full ViT pipeline for binary classification (circles vs squares on 16×16 grayscale images):

 PatchEmbed : Conv2d-based patch tokenization (4×4 patches → 16 tokens)
 PositionalEncoding : learnable or sinusoidal positional embeddings
 ViTClassifier : configurable CLS token, patchification, and positional encoding

Five configurations are ablated to isolate the contribution of each component:

| Model | Val Accuracy |
|---|---|
| Baseline (no PE, no CLS, pixel tokens) | 72.4% |
| + Sinusoidal positional embeddings | 83.2% |
| + CLS token | 89.8% |
| + Patch tokenization (4×4) | ~99% |
| + Learnable positional embeddings | **100%** |

Key takeaway: patchification is the single biggest contributor -> compressing 256 pixel tokens into 16 patch tokens drastically reduces sequence length and injects spatial structure. Learnable positional embeddings then close the remaining gap.

---

### 3. Masked Autoencoder (MAE)

Self-supervised pretraining with an encoder-decoder architecture. The encoder sees only visible patches; the decoder reconstructs masked patches from a learned mask token.

Three masking strategies:

| Strategy | Description | Val loss | K-NN accuracy |
|---|---|---|---|
| Random | Uniformly sampled patches (50% ratio) | 0.041 | **89.8%** |
| Block | Contiguous rectangular region |  |  |
| Grid | Regular grid pattern |  |  |


## Project structure

```
├── notebook.ipynb              # Training, experiments, visualizations
├── solutions/
│   ├── self_attention.py       # Multi-head self-attention (from scratch)
│   ├── vision_transformer.py   # PatchEmbed, PositionalEncoding, ViTClassifier
│   └── masked_autoencoder.py   # patchify/unpatchify, masking strategies, TinyMAE
├── utils/
│   ├── generate_dataset.py     # Synthetic dataset (circles / squares)
│   ├── train_eval_utils.py     # Training loops, K-NN evaluation
│   ├── plot_utils.py           # Attention maps, reconstruction visualization
│   └── pick_device.py          # CUDA / MPS / CPU selection
└── Results/                     # Result images
```

---

## Setup

```bash
conda create --name vit-mae python=3.11
conda activate vit-mae
pip install torch torchvision pillow matplotlib tqdm torchinfo pandas ipykernel scikit-learn tabulate seaborn umap-learn cvxopt
python -m ipykernel install --user --name vit-mae --display-name "Python (vit-mae)"
```

open `notebook.ipynb` and run all cells.

---

## References

- Vaswani et al.  [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017)
- Dosovitskiy et al.  [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) (ICLR 2021)
- He et al.  [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) (CVPR 2022)
