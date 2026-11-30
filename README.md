# Transformer Encoder with Dynamic Tanh Normalization

A PyTorch implementation of a Transformer encoder comparing standard Layer Normalization with Dynamic Tanh (DyT) normalization, as introduced in "Transformers without Normalization" by Zhu et al.

## Features

- **Multi-Head Attention**: Parallel attention heads for capturing different types of relationships
- **Padding Masking**: Padding tokens are masked out of attention scores everywhere
- **Position-wise Feed Forward Networks**: Two-layer fully connected networks with ReLU activation
- **Flexible Normalization**: Support for both Layer Normalization and Dynamic Tanh (DyT) normalization
- **Positional Encoding**: Sinusoidal positional embeddings for sequence understanding
- **Residual Connections**: Post-norm skip connections with dropout
- **Reproducible Training**: Seeded init, data splitting, shuffling and dropout; per-epoch CSV logs

## Experimental Protocol

Fair LayerNorm-vs-DyT comparisons require a clean protocol, so this repo follows:

1. **Split**: the AG News training set is split into a training subset and a held-out validation set with a seeded `random_split`. The official AG News test set is never used during training — it is evaluated exactly once, after training completes.
2. **Vocabulary**: built from the training subset only; no validation or test text leaks into it.
3. **Padding**: sequences are padded to `max_len` and attention to padding tokens is masked out.
4. **Seeds**: model init, data shuffling and dropout are seeded via `--seed`. Run each variant under multiple seeds and report mean ± std — a single-seed difference is not evidence of anything.
5. **Logging**: per-epoch train/validation metrics are written to `results/<norm>_seed<seed>.csv`; test accuracy is printed and logged once at the end.

> **Note on earlier results:** an earlier version of this README reported +3.75% and +10.14% "validation accuracy" gains for DyT. Those numbers were produced by a flawed protocol — the official test set was used as per-epoch validation, padding was unmasked, and the runs were unseeded — so they should not be cited. The comparison has since been re-run under the current protocol; see Results below.

## Results

Both variants were trained under the protocol above with the configuration in `config.py`, over five identical seeds (identical data splits, shuffle order and initialization; only the normalization type differs). Test accuracy was evaluated exactly once per run:

| Variant | Test accuracy per seed | Mean ± std |
|---------|------------------------|------------|
| LayerNorm | 90.72, 90.92, 91.29, 91.05, 91.01 | **91.00% ± 0.21** |
| DyT | 90.59, 91.08, 91.68, 91.07, 91.21 | **91.13% ± 0.39** |

**Finding:** paired by seed, DyT is +0.13% on average (paired t = 1.46, df = 4 — not significant). The two normalizations perform **comparably** on AG News, consistent with the DyT paper's own claim of parity rather than superiority. DyT shows somewhat higher seed-to-seed variance (±0.39 vs ±0.21), holding both the best and the worst single seeds.

The earlier "+3.75%" claim is thereby retracted as a protocol artifact: the LayerNorm baseline alone reaches 91.0% test accuracy once padding is masked, the test set is held out, and runs are seeded — leaving nothing for DyT to "dramatically" improve on.

## Dynamic Tanh (DyT) Normalization

### Background

Based on "Transformers without Normalization" [1], Dynamic Tanh (DyT) replaces normalization layers with a learnable element-wise transform: `DyT(x) = tanh(αx) ⊙ weight + bias`. It is inspired by the observation that LayerNorm often produces tanh-like, S-shaped input-output mappings.

### Implementation

```python
class DyT(nn.Module):
    def __init__(self, num_features, alpha_init_value=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = torch.tanh(self.alpha * x)  # DyT(x) = tanh(α * x)
        return x * self.weight + self.bias
```

### Properties

- **Simplicity**: element-wise operation, no mean/variance computation
- **Learnable α**: controls the saturation range
- **Drop-in replacement**: swaps for LayerNorm without architectural changes

## Project Structure

```
transformer-encoder/
├── main.py                    # Training entry point (CLI)
├── config.py                  # Model and training configuration
├── models/
│   ├── attention.py           # Multi-head attention implementation
│   ├── encoder.py             # Transformer encoder and classifier
│   ├── encoder_layer.py       # Individual encoder layer
│   └── feedforward.py         # Position-wise feed forward network
├── utils/
│   ├── DyT.py                 # Dynamic Tanh normalization
│   ├── residual.py            # Residual connections
│   ├── postional_encoding.py  # Positional encoding
│   └── data.py                # Data loading, splitting and padding
├── train/
│   └── trainer.py             # Training loop and evaluation
└── tests/                     # Unit tests (python -m unittest discover tests)
```

## Usage

```bash
# Layer Normalization baseline
python main.py --use-layernorm --seed 0

# DyT normalization
python main.py --use-dyt --seed 0

# Override the epoch count from config.py
python main.py --use-dyt --seed 1 --epochs 3
```

Model and training hyperparameters live in `config.py`. For a multi-seed comparison:

```bash
for seed in 0 1 2 3 4; do
  python main.py --use-layernorm --seed $seed
  python main.py --use-dyt --seed $seed
done
```

then report the mean and standard deviation of the final test accuracies per variant.

## Requirements

```bash
pip install "torch>=2.0,<2.4" "torchtext>=0.15,<0.19"
```

Note: `torchtext` is archived and no longer developed (last release 0.18.0, paired with torch 2.3), so keep the two versions matched. The `AG_NEWS` dataset is downloaded automatically on first use.

## Tests

```bash
python -m unittest discover tests
```

The suite covers numerical parity with `torch.nn.MultiheadAttention`, padding-masking invariance (at both the attention and classifier level), the DyT reference formula, positional encoding behavior, data label shifting/padding/OOV handling, and trainer metrics.

## References

[1] Zhu, J., Chen, X., He, K., LeCun, Y., & Liu, Z. "Transformers without Normalization." CVPR 2025. arXiv:2503.10622.

[2] Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer normalization. arXiv preprint arXiv:1607.06450.

[3] Vaswani, A., et al. (2017). Attention is all you need. Advances in neural information processing systems, 30.

## Citation

If you use this implementation in your research, please cite both the original paper and this implementation:

```bibtex
@inproceedings{zhu2025transformers,
  title={Transformers without Normalization},
  author={Zhu, Jiachen and Chen, Xinlei and He, Kaiming and LeCun, Yann and Liu, Zhuang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2025},
  note={arXiv:2503.10622}
}

@misc{transformer_dyt_implementation,
  title={PyTorch Implementation of Transformer Encoder with Dynamic Tanh Normalization},
  author={Samuel Affum Kyeremeh},
  year={2025},
  url={https://github.com/kyeremehS/transformer-encoder}
}
```
