# MCR-UNet-surrogate

The U-Net **forward-surrogate architecture** used to inverse-design metasurface color
routers (MCRs). The network maps a 16×16 binary Si₃N₄ nanopillar metasurface to its
predicted RGB electric-field amplitude maps, and replaces full-wave FDTD inside a
genetic-algorithm optimization loop so that tens of millions of candidate structures
can be explored.

This repository accompanies:

> H. Park *et al.*, "Metasurface color routers inverse-designed with a deep-learning
> accelerated genetic algorithm for high-efficiency imaging," *Reports on Progress in
> Physics* (under review, 2026). ORCID: 0009-0006-8020-6595

## Scope of this release
This repository provides the **model architecture** (`model.py`) so that the method can
be inspected and reused. **Trained weights and the training dataset are not included**;
they are available from the corresponding author on reasonable request.

## Model

| | |
|---|---|
| Architecture | U-Net (encoder–decoder with skip connections) |
| Conv block | 5 × [Conv 3×3 – BatchNorm – ReLU] |
| Channels | 16 → 32 → 64 → 128 → 256 |
| Input | 1 × 32 × 32 (the 16×16 binary structure, 2×-upsampled) |
| Output | 3 × 32 × 32 (R, G, B field-amplitude maps) |
| Parameters | ~4.9 × 10⁶ |

## Usage

```bash
pip install -r requirements.txt
```

```python
import torch
from model import ForwardNet
net = ForwardNet()
# net.load_state_dict(torch.load("your_weights.pt"))   # supply your own trained weights
# input: 1x32x32 (a 16x16 binary structure, 2x-upsampled) -> output: 3x32x32 RGB field maps
```

## License
Code: MIT (see `LICENSE`). Please cite the paper above if you use this architecture.
