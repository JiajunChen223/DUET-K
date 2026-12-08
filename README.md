# DUET-K

**DUET-K: Dual-Observation-Conditioned Joint Spatial-Spectral Kernels for Hyperspectral and Multispectral Image Fusion**

`duetk_core/` contains the PyTorch reconstruction core from the WHU-MHF B3 source snapshot, including dual-observation conditioning, the joint kernel and the matrix-free conjugate-gradient solver. `duetk_support/` contains preprocessing, registration and evaluation utilities.

Install with `python -m pip install -e ".[model]"`. The following example uses synthetic tensors and randomly initialized weights.

```python
import torch
from duetk_core import DUETK, FixedObservation

response = torch.tensor([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4]])
op = FixedObservation(response, scale=3, kernel_size=9, sigma=2.0, phase=(1, 1))
model = DUETK(hsi_channels=4, msi_channels=2).eval()

lr_hsi = torch.rand(1, 4, 4, 5)
hr_msi = torch.rand(1, 2, 12, 15)
with torch.no_grad():
    fused = model(lr_hsi, hr_msi, op)  # [1, 4, 12, 15]
```

For real inputs, supply the corresponding spectral response and spatial settings. This release contains the model source and support utilities. Reproducing the paper's reported scores also requires the original datasets, trained checkpoints and experiment pipeline.

MIT License.
