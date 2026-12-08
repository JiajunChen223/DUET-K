"""Fixed observation model A=D_phi B and S_R; BCHW, no data or target I/O."""
from __future__ import annotations

import copy
import math
import torch
from torch import nn


class ObservationModel(nn.Module):
    """Dataset-bound Gaussian circular decimation and fixed spectral response.

    Adjoint means Euclidean transpose, never interpolation/inversion. FFT kernels
    accumulate every PSF tap modulo the grid, including k > min(H,W). Operations
    support FP32/FP64 only. No trainable sensor parameter or fitted V state.
    """

    def __init__(self, spec, response, *, response_sha256):
        super().__init__()
        from ..config import DATASETS, dataset_spec
        if spec.get("dataset_id") not in DATASETS:
            raise ValueError("Four-dataset identity required")
        if spec != dataset_spec(spec["dataset_id"]):
            raise ValueError("Sensor settings must exactly match the frozen dataset configuration")
        if not isinstance(response_sha256, str) or len(response_sha256) != 64:
            raise ValueError("Explicit verified response file SHA256 required")
        if response_sha256 != spec["response"]["sha256"]:
            raise ValueError("Response receipt differs from frozen dataset configuration")
        if not torch.is_tensor(response) or response.dtype not in (torch.float32, torch.float64):
            raise TypeError("Response must be a real FP32/FP64 tensor")
        self.dataset_id = spec["dataset_id"]
        self.hsi_channels, self.msi_channels = spec["hsi_channels"], spec["msi_channels"]
        self.scale = spec["scale"]
        obs = spec["observation"]
        self.kernel_size, self.sigma = obs["kernel_size"], float(obs["sigma"])
        self.phase = tuple(obs["phase"])
        if (obs["boundary"] != "circular" or obs["spatial_decimation"] != "point"
                or obs.get("spectral_smoothing", False) or obs.get("noise") != "none"):
            raise ValueError("Only frozen circular Gaussian point observations are supported")
        if (any(type(v) is not int or v < 1 for v in
                (self.hsi_channels, self.msi_channels, self.scale, self.kernel_size))
                or self.kernel_size % 2 != 1 or not math.isfinite(self.sigma) or self.sigma <= 0):
            raise ValueError("Positive geometry and odd Gaussian kernel required")
        if (len(self.phase) != 2
                or any(type(v) is not int or not 0 <= v < self.scale for v in self.phase)):
            raise ValueError("Invalid sampling phase")
        if list(obs["psf2otf_shift"]) != [-(self.kernel_size // 2)] * 2:
            raise ValueError("PSF center must be minus floor(kernel_size/2)")
        if tuple(response.shape) != (self.msi_channels, self.hsi_channels):
            raise ValueError("Response orientation must be [MS, HS]")
        if (not torch.isfinite(response).all() or bool((response < 0).any())
                or not torch.allclose(response.sum(1), torch.ones_like(response.sum(1)),
                                      atol=1e-5, rtol=1e-5)):
            raise ValueError("Finite nonnegative row-normalized response required; never repair it")
        self.register_buffer("response", response.detach().clone())
        self.response_sha256 = response_sha256
        self._sensor_settings = copy.deepcopy(obs)

    def metadata(self):
        return {
            "dataset_id": self.dataset_id, "hsi_channels": self.hsi_channels,
            "msi_channels": self.msi_channels, "scale": self.scale,
            "kernel_size": self.kernel_size, "sigma": self.sigma,
            "phase": list(self.phase), "boundary": "circular",
            "psf_center": "minus_floor_half", "sampling": "point",
            "response_sha256": self.response_sha256,
            "response_kind": "T_fitted_effective_proxy_not_measured_SRF",
        }

    def _tensor(self, x, channels=None):
        if (not torch.is_tensor(x) or x.ndim != 4
                or x.dtype not in (torch.float32, torch.float64)
                or any(n < 1 for n in x.shape)):
            raise ValueError("Nonempty real FP32/FP64 BCHW tensor required")
        if x.device != self.response.device or x.dtype != self.response.dtype:
            raise ValueError("Observation/model response device and dtype must agree")
        if channels is not None and x.shape[1] != channels:
            raise ValueError("Channel count differs from fixed observation model")
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite tensor is never repaired")

    def validate_pair(self, lr, ms):
        self._tensor(lr, self.hsi_channels)
        self._tensor(ms, self.msi_channels)
        if lr.shape[0] != ms.shape[0] or tuple(ms.shape[-2:]) != (
                lr.shape[-2] * self.scale, lr.shape[-1] * self.scale):
            raise ValueError("Exact native HS/MS ratio and matching batch required")
        if bool((lr < -1e-7).any() or (lr > 1+1e-7).any()
                or (ms < -1e-7).any() or (ms > 1+1e-7).any()):
            raise ValueError("Observed values outside frozen working units; never clip observations")

    def _otf(self, h, w, value):
        k = self.kernel_size
        axis = torch.arange(k, device=value.device, dtype=torch.float64) - (k-1)/2
        taps = torch.exp(-axis.square() / (2*self.sigma*self.sigma))
        taps = taps / taps.sum()
        psf = torch.outer(taps, taps)
        iy = (torch.arange(k, device=value.device) - k//2).remainder(h)
        ix = (torch.arange(k, device=value.device) - k//2).remainder(w)
        indices = (iy[:, None] * w + ix[None, :]).reshape(-1)
        # Full kernel folding; duplicates are SUMMED, not overwritten/truncated.
        folded = torch.zeros(h*w, device=value.device, dtype=torch.float64)
        folded.index_add_(0, indices, psf.reshape(-1))
        return torch.fft.fft2(folded.reshape(h, w).to(dtype=value.dtype))

    def blur(self, x, *, adjoint=False):
        self._tensor(x)
        h, w = x.shape[-2:]
        otf = self._otf(h, w, x)
        if adjoint:
            otf = otf.conj()
        return torch.fft.ifft2(torch.fft.fft2(x) * otf).real

    def spatial(self, x):
        self._tensor(x)
        h, w = x.shape[-2:]
        if h % self.scale or w % self.scale:
            raise ValueError("No automatic crop: HR grid must be divisible by scale")
        py, px = self.phase
        return self.blur(x)[..., py::self.scale, px::self.scale]

    def spatial_adjoint(self, y, output_hw):
        self._tensor(y)
        if (len(output_hw) != 2 or any(type(v) is not int or v < 1 for v in output_hw)
                or tuple(output_hw) != (y.shape[-2]*self.scale, y.shape[-1]*self.scale)):
            raise ValueError("Adjoint requires the exact original HR grid")
        z = y.new_zeros(y.shape[0], y.shape[1], *output_hw)
        py, px = self.phase
        z[..., py::self.scale, px::self.scale] = y
        return self.blur(z, adjoint=True)

    def spectral(self, x):
        self._tensor(x, self.hsi_channels)
        return torch.einsum("mc,bchw->bmhw", self.response, x)

    def spectral_adjoint(self, m):
        self._tensor(m, self.msi_channels)
        return torch.einsum("mc,bmhw->bchw", self.response, m)

    def normal(self, x):
        return self.spatial_adjoint(self.spatial(x), tuple(x.shape[-2:])) + self.spectral_adjoint(self.spectral(x))

    def gradient(self, x, lr, ms):
        self.validate_pair(lr, ms)
        if tuple(x.shape) != (lr.shape[0], self.hsi_channels, *ms.shape[-2:]):
            raise ValueError("Reconstruction grid differs")
        return (self.spatial_adjoint(self.spatial(x)-lr, tuple(ms.shape[-2:]))
                + self.spectral_adjoint(self.spectral(x)-ms))

    def lipschitz_bound(self):
        # ||D_phi||<=1; normalized positive circular B has ||B||<=1;
        # ||R||_2^2 <= ||R||_F^2. Bound is resolution-independent for SUM loss.
        return 1.0 + float(self.response.detach().double().square().sum())
