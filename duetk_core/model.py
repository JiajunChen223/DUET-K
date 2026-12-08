"""Public tensor interface for the frozen joint-conditioned B3 core."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .n09_factorial.core import FactorialN09
from .nextgen.common import ForwardContext, Reconstruction, finite
from .nextgen.operators import ObservationModel


class FixedObservation(ObservationModel):
    """Use caller-supplied sensor settings and a row-normalized [MS, HS] response."""

    def __init__(self, response, *, scale, kernel_size, sigma, phase):
        nn.Module.__init__(self)
        if (not torch.is_tensor(response) or response.ndim != 2
                or min(response.shape) < 1 or response.dtype not in (torch.float32, torch.float64)):
            raise ValueError("Expected a nonempty FP32/FP64 response with shape [MS, HS]")
        if (not torch.isfinite(response).all() or (response < 0).any()
                or not torch.allclose(response.sum(1), torch.ones_like(response[:, 0]),
                                      atol=1e-5, rtol=1e-5)):
            raise ValueError("Response rows must be finite, nonnegative and sum to one")
        if (type(scale) is not int or scale < 1 or type(kernel_size) is not int
                or kernel_size < 1 or kernel_size % 2 == 0 or not math.isfinite(sigma) or sigma <= 0):
            raise ValueError("Expected positive scale and sigma and a positive odd kernel size")
        phase = tuple(phase)
        if len(phase) != 2 or any(type(v) is not int or not 0 <= v < scale for v in phase):
            raise ValueError("Expected two zero-based phase offsets smaller than scale")
        self.msi_channels, self.hsi_channels = response.shape
        self.scale, self.kernel_size, self.sigma, self.phase = scale, kernel_size, sigma, phase
        self.register_buffer("response", response.detach().clone())

    def metadata(self):
        return {
            "hsi_channels": self.hsi_channels,
            "msi_channels": self.msi_channels,
            "scale": self.scale,
            "kernel_size": self.kernel_size,
            "sigma": self.sigma,
            "phase": self.phase,
            "boundary": "circular",
        }


class _PublicContext(ForwardContext):
    def __init__(self, lr, ms, op, trace_policy):
        self.lr, self.ms, self.hw = lr, ms, tuple(ms.shape[-2:])
        self.op, self.trace_policy = op, trace_policy
        self.counts, self.trace, self.cache = {"full_model_forward_calls": 1}, {}, {}
        self.u = F.interpolate(lr, size=self.hw, mode="bilinear", align_corners=False)
        self.bump("anchor_interpolation_calls")

    def finish(self, value):
        finite(value, "unclipped reconstruction")
        expected = (self.lr.shape[0], self.op.hsi_channels, *self.hw)
        if tuple(value.shape) != expected or value.dtype != self.lr.dtype or value.device != self.lr.device:
            raise ValueError("Output must preserve full HSI bands, native grid, dtype and device")
        return Reconstruction(value, self.trace, dict(self.counts))


class DUETK(FactorialN09):
    """Joint-conditioned B3 model, with unclipped reconstruction in working units."""

    def __init__(self, hsi_channels, msi_channels):
        super().__init__(hsi_channels, msi_channels, factorial="B3_JOINT_CONDITION")

    def forward_with_trace(self, lr, ms, op, *, trace_policy="diagnostic"):
        if trace_policy not in ("off", "diagnostic", "training"):
            raise ValueError("Unknown trace policy")
        op.validate_pair(lr, ms)
        if lr.requires_grad or ms.requires_grad:
            raise ValueError("Observed inputs must be detached")
        if (op.hsi_channels, op.msi_channels) != (self.hsi_channels, self.msi_channels):
            raise ValueError("Model and operator channel counts must agree")
        for parameter in self.parameters():
            finite(parameter, "model parameter")
            if parameter.device != lr.device or parameter.dtype != lr.dtype:
                raise ValueError("Model and observations must share dtype and device")
        return self.reconstruct(_PublicContext(lr, ms, op, trace_policy))
