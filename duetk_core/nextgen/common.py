"""Fixed-operator accounting reused from R2; new independent N model context.

No project code was executed during authoring. Runtime calls are explicit.
"""
from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .operators import ObservationModel


def finite(value, label="tensor"):
    if not torch.is_tensor(value) or not bool(torch.isfinite(value).all()):
        raise ValueError(f"{label} must be a finite tensor")
    return value



def require_frozen_operator(op):
    """Reject post-construction mutation of the frozen public sensor geometry."""
    from ..config import dataset_spec
    if type(op) is not ObservationModel:
        raise TypeError("Exactly the frozen ObservationModel is required")
    spec = dataset_spec(op.dataset_id)
    settings = spec["observation"]
    expected = (spec["hsi_channels"], spec["msi_channels"], spec["scale"],
                settings["kernel_size"], float(settings["sigma"]),
                tuple(settings["phase"]), spec["response"]["sha256"])
    actual = (op.hsi_channels, op.msi_channels, op.scale, op.kernel_size,
              op.sigma, tuple(op.phase), op.response_sha256)
    if actual != expected or op._sensor_settings != settings:
        raise ValueError("Frozen sensor fields were changed after construction")
    response = finite(op.response, "fixed effective response")
    if (response.dtype not in (torch.float32, torch.float64) or response.requires_grad
            or tuple(response.shape) != (op.msi_channels, op.hsi_channels)
            or bool((response < 0).any())
            or not torch.allclose(response.sum(1), torch.ones_like(response.sum(1)),
                                  atol=1e-5, rtol=1e-5)):
        raise ValueError("Frozen response must remain real, fixed and row normalized")
    return op


def sum_sample(value):
    return value.flatten(1).sum(1)


def _detach(value):
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, dict):
        return {k: _detach(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_detach(v) for v in value)
    return value


@dataclass
class Reconstruction:
    image: torch.Tensor
    trace: dict[str, Any]
    counts: dict[str, int]


class NextGenFailure(RuntimeError):
    """A failed call still carries the counted work completed/attempted so far."""

    def __init__(self, message, counts):
        super().__init__(message)
        self.counts = dict(counts)


def _bump(counts, name, amount=1):
    if type(amount) is not int or amount < 0:
        raise ValueError("Counters accept nonnegative integer increments")
    counts[name] = counts.get(name, 0) + amount


def _fft_count(counts, hw, planes, *, inverse=False, kernel=False):
    h, w = (int(v) for v in hw)
    direction = "ifft2" if inverse else "fft2"
    kind = "kernel" if kernel else "data"
    _bump(counts, f"{direction}_{kind}_calls")
    _bump(counts, f"{direction}_{kind}_elements", planes * h * w)
    _bump(counts, f"fft_grid_{h}x{w}/{direction}_{kind}_planes", planes)


def counted_fft(value, ctx, *, inverse=False):
    _fft_count(ctx.counts, value.shape[-2:], value.numel() // math.prod(value.shape[-2:]),
               inverse=inverse)
    return torch.fft.ifft2(value) if inverse else torch.fft.fft2(value)


class CountedOperator:
    """Count the real frozen operator calls, including its uncached kernel FFT."""

    def __init__(self, base, counts):
        require_frozen_operator(base)
        self.base, self.counts = base, counts

    @property
    def response(self):
        return self.base.response

    @property
    def scale(self):
        return self.base.scale

    @property
    def phase(self):
        return self.base.phase

    @property
    def hsi_channels(self):
        return self.base.hsi_channels

    @property
    def msi_channels(self):
        return self.base.msi_channels

    @property
    def kernel_size(self):
        return self.base.kernel_size

    @property
    def sigma(self):
        return self.base.sigma

    def otf(self, hw, like):
        _bump(self.counts, "kernel_build_calls")
        _fft_count(self.counts, hw, 1, kernel=True)
        return self.base._otf(*hw, like)

    def blur(self, value, *, adjoint=False):
        self.base._tensor(value)
        _bump(self.counts, "blur_adjoint_calls" if adjoint else "blur_calls")
        self._blur_work(value, tuple(value.shape[-2:]))
        return self.base.blur(value, adjoint=adjoint)

    @property
    def dataset_id(self):
        return self.base.dataset_id

    def _blur_work(self, value, hw):
        h, w = hw
        planes = int(value.shape[0] * value.shape[1])
        _bump(self.counts, "kernel_build_calls")
        _fft_count(self.counts, hw, 1, kernel=True)
        _fft_count(self.counts, hw, planes)
        _fft_count(self.counts, hw, planes, inverse=True)

    def spatial(self, value):
        self.base._tensor(value)
        h, w = value.shape[-2:]
        if h % self.scale or w % self.scale:
            raise ValueError("Spatial input must be divisible by frozen scale")
        _bump(self.counts, "A_calls")
        self._blur_work(value, (h, w))
        return self.base.spatial(value)

    def spatial_adjoint(self, value, output_hw):
        self.base._tensor(value)
        if tuple(output_hw) != (value.shape[-2] * self.scale, value.shape[-1] * self.scale):
            raise ValueError("A* output must be the original HR grid")
        _bump(self.counts, "AT_calls")
        self._blur_work(value, tuple(output_hw))
        return self.base.spatial_adjoint(value, tuple(output_hw))

    def spectral(self, value):
        self.base._tensor(value, self.hsi_channels)
        _bump(self.counts, "R_calls")
        _bump(self.counts, "R_input_elements", value.numel())
        return self.base.spectral(value)

    def spectral_adjoint(self, value):
        self.base._tensor(value, self.msi_channels)
        _bump(self.counts, "RT_calls")
        _bump(self.counts, "RT_input_elements", value.numel())
        return self.base.spectral_adjoint(value)

    def normal(self, value):
        _bump(self.counts, "normal_calls")
        return (self.spatial_adjoint(self.spatial(value), tuple(value.shape[-2:]))
                + self.spectral_adjoint(self.spectral(value)))

    def gradient(self, value, lr, ms):
        self.base.validate_pair(lr, ms)
        if tuple(value.shape) != (lr.shape[0], self.hsi_channels, *ms.shape[-2:]):
            raise ValueError("Gradient reconstruction grid differs")
        _bump(self.counts, "gradient_calls")
        return (self.spatial_adjoint(self.spatial(value) - lr, tuple(ms.shape[-2:]))
                + self.spectral_adjoint(self.spectral(value) - ms))

    def lipschitz_bound(self):
        return self.base.lipschitz_bound()



class ForwardContext:
    """One prediction only; no target, file path, fitted V state or persistent cache."""
    def __init__(self, lr, ms, op, counts, trace_policy):
        self.lr, self.ms, self.hw = lr, ms, tuple(ms.shape[-2:])
        self.op = CountedOperator(op, counts)
        self.counts, self.trace_policy = counts, trace_policy
        self.cache, self.trace = {}, {}
        self.u = F.interpolate(lr, size=self.hw, mode="bilinear", align_corners=False)
        self.bump("anchor_interpolation_calls")

    def bump(self, key, amount=1):
        _bump(self.counts, key, amount)

    def gradient(self, value):
        return self.op.gradient(value, self.lr, self.ms)

    def call(self, module, value, *, name="learned_module"):
        finite(value, name + " input")
        self.bump(name + "_calls")
        return finite(module(value), name + " output")

    def record(self, key, value, *, training=False):
        if self.trace_policy == "off":
            return
        if key in self.trace:
            raise ValueError("Duplicate trace key: " + key)
        self.trace[key] = value if training and self.trace_policy == "training" else _detach(value)

    def finish(self, value):
        finite(value, "raw reconstruction")
        if (tuple(value.shape) != (self.lr.shape[0], self.op.hsi_channels, *self.hw)
                or value.dtype != self.lr.dtype or value.device != self.lr.device):
            raise ValueError("Output must preserve full C, entire native grid, dtype and device")
        image = value.clamp(0, 1)
        self.record("output/clip_fraction", (image != value).to(value.dtype).mean())
        self.record("output/raw_min", value.amin())
        self.record("output/raw_max", value.amax())
        self.bump("output_clip_calls")
        return Reconstruction(image, self.trace, dict(self.counts))


class NextGenModel(nn.Module, ABC):
    """New paths implement reconstruct directly; U01 remains a separate comparator."""
    def __init__(self, hsi_channels, msi_channels):
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (hsi_channels, msi_channels)):
            raise ValueError("Positive integer channel counts required")
        self.hsi_channels, self.msi_channels = hsi_channels, msi_channels

    def forward(self, lr, ms, op):
        return self.forward_with_trace(lr, ms, op, trace_policy="off").image

    def forward_with_trace(self, lr, ms, op, *, trace_policy="diagnostic"):
        counts = {"full_model_forward_calls": 1}
        try:
            if trace_policy not in ("off", "diagnostic", "training"):
                raise ValueError("Unknown trace policy")
            if torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled():
                raise ValueError("Autocast is not registered for N activities")
            require_frozen_operator(op)
            op.validate_pair(lr, ms)
            if lr.requires_grad or ms.requires_grad:
                raise ValueError("Observed inputs must be detached")
            if (self.hsi_channels, self.msi_channels) != (op.hsi_channels, op.msi_channels):
                raise ValueError("Candidate/operator channels differ")
            for parameter in self.parameters():
                finite(parameter, "model parameter")
                if parameter.device != lr.device or parameter.dtype != lr.dtype:
                    raise ValueError("Model, observations and response dtype/device must agree")
            ctx = ForwardContext(lr, ms, op, counts, trace_policy)
            result = self.reconstruct(ctx)
            if not isinstance(result, Reconstruction):
                raise TypeError("Concrete candidates must return ctx.finish(image)")
            return result
        except NextGenFailure:
            raise
        except (KeyboardInterrupt, SystemExit) as exc:
            exc._nextgen_counts = dict(counts)
            raise
        except Exception as exc:
            raise NextGenFailure(type(self).__name__ + ": " + str(exc), counts) from exc

    @abstractmethod
    def reconstruct(self, ctx):
        raise NotImplementedError("Only registered concrete candidates can reconstruct")


def conv_stack(in_channels, width, out_channels, *, depth=3):
    if any(type(v) is not int or v < 1 for v in (in_channels, width, out_channels, depth)) or depth < 2:
        raise ValueError("Explicit positive convolution dimensions and depth >=2 required")
    layers = [nn.Conv2d(in_channels, width, 3, padding=1), nn.GELU()]
    for _ in range(depth - 2):
        layers.extend((nn.Conv2d(width, width, 3, padding=1), nn.GELU()))
    layers.append(nn.Conv2d(width, out_channels, 3, padding=1))
    return nn.Sequential(*layers)


def check_int(value, name, *, minimum=1, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(name + " has an unregistered integer value")
    return value


def check_float(value, name, *, minimum=0.0, maximum=None):
    if (type(value) not in (int, float) or not math.isfinite(value) or value < minimum
            or (maximum is not None and value > maximum)):
        raise ValueError(name + " has an unregistered finite value")
    return float(value)


class U01BaseN(NextGenModel):
    """Same U01 architecture; this new recipe is not a historic activity receipt."""
    candidate_id = "U01_BASE_N"
    def __init__(self, hsi_channels, msi_channels, stages=6, width=32):
        super().__init__(hsi_channels, msi_channels)
        self.stages = check_int(stages, "stages")
        self.width = check_int(width, "width")
        self.step_raw = nn.Parameter(torch.zeros(stages))
        self.gain_raw = nn.Parameter(torch.zeros(stages))
        self.priors = nn.ModuleList(conv_stack(2*hsi_channels+msi_channels, width, hsi_channels)
                                    for _ in range(stages))

    def reconstruct(self, ctx):
        x = ctx.u
        for k in range(self.stages):
            step = 1.8 * torch.sigmoid(self.step_raw[k]) / ctx.op.lipschitz_bound()
            z = x - step * ctx.gradient(x)
            d = 0.1 * torch.sigmoid(self.gain_raw[k]) * torch.tanh(
                ctx.call(self.priors[k], torch.cat((z, ctx.u, ctx.ms), 1), name="u01_prior"))
            raw = z + d
            x = raw.clamp(0, 1)
            ctx.record(f"stage_{k}/clip_fraction", (raw != x).to(x.dtype).mean())
            ctx.bump("u01_stage_calls")
        return ctx.finish(x)

def fixed_cg(apply, rhs, steps, x0=None, ctx=None, label="cg", atol=1e-8):
    """Finite differentiable SPD CG, with explicit zero-residual and curvature handling.

    A tolerance may freeze converged samples; this is not an exact inverse.
    A nonpositive active p^T H p fails rather than silently changing H.
    """
    check_int(steps, "CG steps")
    check_float(atol, "CG absolute tolerance", minimum=0)
    finite(rhs, label + " rhs")
    x = torch.zeros_like(rhs) if x0 is None else x0
    if x.shape != rhs.shape:
        raise ValueError("CG initial shape differs")
    r = rhs - apply(x)
    p = r
    rr = sum_sample(r.square())
    shape = (rhs.shape[0],) + (1,) * (rhs.ndim - 1)
    active = rr.detach() > atol * atol
    actual = 0
    for _ in range(steps):
        if not bool(active.any()):
            break
        ap = finite(apply(p), label + " operator output")
        den = sum_sample(p * ap)
        if bool((den.detach()[active] <= 0).any()):
            raise FloatingPointError(label + " nonpositive curvature")
        safe_den = torch.where(active, den, torch.ones_like(den))
        alpha = torch.where(active, rr / safe_den, torch.zeros_like(rr))
        x = x + alpha.reshape(shape) * p
        r = r - alpha.reshape(shape) * ap
        new_rr = sum_sample(r.square())
        next_active = active & (new_rr.detach() > atol * atol)
        beta = torch.where(next_active, new_rr / torch.where(active, rr, torch.ones_like(rr)),
                           torch.zeros_like(rr))
        p = torch.where(next_active.reshape(shape), r + beta.reshape(shape) * p,
                        torch.zeros_like(p))
        rr, active = new_rr, next_active
        actual += 1
        if ctx is not None:
            ctx.bump(label + "_iterations")
    if actual == 0:
        # Keep the executed residual graph on an all-samples initial stop.
        # This is the stopped finite algorithm's zero response to rhs/system
        # parameters, not the implicit derivative of an exact inverse.
        x = x + r * 0.0
    true_r = finite(rhs - apply(x), label + " true residual")
    report = {"iterations": actual,
              "relative_residual": (sum_sample(true_r.square()).sqrt()
                                    / sum_sample(rhs.square()).sqrt().clamp_min(1e-12)),
              "absolute_residual": sum_sample(true_r.square()).sqrt()}
    if ctx is not None:
        ctx.record(label + "/solve", report)
    return finite(x, label + " solution"), report
