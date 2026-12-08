"""N09 Confluence: conditional matrix-valued kernel, observation-space dual.

The learned object is a reconstruction kernel, not an image/precision head.
Finite CG is an approximation of a fixed-condition SPD subproblem.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from .common import NextGenModel, conv_stack, check_int, check_float, finite, fixed_cg


def _conditioned_kernel(x, weight, phi, floor, local, global_gain):
    """Apply the fixed-condition SPD kernel without a dense spatial matrix."""
    b, c, h, w = x.shape
    a = F.conv2d(x, weight, padding=1)
    loc = F.conv_transpose2d(a, weight, padding=1)
    compact = torch.einsum("bqn,bcn->bcq", phi, x.flatten(2))
    shared = torch.einsum("bqn,bcq->bcn", phi, compact).reshape(b, c, h, w)
    return floor*x + local*loc + global_gain*shared


class N09(NextGenModel):
    candidate_id = "N09"

    def __init__(self, hsi_channels, msi_channels, width=32, features=24,
                 landmarks=16, cg_steps=12, kernel_floor=0.05, ridge=0.05):
        super().__init__(hsi_channels, msi_channels)
        self.width = check_int(width, "width")
        self.features = check_int(features, "features")
        self.landmarks = check_int(landmarks, "landmarks")
        self.cg_steps = check_int(cg_steps, "cg_steps")
        self.kernel_floor = check_float(kernel_floor, "kernel_floor", minimum=1e-6)
        self.ridge = check_float(ridge, "ridge", minimum=1e-6)
        self.landmark_net = conv_stack(hsi_channels + msi_channels, width, landmarks)
        self.analysis_weight = nn.Parameter(torch.empty(features, hsi_channels, 3, 3))
        nn.init.kaiming_uniform_(self.analysis_weight, a=math.sqrt(5))
        self.local_gain = nn.Parameter(torch.tensor(0.0))
        self.global_gain = nn.Parameter(torch.tensor(0.0))

    def reconstruct(self, ctx):
        b, c, h, w = ctx.u.shape
        # Each landmark is L2 normalized over all HR locations. No N x N matrix.
        logits = ctx.call(self.landmark_net, torch.cat((ctx.u, ctx.ms), 1),
                          name="kernel_conditioner")
        phi = torch.softmax(logits, dim=1).flatten(2)
        phi = phi / phi.square().sum(2, keepdim=True).sqrt().clamp_min(1e-12)
        phi = phi / math.sqrt(self.landmarks)
        # Same weight in zero-padded conv/conv_transpose is an exact transpose.
        weight = self.analysis_weight / self.analysis_weight.square().sum().sqrt().clamp_min(1e-6)
        local = torch.sigmoid(self.local_gain)
        global_ = torch.sigmoid(self.global_gain)

        def kernel(x):
            ctx.bump("conditional_kernel_calls")
            ctx.bump("kernel_local_analysis_calls")
            ctx.bump("kernel_local_transpose_calls")
            ctx.bump("kernel_landmark_projections", 2)
            return _conditioned_kernel(x, weight, phi, self.kernel_floor, local, global_)

        nh = c * ctx.lr.shape[-2] * ctx.lr.shape[-1]
        def join(a, m):
            return torch.cat((a.flatten(1), m.flatten(1)), 1)
        def split(z):
            return z[:, :nh].reshape_as(ctx.lr), z[:, nh:].reshape_as(ctx.ms)
        def lift(z):
            a, m = split(z)
            return ctx.op.spatial_adjoint(a, ctx.hw) + ctx.op.spectral_adjoint(m)
        def measure(x):
            return join(ctx.op.spatial(x), ctx.op.spectral(x))
        rhs = join(ctx.lr, ctx.ms) - measure(ctx.u)
        def system(z):
            return measure(kernel(lift(z))) + self.ridge*z
        alpha, _ = fixed_cg(system, rhs, self.cg_steps, ctx=ctx, label="dual_cg")
        image = ctx.u + kernel(lift(alpha))
        ctx.record("kernel/landmarks", self.landmarks)
        ctx.record("kernel/local_gain", local)
        ctx.record("kernel/global_gain", global_)
        ctx.record("kernel/dual_elements", alpha.numel())
        return ctx.finish(finite(image))
