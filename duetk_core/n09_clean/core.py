"""Global-free reconstruction core and fixed-dose relation replacement controls."""
from __future__ import annotations
import torch
from torch import nn
from ..nextgen.common import NextGenModel,fixed_cg,finite
from ..nextgen.n09 import N09
from ..fine_attribution.n09 import apply_local,valid_masks

SUFFIXES=('D0_ISOTROPIC','D1_SPATIAL','D2_SPECTRAL','D3_ADDITIVE','D4_JOINT','D5_FIXED_JOINT')

def tap_energy(weight):return weight.square().sum((0,1))

def trace_from_taps(energy,hw):
    """Exact trace of zero-padded W*W, including every valid border tap."""
    h,w=hw
    counts=energy.new_tensor([[max(0,h-abs(y-1))*max(0,w-abs(x-1)) for x in range(3)] for y in range(3)])
    return (energy*counts).sum()

def relation_action(x,weight,variant,reference_energy,*,match_strength=True):
    """Image-space kernel component before gain/floor; no dense matrices.

    D0-D3 are two half-dose slots: I/I, S/I, I/C, S/C. J and fixedJ
    use the complete joint relation at the same mean-trace budget. Fixed initial
    normalized tap energies define that budget for each grid, never V scores.
    """
    if variant not in SUFFIXES:raise ValueError('Unknown clean N09 control')
    h,w=x.shape[-2:];channels=x.shape[1]
    target=trace_from_taps(reference_energy,(h,w))
    actual=trace_from_taps(tap_energy(weight),(h,w))
    if not bool(torch.isfinite(target)&torch.isfinite(actual)) or bool((target<=0)|(actual<=1e-12)):
        raise ValueError('Degenerate trace-normalized relation')
    factor=target/actual if match_strength else actual.new_ones(())
    unit=x*(target/(channels*h*w))
    if variant=='D0_ISOTROPIC':return unit
    if variant in ('D4_JOINT','D5_FIXED_JOINT'):
        return factor*apply_local(x,weight,'A0_LOCAL')
    spatial=None;spectral=None
    if variant in ('D1_SPATIAL','D3_ADDITIVE'):
        spatial=factor*apply_local(x,weight,'A1_SPATIAL_ONLY')
    if variant in ('D2_SPECTRAL','D3_ADDITIVE'):
        spectral=factor*apply_local(x,weight,'A2_SPECTRAL_ONLY')
    return .5*((unit if spatial is None else spatial)+(unit if spectral is None else spectral))

def make_relation(weight,variant,reference_energy,hw,channels,*,match_strength=True):
    """Precompute trace factors once; preserve their gradient through W."""
    h,w=hw
    target=trace_from_taps(reference_energy,hw)
    actual=trace_from_taps(tap_energy(weight),hw)
    if not bool(torch.isfinite(target)&torch.isfinite(actual)) or bool((target<=0)|(actual<=1e-12)):
        raise ValueError('Degenerate trace-normalized relation')
    factor=target/actual if match_strength else actual.new_ones(())
    unit_scale=target/(channels*h*w)
    masks=valid_masks(weight.new_empty(1,1,h,w)) if variant in ('D2_SPECTRAL','D3_ADDITIVE') else None
    def action(x):
        if variant=='D0_ISOTROPIC':return unit_scale*x
        if variant in ('D4_JOINT','D5_FIXED_JOINT'):return factor*apply_local(x,weight,'A0_LOCAL')
        space=(factor*apply_local(x,weight,'A1_SPATIAL_ONLY') if variant in ('D1_SPATIAL','D3_ADDITIVE') else unit_scale*x)
        spectrum=(factor*apply_local(x,weight,'A2_SPECTRAL_ONLY',masks) if variant in ('D2_SPECTRAL','D3_ADDITIVE') else unit_scale*x)
        return .5*(space+spectrum)
    return action,dict(reference_trace=target,current_raw_trace=actual,trace_normalization=factor,unit_scale=unit_scale)

class CleanN09(NextGenModel):
    candidate_id='N09'
    def __init__(self,hsi_channels,msi_channels,*,intervention,features=24,cg_steps=12,
                 kernel_floor=.05,ridge=.05,width=32,landmarks=16,match_strength=True):
        super().__init__(hsi_channels,msi_channels)
        if intervention not in SUFFIXES:raise ValueError('Unknown clean N09 intervention')
        # Draw the original constructor once solely to retain the recorded local
        # initialization. No global parameter/module is registered or retained.
        original=N09(hsi_channels,msi_channels,width=width,features=features,
            landmarks=landmarks,cg_steps=cg_steps,kernel_floor=kernel_floor,ridge=ridge)
        self.analysis_weight=nn.Parameter(original.analysis_weight.detach().clone())
        self.local_gain=nn.Parameter(original.local_gain.detach().clone())
        del original
        self.intervention=intervention;self.cg_steps=cg_steps
        self.kernel_floor=kernel_floor;self.ridge=ridge;self.match_strength=match_strength
        initial=self.analysis_weight.detach()/self.analysis_weight.detach().square().sum().sqrt().clamp_min(1e-6)
        self.register_buffer('reference_tap_energy',tap_energy(initial).clone())
        if intervention in ('D0_ISOTROPIC','D5_FIXED_JOINT'):self.analysis_weight.requires_grad_(False)
        self._n09_clean=dict(variant=intervention,global_modules_present=False,
            no_free_image_head=True,scalar_gain_trainable=True,
            inactive_parameters=[n for n,p in self.named_parameters() if not p.requires_grad],
            strength_rule='fixed-initial mean trace per grid; rescale each learned relation every forward',
            strength_matched=match_strength,slots='I/I,S/I,I/C,S/C each at one-half fixed dose',
            gain_policy='same scalar sigmoid gain trainable in every cell; final total trace is reported, not forced equal after gains diverge',
            old_results_identity_preserved=True,reference_used_in_forward=False)

    def normalized_weight(self):
        return self.analysis_weight/self.analysis_weight.square().sum().sqrt().clamp_min(1e-6)

    def reconstruction_kernel(self,like):
        action,diagnostics=make_relation(self.normalized_weight(),self.intervention,
            self.reference_tap_energy,like.shape[-2:],like.shape[1],match_strength=self.match_strength)
        gain=self.local_gain.sigmoid()
        return lambda x:self.kernel_floor*x+gain*action(x),diagnostics

    def reconstruct(self,ctx):
        kernel,diagnostics=self.reconstruction_kernel(ctx.u)
        nh=self.hsi_channels*ctx.lr.shape[-2]*ctx.lr.shape[-1]
        def join(h,m):return torch.cat((h.flatten(1),m.flatten(1)),1)
        def split(z):return z[:,:nh].reshape_as(ctx.lr),z[:,nh:].reshape_as(ctx.ms)
        def lift(z):
            h,m=split(z)
            return ctx.op.spatial_adjoint(h,ctx.hw)+ctx.op.spectral_adjoint(m)
        def measure(x):return join(ctx.op.spatial(x),ctx.op.spectral(x))
        def counted_kernel(x):
            ctx.bump('n09_clean_kernel_calls');return kernel(x)
        rhs=join(ctx.lr,ctx.ms)-measure(ctx.u)
        def system(z):return measure(counted_kernel(lift(z)))+self.ridge*z
        alpha,_=fixed_cg(system,rhs,self.cg_steps,ctx=ctx,label='dual_cg')
        image=ctx.u+counted_kernel(lift(alpha))
        ctx.record('kernel/local_gain',self.local_gain.sigmoid())
        ctx.record('kernel/dual_elements',alpha.numel())
        ctx.record('kernel/full_mean_diagonal',
            self.kernel_floor+self.local_gain.sigmoid()*diagnostics['unit_scale'])
        for name,value in diagnostics.items():ctx.record('kernel/'+name,value)
        if ctx.trace_policy=='diagnostic':
            with torch.no_grad():
                ctx.record('preclip/HSI_half_mse',(ctx.op.spatial(image)-ctx.lr).square().mean()/2)
                ctx.record('preclip/MSI_half_mse',(ctx.op.spectral(image)-ctx.ms).square().mean()/2)
        return ctx.finish(finite(image))

def build_core(suffix,config,op):
    return CleanN09(op.hsi_channels,op.msi_channels,intervention=suffix,**config['model'])
