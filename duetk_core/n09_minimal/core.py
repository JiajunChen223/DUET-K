"""Minimal conditional quadratic kernel with genuinely removed absent modules.

Historical initializer is a boundary-only tensor bridge, released before the
minimal model is registered. Forward never dispatches into a variant family.
Exact analytical trace applies to this local W*D W factor only.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from ..nextgen.common import NextGenModel,fixed_cg,finite
from ..nextgen.types import digest
from ..n09_enhance.core import condition_features,analysis_energy
from ..n09_clean.core import tap_energy,trace_from_taps
from ..n09_coupling.core import probe_trace,signs,rms_maps

SPECS={
 'A0_DUAL_PROBE_Q':dict(features=24,D=True,C=True,Q=True,strength='dual',trace='probe'),
 'A1_SHARED_PROBE_Q':dict(features=24,D=True,C=True,Q=True,strength='shared',trace='probe'),
 'A2_SHARED_EXACT_Q':dict(features=24,D=True,C=True,Q=True,strength='shared',trace='exact'),
 'A3_DC':dict(features=24,D=True,C=True,Q=False,strength='shared',trace='exact'),
 'A4_D':dict(features=24,D=True,C=False,Q=False,strength='shared',trace='exact'),
 'A5_C':dict(features=24,D=False,C=True,Q=False,strength='shared',trace='exact'),
 'A6_JOINT_SHARED':dict(features=24,D=False,C=False,Q=False,strength='shared',trace='exact'),
 'A7_JOINT_FIXED':dict(features=24,D=False,C=False,Q=False,strength='fixed',trace='exact'),
 'A8_DC_F16':dict(features=16,D=True,C=True,Q=False,strength='shared',trace='exact'),
 'A9_DC_F12':dict(features=12,D=True,C=True,Q=False,strength='shared',trace='exact'),
}
EXPECTED_LN01=dict(zip(SPECS,[37565,37564,37564,37468,37370,36292,35858,35857,25124,18952]))

def initialization_bridge(channels,ms_channels):
    """Exact seed0 ancestor tensors, not weights from a trained experiment.

    This adapter preserves old comparisons without registering unused historic
    modules. It is outside the reconstruction graph and state_dict.
    """
    from ..n09_targeted.core import TargetedN09
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        parent=TargetedN09(channels,ms_channels,replacement='S1_STRENGTH',features=24,
            cg_steps=12,kernel_floor=.05,ridge=.05,width=32,landmarks=16)
        state={k:v.detach().clone() for k,v in parent.state_dict().items()}
    return state

class MinimalN09(NextGenModel):
    def __init__(self,hsi_channels,msi_channels,*,variant,initialization=None):
        super().__init__(hsi_channels,msi_channels)
        if variant not in SPECS:raise ValueError('Unregistered minimal attribution variant')
        self.variant=variant;self.spec=dict(SPECS[variant]);f=self.spec['features']
        self.cg_steps=12;self.kernel_floor=.05;self.ridge=.05
        state=initialization_bridge(hsi_channels,msi_channels) if initialization is None else initialization
        self.parent_analysis_digest=digest(state['analysis_weight'])
        self.analysis_weight=nn.Parameter(state['analysis_weight'][:f].clone())
        self.local_gain=nn.Parameter(state['local_gain'].clone())
        self.register_buffer('reference_tap_energy',state['reference_tap_energy'].clone())
        conditional=self.spec['D'] or self.spec['C']
        if conditional:
            n=8 if self.spec['Q'] else 6
            self.conditioner=nn.Sequential(nn.Conv2d(n,48,1),nn.GELU())
            with torch.no_grad():
                self.conditioner[0].weight.copy_(state['gate_net.0.weight'][:,:n])
                self.conditioner[0].bias.copy_(state['gate_net.0.bias'])
        if self.spec['D']:
            self.kernel_head=nn.Conv2d(48,f,1)
            with torch.no_grad():
                self.kernel_head.weight.copy_(state['gate_net.2.weight'][:f])
                self.kernel_head.bias.copy_(state['gate_net.2.bias'][:f])
        if self.spec['C']:
            self.metric_head=nn.Conv2d(48,2,1)
            with torch.no_grad():
                self.metric_head.weight.copy_(state['metric_head.weight'])
                self.metric_head.bias.copy_(state['metric_head.bias'])
        if self.spec['strength']!='fixed':
            self.strength_logits=nn.Parameter(torch.zeros(2 if self.spec['strength']=='dual' else 1))
        self.mechanism_maps={}
        self._n09_minimal=dict(variant=variant,**self.spec,CG_maximum=12,
            floor=.05,removed_heads_physically_absent=True,output_bands=hsi_channels,
            reference_access=False,trace_formula_scope='local zero-padded W*D W only')

    def normalized_weight(self):
        return self.analysis_weight/self.analysis_weight.square().sum().sqrt().clamp_min(1e-6)

    def strengths(self):
        if self.spec['strength']=='fixed':return self.analysis_weight.new_full((2,),self.ridge)
        value=self.ridge*torch.exp(math.log(10)*self.strength_logits.tanh())
        return value if value.numel()==2 else value.expand(2)

    def common_initialization_state(self):
        return dict(parent_analysis_digest=self.parent_analysis_digest,local_gain=self.local_gain,
            reference_tap_energy=self.reference_tap_energy)

    def prepare_system(self,lr,ms,op,anchor):
        w=self.normalized_weight();hw=tuple(anchor.shape[-2:]);f=self.spec['features'];batch=anchor.shape[0]
        fw=lambda x:F.conv2d(x,w,padding=1)
        at=lambda z:F.conv_transpose2d(z,w,padding=1)
        target=trace_from_taps(self.reference_tap_energy,hw)
        maps={};counts=dict(condition_maps=0,kernel_response_probe_pairs=0,normalization_probe_forwards=0)
        if self.spec['D'] or self.spec['C']:
            conditions=condition_features(lr,ms,op,anchor);counts['condition_maps']=6
            if self.spec['Q']:
                provisional=(probe_trace(fw,anchor) if self.spec['trace']=='probe'
                    else trace_from_taps(tap_energy(w),hw).expand(batch))
                if self.spec['trace']=='probe':counts['normalization_probe_forwards']+=4
                scale=(target/provisional).sqrt().reshape(-1,1,1,1);eh=0;em=0
                for i in range(2):
                    z=signs(anchor,f,31013+i*1009);noise=signs(anchor,self.hsi_channels,41017+i*1013)
                    v=self.kernel_floor**.5*noise+self.local_gain.sigmoid().sqrt()*scale*at(z)
                    eh=eh+op.spatial(v).square().mean(1,keepdim=True)/2
                    em=em+op.spectral(v).square().mean(1,keepdim=True)/2
                extra=torch.cat((F.interpolate(eh,size=hw,mode='bilinear',align_corners=False),em),1)
                conditions=torch.cat((conditions,rms_maps(extra)),1)
                maps['kernel_response_maps']=extra;counts['kernel_response_probe_pairs']=2
            hidden=self.conditioner(conditions)
        else:conditions=None
        gate=1+.5*self.kernel_head(hidden).tanh() if self.spec['D'] else anchor.new_ones(batch,f,*hw)
        if self.spec['C']:
            raw=1+.5*self.metric_head(hidden).tanh()
            ch=F.adaptive_avg_pool2d(raw[:,0:1],lr.shape[-2:]);cm=raw[:,1:2]
            ch=ch/ch.mean((-2,-1),keepdim=True);cm=cm/cm.mean((-2,-1),keepdim=True)
        else:
            ch=anchor.new_ones(batch,1,*lr.shape[-2:]);cm=anchor.new_ones(batch,1,*hw)
        root=gate.sqrt();tf=lambda x:root*fw(x);ta=lambda z:at(root*z)
        if self.spec['trace']=='probe':
            actual=probe_trace(tf,anchor);counts['normalization_probe_forwards']+=4
        else:
            actual=(analysis_energy(w,hw,1)*gate).sum((1,2,3))
        if not bool(torch.isfinite(actual).all()) or bool((actual<=1e-12).any()):raise ValueError('Degenerate exact/probe trace')
        factor=(target/actual).reshape(-1,1,1,1);gain=self.local_gain.sigmoid()
        def kernel(x):return self.kernel_floor*x+gain*factor*ta(tf(x))
        strengths=self.strengths()
        metric=(ch*(self.ridge/strengths[0]),cm*(self.ridge/strengths[1]))
        diag=dict(reference_trace=target,current_factor_trace=actual,normalization_factor=factor,
            local_gain=gain,trace_kind=self.spec['trace'],construction_counts=counts)
        maps['ridge_HS_MS']=strengths
        if self.spec['D']:maps['D']=gate
        if self.spec['C']:maps.update(C_HS_before_strength=ch,C_MS_before_strength=cm)
        self.mechanism_maps={k:v.detach() for k,v in maps.items()}
        return kernel,diag,gate,conditions,metric

    def prepare_kernel(self,lr,ms,op,anchor):
        kernel,diag,gate,conditions,_=self.prepare_system(lr,ms,op,anchor)
        return kernel,diag,gate if self.spec['D'] else None,conditions

    def reconstruct(self,ctx):
        k,diag,g,c,metric=self.prepare_system(ctx.lr,ctx.ms,ctx.op,ctx.u)
        nh=ctx.lr[0].numel()
        def join(a,b):return torch.cat((a.flatten(1),b.flatten(1)),1)
        def split(z):return z[:,:nh].reshape_as(ctx.lr),z[:,nh:].reshape_as(ctx.ms)
        def lift(z):
            a,b=split(z);return ctx.op.spatial_adjoint(a,ctx.hw)+ctx.op.spectral_adjoint(b)
        def measure(x):return join(ctx.op.spatial(x),ctx.op.spectral(x))
        def counted(x):ctx.bump('minimal_kernel_calls');return k(x)
        def system(z):
            a,b=split(z)
            return measure(counted(lift(z)))+self.ridge*join(a/metric[0],b/metric[1])
        rhs=join(ctx.lr,ctx.ms)-measure(ctx.u)
        alpha,_=fixed_cg(system,rhs,self.cg_steps,ctx=ctx,label='dual_cg')
        image=ctx.u+counted(lift(alpha));ctx.record('kernel',diag)
        return ctx.finish(finite(image))
