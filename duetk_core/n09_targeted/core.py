"""Fixed-condition SPD kernel replacements; input/loss/solver budget retained."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from ..n09_coupling.core import CoupledN09,deform_factor,probe_trace,rms_maps
from ..n09_clean.core import trace_from_taps

SUFFIXES=('S0_K03','S1_STRENGTH','S2_MSI_DETAIL','S3_GEOMETRY','S4_RELATION','S5_CONTEXT','S6_BAND_METRIC')
COUNTS=dict(zip(SUFFIXES,[37563,37565,37662,38445,43851,38043,37737]))

def difference(x,axis):
    return x-torch.roll(x,1,axis)
def difference_adjoint(x,axis):
    return x-torch.roll(x,-1,axis)

class LocalContext(nn.Module):
    def __init__(self):
        super().__init__();self.depthwise=nn.Conv2d(48,48,3,padding=1,groups=48)
        nn.init.zeros_(self.depthwise.weight);nn.init.zeros_(self.depthwise.bias)
    def forward(self,x):return x+.1*F.gelu(self.depthwise(x))

class TargetedN09(CoupledN09):
    def __init__(self,hsi_channels,msi_channels,*,replacement,**kwargs):
        if replacement not in SUFFIXES:raise ValueError('Unknown targeted replacement')
        super().__init__(hsi_channels,msi_channels,coupling='K03_METRIC',**kwargs)
        self.replacement=replacement
        if replacement=='S1_STRENGTH':
            self.strength_logits=nn.Parameter(torch.zeros(2))
        elif replacement=='S2_MSI_DETAIL':
            self.detail_head=nn.Conv2d(48,2,1);self.detail_logit=nn.Parameter(torch.tensor(-3.))
            nn.init.zeros_(self.detail_head.weight);nn.init.zeros_(self.detail_head.bias)
        elif replacement=='S3_GEOMETRY':
            self.offset_head=nn.Conv2d(48,18,1)
            nn.init.zeros_(self.offset_head.weight);nn.init.zeros_(self.offset_head.bias)
        elif replacement=='S4_RELATION':
            self.relation_net=nn.Sequential(nn.Conv2d(32,48,1),nn.GELU(),nn.Conv2d(48,96,1))
            nn.init.zeros_(self.relation_net[-1].weight);nn.init.zeros_(self.relation_net[-1].bias)
            self.register_buffer('relation_v',torch.eye(24)[:,:4])
        elif replacement=='S5_CONTEXT':
            self.gate_net[1]=nn.Sequential(self.gate_net[1],LocalContext())
        elif replacement=='S6_BAND_METRIC':
            self.hs_band_logits=nn.Parameter(torch.zeros(hsi_channels))
            self.ms_band_logits=nn.Parameter(torch.zeros(msi_channels))
        self._n09_targeted=dict(variant=replacement,parent='K03_METRIC',
            input_and_objective_unchanged=True,CG_maximum=12,normalization='fixed4-probe estimate',
            coefficient_conditions_fixed_within_CG=True,initial_full_function_equal_to_parent=replacement!='S2_MSI_DETAIL',
            S2_initial_function='small positive mixture, not identical to K03',
            output_spectral_scaling=False,all_bands_used_no_scoring_band_access=True,
            learned_strength_range=[.005,.5],novelty_or_performance_guaranteed=False)

    def prepare_system(self,lr,ms,op,anchor):
        parent,diag,gate,conditions,metric=super().prepare_system(lr,ms,op,anchor)
        if self.replacement in ('S0_K03','S5_CONTEXT'):
            return parent,diag,gate,conditions,metric
        hidden=self.gate_net[1](self.gate_net[0](conditions));maps=dict(self.mechanism_maps)
        if self.replacement=='S1_STRENGTH':
            # The effective lambda_h/lambda_m change only the diagonal system
            # regularizer; C's spatial maps remain unchanged and are recorded.
            strengths=.05*torch.exp(math.log(10)*self.strength_logits.tanh())
            metric=(metric[0]*(self.ridge/strengths[0]),metric[1]*(self.ridge/strengths[1]))
            maps['learned_HS_MS_ridge']=strengths
        elif self.replacement=='S6_BAND_METRIC':
            gh=1+.5*self.hs_band_logits.tanh();gm=1+.5*self.ms_band_logits.tanh()
            ch=metric[0]*gh[None,:,None,None];cm=metric[1]*gm[None,:,None,None]
            # Per-modality global mean1; per-channel normalization would cancel
            # the learned band factors and create a nonidentifiable mechanism.
            ch=ch/ch.mean((1,2,3),keepdim=True);cm=cm/cm.mean((1,2,3),keepdim=True)
            metric=(ch,cm);maps['band_HS_gains']=gh;maps['band_MS_gains']=gm
        else:
            w=self.normalized_weight();root=gate.sqrt();hw=anchor.shape[-2:]
            fw=lambda x:F.conv2d(x,w,padding=1)
            at=lambda z:F.conv_transpose2d(z,w,padding=1)
            if self.replacement=='S3_GEOMETRY':
                offset=self.offset_head(hidden).tanh();f,a=deform_factor(w,offset)
                tf=lambda x:root*f(x);ta=lambda z:a(root*z);maps['offset_yx']=offset
            elif self.replacement=='S4_RELATION':
                own=rms_maps(fw(anchor));raw=self.relation_net(torch.cat((conditions,own),1))
                u=.1*raw.reshape(anchor.shape[0],24,4,*hw);v=self.relation_v
                b=lambda z:z+torch.einsum('bfrhw,brhw->bfhw',u,torch.einsum('fr,bfhw->brhw',v,z))
                bt=lambda z:z+torch.einsum('fr,brhw->bfhw',v,torch.einsum('bfrhw,bfhw->brhw',u,z))
                tf=lambda x:b(root*fw(x));ta=lambda z:at(root*bt(z));maps['relation_low_rank_U']=u
            elif self.replacement=='S2_MSI_DETAIL':
                roots=(1+.5*self.detail_head(hidden).tanh()).sqrt()
                def tf(x):
                    z=op.spectral(x)
                    return torch.cat((roots[:,0:1]*difference(z,-1),roots[:,1:2]*difference(z,-2)),1)
                def ta(z):
                    zx,zy=z.split(self.msi_channels,1)
                    return op.spectral_adjoint(difference_adjoint(roots[:,0:1]*zx,-1)+difference_adjoint(roots[:,1:2]*zy,-2))
                maps['detail_xy_weights']=roots.square()
            estimate=probe_trace(tf,anchor);target=trace_from_taps(self.reference_tap_energy,hw)
            factor=(target/estimate).reshape(-1,1,1,1);gain=self.local_gain.sigmoid()
            if self.replacement=='S2_MSI_DETAIL':
                mix=.5*self.detail_logit.sigmoid();base_kernel=parent
                def kernel(x):
                    base_relation=base_kernel(x)-self.kernel_floor*x
                    return self.kernel_floor*x+(1-mix)*base_relation+mix*gain*factor*ta(tf(x))
                maps['detail_mix']=mix
            else:
                def kernel(x):return self.kernel_floor*x+gain*factor*ta(tf(x))
            parent=kernel;diag=dict(diag,replacement_trace_estimate=estimate,replacement_trace_factor=factor)
        self.mechanism_maps={k:v.detach() for k,v in maps.items()}
        diag=dict(diag,replacement=self.replacement)
        return parent,diag,gate,conditions,metric

def build_core(suffix,config,op):
    return TargetedN09(op.hsi_channels,op.msi_channels,replacement=suffix,scale=op.scale,sigma=op.sigma,**config['model'])
