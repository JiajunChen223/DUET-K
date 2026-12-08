"""Six fixed-observation linear factors and a common probe-normalized E2.

Every learned geometry/metric is constructed before CG. Adjoint actions are
explicit Euclidean transposes, including bilinear gather/scatter and graph
boundaries. No reference, fitted V statistic, or inner-CG vector conditions K.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from ..n09_enhance.core import EnhancedN09,condition_features
from ..n09_clean.core import trace_from_taps
from ..nextgen.common import fixed_cg,finite
from ..nextgen.types import digest

SUFFIXES=('K00_E2_PROBE','K01_RELATION','K02_GEOMETRY','K03_METRIC',
          'K04_PATH','K05_SCALE','K06_CROSS')
COUNTS=dict(zip(SUFFIXES,[37369,43561,38251,37563,37468,25417,39722]))

def signs(like,channels,seed):
    """Local generator never consumes the trajectory RNG; backend is recorded."""
    g=torch.Generator(device=like.device);g.manual_seed(int(seed))
    return torch.randint(0,2,(like.shape[0],channels,*like.shape[-2:]),
        generator=g,device=like.device,dtype=torch.int8).to(like.dtype).mul(2).sub(1)

def rms_maps(x):
    return x/x.square().mean((-2,-1),keepdim=True).sqrt().clamp_min(1e-6)

def probe_trace(action,like,count=4):
    """Differentiable Hutchinson estimate sum||Tz||^2, not an exact trace."""
    values=[]
    for index in range(count):
        z=signs(like,like.shape[1],7919+104729*index)
        values.append(action(z).square().flatten(1).sum(1))
    estimate=torch.stack(values).mean(0)
    if not bool(torch.isfinite(estimate).all()) or bool((estimate<=1e-12).any()):
        raise ValueError('Degenerate factor probe trace')
    return estimate

def geometry_weights(offset):
    """Nine zero-padded sampling sites; indices fixed, fractions differentiable."""
    b,_,h,w=offset.shape;yy,xx=torch.meshgrid(
        torch.arange(h,device=offset.device,dtype=offset.dtype),
        torch.arange(w,device=offset.device,dtype=offset.dtype),indexing='ij')
    result=[]
    for j in range(9):
        y=yy+(j//3-1)+offset[:,2*j];x=xx+(j%3-1)+offset[:,2*j+1]
        y0=y.floor();x0=x.floor();fy=y-y0;fx=x-x0;corners=[]
        for dy,dx,a in ((0,0,(1-fy)*(1-fx)),(0,1,(1-fy)*fx),
                        (1,0,fy*(1-fx)),(1,1,fy*fx)):
            iy=y0.long()+dy;ix=x0.long()+dx
            valid=(iy>=0)&(iy<h)&(ix>=0)&(ix<w)
            idx=(iy.clamp(0,h-1)*w+ix.clamp(0,w-1)).reshape(b,1,h*w)
            corners.append((idx,(a*valid).reshape(b,1,h*w)))
        result.append(corners)
    return result

def sample_site(x,corners,adjoint=False):
    b,c,h,w=x.shape;flat=x.flatten(2);out=torch.zeros_like(flat)
    for idx,weight in corners:
        ids=idx.expand(b,c,h*w)
        if adjoint:out=out.scatter_add(2,ids,flat*weight)
        else:out=out+flat.gather(2,ids)*weight
    return out.reshape_as(x)

def deform_factor(weight,offset):
    # Offsets shared across spectral channels allow channel projection BEFORE
    # gathering: exact same linear operator without a 166x9 sampled volume.
    sites=geometry_weights(offset)
    def forward(x):
        out=None
        for j in range(9):
            z=F.conv2d(x,weight[:,:,j//3:j//3+1,j%3:j%3+1])
            z=sample_site(z,sites[j]);out=z if out is None else out+z
        return out
    def adjoint(z):
        out=None
        for j in range(9):
            x=sample_site(z,sites[j],True)
            x=F.conv_transpose2d(x,weight[:,:,j//3:j//3+1,j%3:j%3+1])
            out=x if out is None else out+x
        return out
    return forward,adjoint

def graph_action(x,edges):
    """Nonperiodic symmetric incidence Laplacian; right/down edges stored once."""
    dx=(x[...,1:]-x[...,:-1])*edges[:,0:1,:,:-1]
    dy=(x[...,1:,:]-x[...,:-1,:])*edges[:,1:2,:-1,:]
    return F.pad(dx,(1,0))-F.pad(dx,(0,1))+F.pad(dy,(0,0,1,0))-F.pad(dy,(0,0,0,1))

def path_filter(x,edges,tau,steps=6):
    """Fixed-degree Richardson polynomial for (I+tau G)^-1.

    Edge weights <=1 give eig(G)<=8; common step fixed for that interval.
    This is a symmetric LINEAR polynomial, not an adaptive nested CG.
    """
    rate=1/(1+8*tau);z=rate*x;term=x
    for _ in range(steps):
        term=(1-rate)*term-rate*tau*graph_action(term,edges)
        z=z+rate*term
    return z

def scale_basis(scale,sigma,like):
    axis=torch.arange(-2,3,device=like.device,dtype=like.dtype)/float(scale)
    y,x=torch.meshgrid(axis,axis,indexing='ij');width=math.sqrt(1+(float(sigma)/scale)**2)
    x=x/width;y=y/width;g=torch.exp(-.5*(x*x+y*y))
    basis=torch.stack((g,x*g,y*g,(x*x-1)*g,x*y*g,(y*y-1)*g))
    return basis/basis.flatten(1).norm(dim=1)[:,None,None].clamp_min(1e-6)

class CoupledN09(EnhancedN09):
    def __init__(self,hsi_channels,msi_channels,*,coupling,scale=3,sigma=2.,**kwargs):
        if coupling not in SUFFIXES:raise ValueError('Unknown coupling variant')
        super().__init__(hsi_channels,msi_channels,enhancement='E2_OBS_GATE',**kwargs)
        self.coupling=coupling;self.parent_analysis_digest=digest(self.analysis_weight.detach())
        if self.analysis_weight.shape[0]!=24:raise ValueError('Fixed24 features required')
        if coupling=='K01_RELATION':
            self.relation_net=nn.Sequential(nn.Conv2d(30,48,1),nn.GELU(),nn.Conv2d(48,96,1))
            nn.init.zeros_(self.relation_net[-1].weight);nn.init.zeros_(self.relation_net[-1].bias)
            self.register_buffer('relation_v',torch.eye(24)[:,:4])
        elif coupling=='K02_GEOMETRY':
            self.offset_head=nn.Conv2d(48,18,1)
            nn.init.zeros_(self.offset_head.weight);nn.init.zeros_(self.offset_head.bias)
        elif coupling=='K03_METRIC':
            old=self.gate_net[0];self.gate_net[0]=nn.Conv2d(8,48,1)
            with torch.no_grad():
                self.gate_net[0].weight.zero_();self.gate_net[0].weight[:,:6].copy_(old.weight)
                self.gate_net[0].bias.copy_(old.bias)
            self.metric_head=nn.Conv2d(48,2,1)
            nn.init.zeros_(self.metric_head.weight);nn.init.zeros_(self.metric_head.bias)
        elif coupling=='K04_PATH':
            self.edge_head=nn.Conv2d(48,2,1);self.path_logit=nn.Parameter(torch.tensor(-2.))
            nn.init.zeros_(self.edge_head.weight);nn.init.zeros_(self.edge_head.bias)
        elif coupling=='K05_SCALE':
            basis=scale_basis(scale,sigma,self.analysis_weight)
            padded=F.pad(self.analysis_weight.detach(),(1,1,1,1))
            coef=torch.einsum('acp,pj->acj',padded.flatten(2),torch.linalg.pinv(basis.flatten(1)))
            self.scale_coefficients=nn.Parameter(coef);del self.analysis_weight
            self.register_buffer('continuous_basis',basis)
        elif coupling=='K06_CROSS':
            self.cross_h=nn.Conv2d(48,24,1);self.cross_m=nn.Conv2d(48,24,1)
            for head in (self.cross_h,self.cross_m):
                nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
            self.cross_logit=nn.Parameter(torch.tensor(-2.))
        self._n09_coupling=dict(variant=coupling,probe_count=4,
            trace_kind='fixed_Rademacher_Frobenius_estimate_not_exact',probe_seeds=[7919+104729*i for i in range(4)],
            probe_rng='local_device_generator_no_trajectory_RNG_consumption',
            fixed_condition_during_CG=True,reference_access=False,feature_count=24,
            CG_maximum=12,full_spectral_output=True,uncertainty_claimed=False,
            scale_claim='K05 parameterization screen only; no cross-scale training or equivariance proof',
            paired_initialization='same parent raw W digest, gain and reference tap energy; K05 coefficients are derived projection')

    def common_initialization_state(self):
        return dict(parent_analysis_digest=self.parent_analysis_digest,
            local_gain=self.local_gain,reference_tap_energy=self.reference_tap_energy)

    def normalized_weight(self):
        if self.coupling=='K05_SCALE':
            weight=torch.einsum('acj,jyx->acyx',self.scale_coefficients,self.continuous_basis)
            return weight/weight.norm().clamp_min(1e-6)
        return super().normalized_weight()

    def prepare_system(self,lr,ms,op,anchor):
        w=self.normalized_weight();pad=w.shape[-1]//2;hw=anchor.shape[-2:]
        forward=lambda x:F.conv2d(x,w,padding=pad)
        transpose=lambda z:F.conv_transpose2d(z,w,padding=pad)
        conditions=condition_features(lr,ms,op,anchor);maps={};metric=None
        if self.coupling=='K03_METRIC':
            # A provisional no-gate kernel; two fixed latent/image probe pairs
            # estimate nonnegative observation response energies. No CG state.
            provisional_trace=probe_trace(forward,anchor)
            scale=(trace_from_taps(self.reference_tap_energy,hw)/provisional_trace).sqrt().reshape(-1,1,1,1)
            eh=0;em=0
            for i in range(2):
                z=signs(anchor,24,31013+i*1009)
                noise=signs(anchor,self.hsi_channels,41017+i*1013)
                v=self.kernel_floor**.5*noise+self.local_gain.sigmoid().sqrt()*scale*transpose(z)
                eh=eh+op.spatial(v).square().mean(1,keepdim=True)/2
                em=em+op.spectral(v).square().mean(1,keepdim=True)/2
            extra=torch.cat((F.interpolate(eh,size=hw,mode='bilinear',align_corners=False),em),1)
            conditions=torch.cat((conditions,rms_maps(extra)),1);maps['kernel_response_maps']=extra
        hidden=self.gate_net[1](self.gate_net[0](conditions))
        gate=1+.5*self.gate_net[2](hidden).tanh();root=gate.sqrt()
        tf=lambda x:root*forward(x)
        ta=lambda z:transpose(root*z)
        if self.coupling=='K01_RELATION':
            own=rms_maps(forward(anchor));raw=self.relation_net(torch.cat((conditions,own),1))
            u=raw.reshape(anchor.shape[0],24,4,*hw)*.1;v=self.relation_v
            # Keep batch explicit for both transforms (including batch>1 tests).
            def b(z):return z+torch.einsum('bfrhw,brhw->bfhw',u,torch.einsum('fr,bfhw->brhw',v,z))
            def bt(z):return z+torch.einsum('fr,brhw->bfhw',v,torch.einsum('bfrhw,bfhw->brhw',u,z))
            tf=lambda x:b(root*forward(x));ta=lambda z:transpose(root*bt(z))
            maps['relation_low_rank_U']=u
        elif self.coupling=='K02_GEOMETRY':
            offset=self.offset_head(hidden).tanh();df,dt=deform_factor(w,offset)
            tf=lambda x:root*df(x);ta=lambda z:dt(root*z);maps['offsets_yx']=offset
        elif self.coupling=='K03_METRIC':
            raw=1+.5*self.metric_head(hidden).tanh()
            ch=F.adaptive_avg_pool2d(raw[:,0:1],lr.shape[-2:]);cm=raw[:,1:2]
            ch=ch/ch.mean((-2,-1),keepdim=True);cm=cm/cm.mean((-2,-1),keepdim=True)
            metric=(ch,cm);maps['metric_HS']=ch;maps['metric_MS']=cm
        elif self.coupling=='K04_PATH':
            edges=self.edge_head(hidden).sigmoid();tau=self.path_logit.sigmoid()
            pf=lambda z:path_filter(z,edges,tau)
            tf=lambda x:pf(root*forward(x));ta=lambda z:transpose(root*pf(z))
            maps['graph_right_down_weights']=edges;maps['diffusion_tau']=tau
        elif self.coupling=='K06_CROSS':
            rh=(1+.5*self.cross_h(hidden).tanh()).sqrt()
            rm=(1+.5*self.cross_m(hidden).tanh()).sqrt();eta=self.cross_logit.sigmoid()/math.sqrt(2)
            # ||A||<=1 for normalized blur then point restriction.
            # Frobenius^2 is a deterministic upper bound of ||R||_2^2.
            rbound=op.response.square().sum().clamp_min(1e-6)
            qh=lambda x:op.spatial_adjoint(op.spatial(x),hw)
            qm=lambda x:op.spectral_adjoint(op.spectral(x))/rbound
            tf=lambda x:root*forward(x)+eta*(rh*forward(qh(x))+rm*forward(qm(x)))
            ta=lambda z:transpose(root*z)+eta*(qh(transpose(rh*z))+qm(transpose(rm*z)))
            maps['cross_gate_HS']=rh.square();maps['cross_gate_MS']=rm.square();maps['cross_eta']=eta
        target=trace_from_taps(self.reference_tap_energy,hw)
        estimate=probe_trace(tf,anchor);factor=(target/estimate).reshape(-1,1,1,1)
        gain=self.local_gain.sigmoid()
        def kernel(x):return self.kernel_floor*x+gain*factor*ta(tf(x))
        diag=dict(reference_trace=target,estimated_factor_trace=estimate,
            normalization_factor=factor,local_gain=gain,probe_count=4,
            probe_backend=anchor.device.type,probe_estimate_not_exact=True)
        # Export-only detached maps; never consulted by the reconstruction.
        self.mechanism_maps={k:v.detach() for k,v in maps.items()}
        return kernel,diag,gate,conditions,metric

    def prepare_kernel(self,lr,ms,op,anchor):
        k,d,g,c,_=self.prepare_system(lr,ms,op,anchor);return k,d,g,c

    def reconstruct(self,ctx):
        k,diag,gate,conditions,metric=self.prepare_system(ctx.lr,ctx.ms,ctx.op,ctx.u)
        ctx.bump('fixed_kernel_condition_builds');ctx.bump('trace_factor_forward_probes',4)
        nh=self.hsi_channels*ctx.lr.shape[-2]*ctx.lr.shape[-1]
        def join(h,m):return torch.cat((h.flatten(1),m.flatten(1)),1)
        def split(z):return z[:,:nh].reshape_as(ctx.lr),z[:,nh:].reshape_as(ctx.ms)
        def lift(z):
            h,m=split(z);return ctx.op.spatial_adjoint(h,ctx.hw)+ctx.op.spectral_adjoint(m)
        def measure(x):return join(ctx.op.spatial(x),ctx.op.spectral(x))
        def counted(x):ctx.bump('coupled_kernel_calls');return k(x)
        def regularize(z):
            if metric is None:return self.ridge*z
            h,m=split(z);return self.ridge*join(h/metric[0],m/metric[1])
        rhs=join(ctx.lr,ctx.ms)-measure(ctx.u)
        alpha,_=fixed_cg(lambda z:measure(counted(lift(z)))+regularize(z),rhs,
            self.cg_steps,ctx=ctx,label='dual_cg')
        image=ctx.u+counted(lift(alpha))
        ctx.record('kernel',diag);ctx.record('gate/minimum',gate.amin());ctx.record('gate/maximum',gate.amax())
        if metric is not None:
            ctx.record('metric/HS_mean',metric[0].mean());ctx.record('metric/MS_mean',metric[1].mean())
        return ctx.finish(finite(image))

def build_core(suffix,config,op):
    return CoupledN09(op.hsi_channels,op.msi_channels,coupling=suffix,
        scale=op.scale,sigma=op.sigma,**config['model'])
