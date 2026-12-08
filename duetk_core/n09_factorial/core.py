"""PSD channel/pixel block restrictions, with matched local kernel trace.

The separated baseline retains learned W and valid spatial/spectral relations.
All restrictions use the SAME conditioned J=W*D W before normalization.
"""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from ..n09_minimal.core import MinimalN09
from ..fine_attribution.n09 import valid_masks

SPECS={
 'B0_SEPARATE_FIXED':dict(joint=False,condition=False),
 'B1_JOINT_FIXED':dict(joint=True,condition=False),
 'B2_SEPARATE_CONDITION':dict(joint=False,condition=True),
 'B3_JOINT_CONDITION':dict(joint=True,condition=True),
}
COUNTS=dict(zip(SPECS,[35857,35857,37468,37468]))

def separated_relation(x,weight,gate,*,block=16,recompute=True):
    """Half channel-block diagonal + half pixel-block diagonal of W*D W.

    Channel chunking and activation recomputation only bound intermediate
    memory. They do not tile the observation grid or change the operator.
    """
    batch,channels,h,w=x.shape;features=weight.shape[0]
    if tuple(gate.shape)!=(batch,features,h,w):raise ValueError('Fixed full-grid D geometry differs')
    spatial=[]
    def channel_action(z,filters,g):
        c=z.shape[1]
        grouped=filters.permute(1,0,2,3).reshape(c*features,1,3,3)
        a=F.conv2d(z,grouped,padding=1,groups=c).reshape(batch,c,features,h,w)
        a=(a*g[:,None]).reshape(batch,c*features,h,w)
        return F.conv_transpose2d(a,grouped,padding=1,groups=c)
    for begin in range(0,channels,block):
        z=x[:,begin:begin+block];filters=weight[:,begin:begin+block]
        if recompute and torch.is_grad_enabled():
            value=checkpoint(channel_action,z,filters,gate,use_reentrant=False,preserve_rng_state=False)
        else:value=channel_action(z,filters,gate)
        spatial.append(value)
    spatial=torch.cat(spatial,1)
    masks=valid_masks(x);spectral=torch.zeros_like(x)
    for index,(ky,kx) in enumerate(( (y,z) for y in range(3) for z in range(3) )):
        wk=weight[:,:,ky:ky+1,kx:kx+1]
        # For a source pixel q and analysis tap t, the relevant analysis
        # location is q-t. It uses D(q-t), not D(q); no wrap across boundaries.
        shifted=torch.roll(gate,(ky-1,kx-1),(-2,-1))*masks[index]
        a=F.conv2d(x,wk)*shifted
        spectral=spectral+F.conv_transpose2d(a,wk)
    return .5*(spatial+spectral)

class FactorialN09(MinimalN09):
    def __init__(self,hsi_channels,msi_channels,*,factorial):
        if factorial not in SPECS:raise ValueError('Unknown four-cell factorial identity')
        definition=SPECS[factorial]
        super().__init__(hsi_channels,msi_channels,variant='A3_DC' if definition['condition'] else 'A7_JOINT_FIXED')
        self.factorial=factorial;self.factorial_spec=dict(definition)
        self._n09_factorial=dict(variant=factorial,**definition,
            complete_condition='D+C+one_shared_learned_lambda' if definition['condition'] else 'D=I,C=I,lambda=.05',
            relation='full W*D W' if definition['joint'] else '.5 channel-block(J)+.5 pixel-block(J), J=W*D W',
            trace='same exact diagonal/trace at same W,D,including boundaries',
            norm_factor_gradients=True,maximum_CG=12,kernel_floor=.05,
            channel_block16_recompute=True,observation_grid_tiled=False,
            learns_W_in_every_cell=True,performance_drop_not_guaranteed=True)
    def prepare_system(self,lr,ms,op,anchor):
        full,diag,gate,conditions,metric=super().prepare_system(lr,ms,op,anchor)
        if self.factorial_spec['joint']:return full,diag,gate,conditions,metric
        w=self.normalized_weight();gain=self.local_gain.sigmoid();factor=diag['normalization_factor']
        def kernel(x):return self.kernel_floor*x+gain*factor*separated_relation(x,w,gate)
        diag=dict(diag,relation='separate_channel_and_pixel_blocks',trace_shared_with_unrestricted_kernel=True)
        return kernel,diag,gate,conditions,metric

def build_core(suffix,config,op):
    return FactorialN09(op.hsi_channels,op.msi_channels,factorial=suffix)
