"""Adaptador local. Element AI Inc. (2020), CC BY-NC 4.0, vendor/N-BEATS/LICENSE."""
import os,sys,random
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from .data import CFG,VENDOR,HM
import torch
import numpy as np
sys.path.insert(0,str(VENDOR))
from experiments.model import interpretable
from common.sampler import TimeseriesSampler
from common.torch.losses import mase_loss

torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def build(p,device=DEVICE):
    h,m=HM[p]
    args={k:v for k,v in CFG['model'].items() if k not in ('model_type','share_within_stack')}
    # Scoped compatibility with TrendBasis in NumPy >= 1.24.
    np.float=float
    try: net=interpretable(input_size=2*h,output_size=h,**args)
    finally: del np.float
    b=net.blocks
    assert len(b)==6 and b[0] is b[1] is b[2] and b[3] is b[4] is b[5] and b[0] is not b[3]
    assert not set(b[0].parameters()).intersection(b[3].parameters())
    for block,width,n in [(b[0],256,6),(b[3],2048,2*h)]:
        assert len(block.layers)==4 and block.layers[0].in_features==2*h
        assert all(l.out_features==width for l in block.layers)
        assert block.basis_parameters.out_features==n
    np.testing.assert_array_equal(b[3].basis_function.frequency[0],np.arange(h//2))
    expected=sum((2*h+1)*w+3*(w+1)*w+(w+1)*n for w,n in [(256,6),(2048,2*h)])
    assert sum(t.numel() for t in net.parameters() if t.requires_grad)==expected
    return net.to(device)

def draw(stream):
    # Read the suspended native generator immediately at yield. No extra RNG.
    batch=next(stream)
    local=stream.gi_frame.f_locals
    idx=local['sampled_ts_indices'].astype('i4')
    # Native limit < H*2, target mask alone cannot identify a full-horizon cut.
    return idx,local['cuts'].copy(),batch

def sampler(xs,h,size=1024):
    # Instrument only the cut assignment in the installed source, fail closed on changes.
    import inspect,textwrap
    src=textwrap.dedent(inspect.getsource(TimeseriesSampler.__iter__))
    assert src.count('sampled_ts_indices =')==src.count('insample_window =')==1
    src=src.replace('sampled_ts_indices =','cuts = np.empty(self.batch_size,dtype="i4")\n        sampled_ts_indices =').replace('insample_window =','cuts[i] = cut_point\n            insample_window =')
    ns={'np':np}
    exec(src,ns)
    return ns['__iter__'](TimeseriesSampler(xs,2*h,h,int(1.5*h),size))

def windows(xs,idx,t,h):
    x=np.zeros((len(t),2*h))
    y=np.zeros((len(t),h))
    length=np.empty(len(t),int)
    for j,(i,k) in enumerate(zip(idx,t)):
        s=xs[i]
        assert 0<k<=len(s)
        a=s[max(0,k-2*h):k]
        x[j,-len(a):]=a
        target=s[k:k+h]
        length[j]=len(target)
        y[j,:len(target)]=target
    return x,np.arange(2*h)[None,:]>=2*h-t[:,None],y,np.arange(h)[None,:]<length[:,None]

def normalize(batch,m,native=False):
    x,xm,y,ym=batch
    xm,ym=xm.astype(bool),ym.astype(bool)
    if native:
        c=np.zeros(len(x))
        s=np.ones(len(x))
        fallback=np.zeros(len(x),'u1')
    else:
        a=np.where(xm,x,np.nan)
        med=np.median if xm.all() else np.nanmedian
        c=med(a,axis=1)
        s=med(abs(a-c[:,None]),axis=1)
        fallback=(s==0).astype('u1')
        if fallback.any():
            z=s==0
            s[z]=np.nanstd(a[z],axis=1)
            fallback[s==0]=2
            s[s==0]=1
    pairs=xm[:,m:] & xm[:,:-m]
    d=(abs(x[:,m:]-x[:,:-m])*pairs).sum(1)/np.maximum(1,pairs.sum(1))
    meta=dict(center=c,scale=s,fallback=fallback,mase=d,nx=xm.sum(1).astype('u1'),ny=ym.sum(1).astype('u1'))
    return np.where(xm,(x-c[:,None])/s[:,None],0),xm,np.where(ym,(y-c[:,None])/s[:,None],0),ym,meta

def tensor(a,dev=DEVICE):
    return torch.as_tensor(a,dtype=torch.float32,device=dev)

def forward(net,x,mask,full=True,hidden=False):
    blocks=[]
    theta=[]
    activations=[]
    hooks=[]
    for b in [net.blocks[0],net.blocks[3]]:
        hooks.append(b.register_forward_hook(lambda mod,a,o:blocks.append((a[0],*o))))
        hooks.append(b.basis_parameters.register_forward_hook(lambda mod,a,o:theta.append(o)))
        if hidden:
            for layer in b.layers:
                hooks.append(layer.register_forward_hook(lambda mod,a,o:activations.append(o)))
    try: f=net(x,mask)
    finally:
        for hook in hooks: hook.remove()
    assert len(blocks)==len(theta)==6
    r,back,parts=[torch.stack(v,1) for v in zip(*blocks)]
    after=(r-back)*mask.flip(1)[:,None,:]
    torch.testing.assert_close(after[:,:-1],r[:,1:],atol=0,rtol=0)
    level=x[:,-1:]
    z=level
    for part in parts.unbind(1): z=z+part
    torch.testing.assert_close(f,z,atol=0,rtol=0)
    out=dict(theta=torch.cat(theta,1),energy=torch.stack([v.square().mean(-1) for v in (r,back,after,parts)],2))
    if full:
        out.update(level=level,parts=parts,stack=torch.stack([parts[:,:3].sum(1),parts[:,3:].sum(1)],1),
                   before=r.flip(2),after=after.flip(2),back=back.flip(2))
    if hidden:
        for j,v in enumerate(activations):
            out[f'pre{j}']=v
            out[f'post{j}']=v.relu()
    return f,out

def predict(f,meta,y,ym):
    v=f.detach().cpu().numpy()
    if not np.isfinite(v).all(): raise FloatingPointError('forecast')
    pred=meta['center'][:,None]+meta['scale'][:,None]*v
    error=np.where(ym,y-pred,np.nan)
    assert np.isfinite(error[ym]).all() and np.isnan(error[~ym]).all()
    return dict(**meta,normalized=v,pred=pred,error=error)

def update(net,opt,batch,m,step):
    x,xm,y,ym,meta=normalize(batch,m)
    valid=meta['mase']>0
    net.train()
    opt.zero_grad(set_to_none=True)
    f=net(tensor(x),tensor(xm))
    out=predict(f,meta,batch[2],ym)
    if not valid.any(): return out,None
    # Same H denominator as native MASE. Invalid windows removed before reduction.
    w=ym[valid]*(meta['scale'][valid]/meta['mase'][valid])[:,None]
    loss=((tensor(y[valid])-f[torch.as_tensor(valid,device=DEVICE)]).abs()*tensor(w)).mean()
    loss.backward()
    before=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    after=torch.linalg.vector_norm(torch.stack([v.grad.norm() for v in net.parameters() if v.grad is not None]))
    lr=opt.param_groups[0]['lr']
    opt.step()
    for g in opt.param_groups: g['lr']=.001*.5**(step//5000)
    return out,dict(step=step,loss=loss.item(),lr=lr,before=before.item(),after=after.item(),n=int(valid.sum()),observed=int(ym[valid].sum()))

