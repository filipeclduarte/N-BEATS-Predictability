from .model import *
from .data import save,write,digest,ROOT,BASE,panel,pd
from .archive import pack,unpack,concat,check
from .pilot import infer
import json,time,subprocess,hashlib
from pathlib import Path

def state_hash(net):
    h=hashlib.sha256()
    for name,v in net.named_parameters():
        h.update(name.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def catalog(net,p):
    h,m=HM[p]
    names=list(net.named_parameters(remove_duplicate=False))
    grid=net.blocks[3].basis_function.frequency[0]/h
    return dict(annual=bool(np.isclose(grid,1/m).any()),cycles_per_step=grid.tolist(),
                unique=sum(v.numel() for v in net.parameters()),trainable=sum(v.numel() for v in net.parameters() if v.requires_grad),
                tensors={n:dict(aliases=[k for k,t in names if v is t],stack='trend' if n.startswith('blocks.0') else 'seasonality',
                shape=list(v.shape),trainable=v.requires_grad,dtype=str(v.dtype),count=v.numel()) for n,v in net.named_parameters()})

def stats(net,initial):
    out={}
    for k,v in net.named_parameters():
        a=v.detach().cpu().numpy()
        out[k]=dict(norm=float(np.linalg.norm(a)),mean=float(a.mean()),std=float(a.std()),quantiles=np.quantile(a,[0,.05,.25,.5,.75,.95,1]).tolist(),
                    zeros=float((a==0).mean()),displacement=float(np.linalg.norm(a-initial[k])))
    return out

def load(path,device='cpu'):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    net=build(obj['panel'],device)
    base={k:v.detach().clone() for k,v in net.named_parameters() if not v.requires_grad}
    net.load_state_dict(obj['state'],strict=True)
    for k,v in base.items(): assert torch.equal(v,net.get_parameter(k))
    assert state_hash(net)==obj['hash']
    return net.eval()

def checkpoint(root,net,opt,step,initial,signature,p,seed,stage,counters):
    target=root/'weights'/f'{step:05}.pt'
    sha=state_hash(net)
    obj=dict(state=net.state_dict(),panel=p,config=CFG,step=step,seed=seed,stage=stage,signature=signature,
             constructor='experiments.model.interpretable',hash=sha,scaling='experiment.model.normalize per window')
    if target.exists():
        with torch.random.fork_rng(devices=[]):
            assert state_hash(load(target))==sha
    else: write(target,lambda t:torch.save(obj,t))
    save(target.with_suffix('.json'),dict(sha256=digest(target),stats=stats(net,initial)))
    if step:
        resume=dict(step=step,signature=signature,optimizer=opt.state_dict(),python=random.getstate(),numpy=np.random.get_state(),
                    cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),cursor=step,counters=counters,weights=digest(target))
        write(root/'resume/latest.pt',lambda t:torch.save(resume,t))

def train(root,p,stage,seed,xs,signature,steps=15000,interval=1000,batch=1024,chunk=100):
    h,m=HM[p]
    seed_all(seed)
    net=build(p)
    initial={k:v.detach().cpu().numpy().copy() for k,v in net.named_parameters()}
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    stream=sampler(xs,h,batch)
    path=root/'resume/latest.pt'
    counts=np.zeros((len(xs),4),dtype='i8')
    start=0
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=False)
        assert signature==state['signature']
        start=state['step']
        target=root/'weights'/f'{start:05}.pt'
        assert digest(target)==state['weights']
        net.load_state_dict(torch.load(target,map_location='cpu',weights_only=True)['state'])
        opt.load_state_dict(state['optimizer'])
        counts=state['counters']
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state_all(state['cuda'])
        for k in range(chunk,start+1,chunk): check(root/'training_batches'/f'{k:05}.zst')
    else:
        save(root/'catalog.json',catalog(net,p))
        checkpoint(root,net,opt,0,initial,signature,p,seed,stage,counts)
    rows,logs=[],[]
    assert steps%interval==interval%chunk==0
    for step in range(start+1,steps+1):
        tick=time.perf_counter()
        attempt=0
        while True:
            i,t,b=draw(stream)
            out,log=update(net,opt,b,m,step)
            row=dict(idx=i,t=t,**out)
            np.add.at(counts[:,0],i,1)
            np.add.at(counts[:,1],i,out['mase']>0)
            np.add.at(counts[:,2],i,out['nx']<=m)
            np.add.at(counts[:,3],i,(out['nx']>m)&(out['mase']==0))
            if log is not None: break
            pack(root/'invalid'/f'{step:05}_{attempt}.zst',row)
            attempt+=1
        rows.append(row)
        logs.append(dict(**log,seconds=time.perf_counter()-tick,attempts=attempt+1))
        if step%chunk==0:
            dest=root/'training_batches'/f'{step:05}.zst'
            arrays=concat(rows)
            if dest.exists() and dest.with_suffix('.json').exists():
                old=unpack(dest)
                for k,v in arrays.items(): np.testing.assert_equal(v,old[k])
            else: pack(dest,arrays)
            write(root/'logs'/f'{step:05}.csv',lambda t:pd.DataFrame(logs).to_csv(t,index=False))
            print(time.ctime(),root,step,logs[-1],flush=True)
            rows,logs=[],[]
        if step%interval==0:
            checkpoint(root,net,opt,step,initial,signature,p,seed,stage,counts)
    write(root/'counts.csv',lambda t:pd.DataFrame(counts,columns=['draws','valid','no_pairs','zero']).to_csv(t,index_label='idx'))
    return net.eval()

def probe(net,xs,h,m):
    idx=np.argsort(list(map(len,xs)),kind='stable')[[0,1,-2,-1]].astype('i4')
    return infer(net,xs,idx,np.array([len(xs[i]) for i in idx],'i4'),h,m,True)

def reload_check(root,p,stage):
    a,xs=panel(p)
    if stage=='development': xs=[x[:k] for x,k in zip(xs,a.C)]
    net=load(root/'weights/15000.pt',DEVICE)
    sample=probe(net,xs,*HM[p])
    for k,v in unpack(root/'probe.zst').items(): np.testing.assert_equal(sample[k],v)
    save(root/'reload.json',dict(strict=True,exact=True,hash=state_hash(net)))

if __name__=='__main__': reload_check(Path(sys.argv[1]),*sys.argv[2:])

