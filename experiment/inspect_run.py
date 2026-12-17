from .train import *

def inspect_window(path,key,t,horizon=1):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    p=obj['panel']
    net=load(path)
    h,m=HM[p]
    a,xs=panel(p)
    i=int(a.index[a.unique_id==key][0])
    if not (1<=t<=len(xs[i]) and 1<=horizon<=h): raise ValueError((key,t,horizon))
    x,mask,_,_,meta=normalize(windows([xs[i][:t]],[0],np.array([t]),h),m)
    u=tensor(x,'cpu').requires_grad_()
    f,d=forward(net,u,tensor(mask,'cpu'),hidden=True)
    forecast=meta['center'][0]+meta['scale'][0]*f.double()
    forecast[0,horizon-1].backward()
    return dict(forecast=forecast.detach(),traces={k:v.detach() for k,v in d.items()},scaling=meta,
                gradient_normalized=u.grad,gradients={k:v.grad for k,v in net.named_parameters() if v.requires_grad})

def replay(root,step):
    p,stage,seed=root.parent.parent.name,root.parent.name,int(root.name.split('_')[1])
    a,xs=panel(p)
    if stage=='development': xs=[x[:k] for x,k in zip(xs,a.C)]
    h,m=HM[p]
    seed_all(seed)
    net=build(p)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    stream=sampler(xs,h)
    assert state_hash(net)==state_hash(load(root/'weights/00000.pt'))
    for j in range(1,step+1):
        if j%100==1: block=unpack(root/'training_batches'/f'{j+99:05}.zst')
        while True:
            i,t,b=draw(stream)
            d,log=update(net,opt,b,m,j)
            if log: break
        offset=(j-1)%100*1024
        for k,v in dict(idx=i,t=t,**d).items(): np.testing.assert_equal(v,block[k][offset:offset+1024])
        if j%1000==0: assert state_hash(net)==state_hash(load(root/'weights'/f'{j:05}.pt'))
    return net
