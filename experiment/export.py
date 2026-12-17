from .train import *

def grid(a,stage,name):
    B=a.C.values if stage=='development' else a['T'].values
    if name=='fitted_train': start,end=np.ones_like(B),B
    elif name=='validation_rolling':
        assert stage=='development'
        start,end=B,a['T'].values
    else:
        assert stage=='final_refit' and name=='official_test'
        start,end=B,B+1
    offsets=np.r_[0,(end-start).cumsum()]
    size=32768 if name=='fitted_train' else 8192
    for j in range(0,offsets[-1],size):
        pos=np.arange(j,min(j+size,offsets[-1]))
        idx=(np.searchsorted(offsets,pos,side='right')-1).astype('i4')
        yield f'{j:09}.zst',idx,(start[idx]+pos-offsets[idx]).astype('i4')

def collections(stage):
    return ['fitted_train','validation_rolling' if stage=='development' else 'official_test']

def validate(d,i,t,y,ym):
    np.testing.assert_equal(d['idx'],i)
    np.testing.assert_equal(d['t'],t)
    np.testing.assert_equal(d['ny'],ym.sum(1))
    np.testing.assert_equal(d['nx'],np.minimum(t,2*y.shape[1]))
    np.testing.assert_equal(d['error'],np.where(ym,y-d['pred'],np.nan))
    np.testing.assert_equal(d['pred'],d['center'][:,None]+d['scale'][:,None]*d['normalized'])
    assert np.isfinite(d['pred']).all()

def export(root,net,p,stage,a,xs,train_x):
    h,m=HM[p]
    seen=np.zeros((len(a),int(1.5*h)+1),bool)
    B=np.array(list(map(len,train_x)))
    for step in range(100,15001,100):
        v=unpack(root/'training_batches'/f'{step:05}.zst',['idx','t'])
        assert len(v['t'])==102400
        seen[v['idx'],B[v['idx']]-v['t']]=True
    for name in collections(stage):
        full=name!='fitted_train'
        source=xs if full else train_x
        for filename,i,t in grid(a,stage,name):
            path=root/name/filename
            if path.exists() and path.with_suffix('.json').exists():
                assert check(path)['rows']==len(i)
                continue
            d=concat([infer(net,source,i[j:j+1024],t[j:j+1024],h,m,full) for j in range(0,len(i),1024)])
            if not full:
                lag=B[i]-t
                d['sampled']=(lag<seen.shape[1])&seen[i,lag.clip(max=seen.shape[1]-1)]
            _,_,y,ym=windows(source,i,t,h)
            validate(d,i,t,y,ym)
            pack(path,d)

def merge(paths,i,t,y,ym,full):
    preds=[]
    components=[]
    for path in paths:
        d=unpack(path)
        validate(d,i,t,y,ym)
        preds.append(d['pred'])
        if full:
            components.append(np.concatenate([d['center'][:,None,None]+d['scale'][:,None,None]*d['level'][:,:,None]*np.ones_like(d['parts'][:,:1]),d['scale'][:,None,None]*d['parts']],1))
    x=np.stack(preds).astype('f8')
    mean=x.mean(0)
    median=np.median(x,0)
    np.testing.assert_equal(median,(np.sort(x,axis=0)[4:6]).mean(0))
    out=dict(idx=i,t=t,mean=mean,median=median,std=x.std(0,ddof=1),mean_error=np.where(ym,y-mean,np.nan),median_error=np.where(ym,y-median,np.nan))
    if full:
        parts=np.mean(components,0)
        assert (abs(parts.sum(1)-mean)<=3e-6*(1+np.mean(np.abs(components).sum(2),0)+abs(d['center'][:,None]))).all()
        out['additive']=parts
    return out

def aggregate(folder,p,stage,a,xs,train_x):
    h,m=HM[p]
    for name in collections(stage):
        for file,i,t in grid(a,stage,name):
            path=folder/'ensemble'/name/file
            if path.exists() and path.with_suffix('.json').exists():
                assert check(path)['rows']==len(i)
                continue
            full=name!='fitted_train'
            _,_,y,ym=windows(xs if full else train_x,i,t,h)
            pack(path,merge([folder/f'seed_{s}'/name/file for s in CFG['seeds']],i,t,y,ym,full))

def long_view(path,p,stage,method='pred',targets=None):
    """One partition. Pass aligned targets only for the frozen official test."""
    d=unpack(path)
    a,xs=panel(p)
    h,m=HM[p]
    i,t=d['idx'],d['t']
    b=a.C.values if stage=='development' else a['T'].values
    name=path.parent.name
    if name in ('training_batches','fitted_train'): xs=[x[:k] for x,k in zip(xs,b)]
    _,_,y,ym=windows(xs,i,t,h)
    if targets is not None:
        assert name=='official_test'
        y=targets[i]
        ym[:]=True
    pred=d[method]
    err=np.where(ym,y-pred,np.nan)
    j=np.repeat(np.arange(len(i)),h)
    z=np.tile(np.arange(1,h+1),len(i))
    df=pd.DataFrame(dict(unique_id=a.unique_id.values[i[j]],category=a.category.values[i[j]],t=t[j],h=z,ds=t[j]+z,
                         cutoff=b[i[j]],nx=np.minimum(t[j],2*h),padding=np.maximum(0,2*h-t[j]),full_context=t[j]>=2*h,
                         observed=ym.ravel(),complete=ym.all(1)[j],y=np.where(ym,y,np.nan).ravel(),forecast=pred.ravel(),
                         error=err.ravel(),absolute=abs(err.ravel()),squared=err.ravel()**2))
    df['run']=str(path.parent.parent)
    if name=='validation_rolling':
        df['first']=df.t==df.cutoff
        df['last']=df.t==a['T'].values[i[j]]-h
    if name=='training_batches':
        df['step']=int(path.stem)-len(i)//1024+1+j//1024
        df['position']=j%1024
    for k in ['sampled','center','scale','fallback','mase']:
        if k in d: df[k]=d[k][j]
    return df

