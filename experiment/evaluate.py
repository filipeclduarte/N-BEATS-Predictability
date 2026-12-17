"""Avaliação macro, com agregação primeiro dentro da série."""
from .export import *
from .data import DATA,verify_file,read_csv,naive2,smape

METHODS=[str(s) for s in CFG['seeds']]+['mean','median','N1','SN','N2']
METRICS=['sMAPE','MASE','MAE','MSE','bias','MSSE','sMAPE_common','zero_zero']
def scores(y,f,d,q):
    y=y[:,None,:]
    e=y-f
    ab=abs(e)
    s=smape(y,f)
    valid=d[:,None,None]>0
    return np.stack([s,ab/np.where(valid,d[:,None,None],np.nan),ab,e**2,e,
                     e**2/np.where(valid,q[:,None,None],np.nan),np.where(valid,s,np.nan),
                     np.where(np.isfinite(y),((y==0)&(f==0)).astype(float),np.nan)],-1)

def average(v,axis):
    n=np.isfinite(v).sum(axis)
    return np.nansum(v,axis)/np.where(n,n,np.nan)

def owa(x):
    den=x[...,-1:,[6,1]]
    den=np.where(den>0,den,np.nan)
    return (x[...,[6,1]]/den).mean(-1)

def bootstrap(v):
    rng=np.random.default_rng(20261216)
    v=v[:,[10,12,13,14]][:,:,[6,1]]
    gains=[]
    for _ in range(2000):
        x=average(v[rng.integers(len(v),size=len(v))],0)
        r=(x/np.where(x[-1]>0,x[-1],np.nan)).mean(1)
        gains.append(r[-3:]-r[0])
    return pd.DataFrame(np.quantile(gains,[.025,.5,.975],axis=0).T,index=METHODS[-3:],columns=['q025','median','q975'])

def summarize(values,groups,dest,official):
    dest.mkdir(parents=True,exist_ok=True)
    for label,v in values.items():
        rows=[]
        for g in ['all',0,1,2,3,4]:
            x=v if g=='all' else v[groups==g]
            if not len(x): continue
            z=average(x,0)
            o=owa(z)
            if np.isfinite(o[-1]): assert abs(o[-1]-1)<1e-12
            frame=pd.DataFrame(z,columns=['RMSE' if k=='MSE' else 'RMSSE' if k=='MSSE' else k for k in METRICS],index=METHODS)
            frame['OWA']=o
            frame['n_common']=np.isfinite(x[:,:,1]).sum(0)
            frame['n']=len(x)
            frame.loc['member_average']=frame.iloc[:10].mean()
            frame['quartile']=g
            rows.append(frame)
        pd.concat(rows).to_csv(dest/f'{label}.csv',index_label='method')
        if official:
            bootstrap(v).to_csv(dest/'bootstrap.csv')

def score_panel(root,p,official):
    stage,name=('final_refit','official_test') if official else ('development','validation_rolling')
    folder=root/p/stage
    dest=root/'metrics'/p/name
    dest.mkdir(parents=True,exist_ok=True)
    h,m=HM[p]
    a,xs=panel(p)
    diagnostic=pd.read_parquet(BASE/p/'diagnostic.parquet').set_index('unique_id').loc[a.unique_id]
    assert diagnostic.index.is_unique
    if official:
        path=DATA/f'{p}-test.csv'
        save(dest/'targets.json',verify_file(path))
        pairs=list(read_csv(path))
        targets=dict(pairs)
        assert len(pairs)==len(targets)==len(a)
        Y=np.stack([targets[key] for key in a.unique_id])
        assert Y.shape==(len(a),h)
        ref=pd.read_csv(BASE/'submission-Naive2.csv',index_col=0).loc[a.unique_id].values[:,:h]
    # Work with contiguous groups of IDs. Accumulate fixed-horizon sums per ID on disk.
    labels=['test'] if official else ['first','last','rolling']
    values={label:np.full((len(a),len(METHODS),len(METRICS)),np.nan) for label in labels}
    Hout=[]
    cursor=0
    carry=[]
    def consume(i,t,F):
        nonlocal cursor
        ix,starts,n=np.unique(i,return_index=True,return_counts=True)
        np.testing.assert_array_equal(ix,np.arange(cursor,cursor+len(ix)))
        cursor+=len(ix)
        np.testing.assert_array_equal(n,np.ones_like(n) if official else a.V.values[ix])
        if official: y=Y[i]
        else:
            _,_,y,ym=windows(xs,i,t,h)
            y[~ym]=np.nan
        d,q,r=[],[],[]
        for j,k in zip(i,t):
            x=xs[j][:k]
            delta=x[m:]-x[:-m]
            d.append(np.mean(abs(delta)))
            q.append(np.mean(delta**2))
            r.append([np.full(h,x[-1]),np.resize(x[-m:],h),ref[j] if official else naive2(x,h,m)])
        d,q=np.array(d),np.array(q)
        F=np.concatenate([F,np.asarray(r)],1)
        assert np.isfinite(F).all()
        err=y[:,None,:]-F
        pack(dest/'errors'/f'{ix[0]:06}.zst',dict(idx=i,t=t,d=d,q=q,reference=F[:,-3:],error=err if official else err[:,-3:]))
        # RMSSE and RMSE are computed per trajectory, then averaged over origins.
        s=scores(y,F,d,q)
        def reduce(z):
            count=np.add.reduceat(np.isfinite(z).astype('i4'),starts,axis=0)
            return np.add.reduceat(np.nan_to_num(z,nan=0),starts,axis=0)/np.where(count,count,np.nan)
        trajectory=average(s,2)
        trajectory[:,:,[3,5]]=np.sqrt(trajectory[:,:,[3,5]])
        if official: values['test'][ix]=trajectory
        else:
            values['first'][ix]=trajectory[starts]
            values['last'][ix]=trajectory[starts+n-h]
            trajectory[~np.isfinite(y[:,-1])]=np.nan
            values['rolling'][ix]=reduce(trajectory)
        by_h=reduce(s)
        by_h[:,:,:,[3,5]]=np.sqrt(by_h[:,:,:,[3,5]])
        Hout.append((np.nansum(by_h,0),np.isfinite(by_h).sum(0)))
    for file,i,t in grid(a,stage,name):
        members=[]
        for seed in CFG['seeds']:
            b=unpack(folder/f'seed_{seed}'/name/file,['idx','t','pred'])
            np.testing.assert_equal(i,b['idx'])
            np.testing.assert_equal(t,b['t'])
            members.append(b['pred'])
        ens=unpack(folder/'ensemble'/name/file,['mean','median','idx','t'])
        np.testing.assert_equal(i,ens['idx'])
        np.testing.assert_equal(t,ens['t'])
        F=np.stack([*members,ens['mean'],ens['median']],1)
        if carry:
            i,t,F=[np.concatenate([u,v]) for u,v in zip(carry,(i,t,F))]
        cut=np.searchsorted(i,i[-1])
        if cut: consume(i[:cut],t[:cut],F[:cut])
        carry=[i[cut:],t[cut:],F[cut:]]
    consume(*carry)
    assert cursor==len(a)
    sums,counts=map(lambda z:np.sum(z,0),zip(*Hout))
    by_h=sums/np.where(counts,counts,np.nan)
    cols=['RMSE' if k=='MSE' else 'RMSSE' if k=='MSSE' else k for k in METRICS]
    rows=[]
    for j in range(h):
        frame=pd.DataFrame(by_h[:,j],columns=cols,index=METHODS)
        frame['h']=j+1
        frame['n']=len(a) if official else (a.V-j).sum()
        rows.append(frame)
    pd.concat(rows).to_csv(dest/'horizon.csv',index_label='method')
    for label,v in values.items():
        df=pd.DataFrame(v.reshape(len(a),-1),columns=[f'{k}_{c}' for k in METHODS for c in cols])
        df.insert(0,'unique_id',a.unique_id)
        df.to_parquet(dest/f'{label}.parquet',index=False)
    summarize(values,diagnostic.F_q.values,dest,official)

def evaluate(root):
    for official in (False,True):
        for p in CFG['panels']: score_panel(root,p,official)

