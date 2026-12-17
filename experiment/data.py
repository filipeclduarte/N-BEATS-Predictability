"""Treino oficial e diagnóstico retrospectivo, por série."""
import ast, csv, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT/'vendor/N-BEATS'
CFG = yaml.safe_load((ROOT/'configs/m4_author.yaml').read_text())
DATA = Path(os.getenv('M4_DATA',r'D:\NITRO5BAKCUP\Research\Foundation models residual series\data\m4'))
BASE = ROOT/'prepared'
SHA = '6c1067e5a57161249b17289a565178dc7a3fb3ca'
TREE = {Path(v['path']).name:v for v in json.loads((ROOT/'configs/tree.json').read_text(encoding='utf-8-sig'))}
# Read only literal metadata. Importing the upstream dataset also imports download helpers.
meta = next(n for n in ast.parse((VENDOR/'datasets/m4.py').read_text(encoding='utf8')).body if getattr(n,'name','')=='M4Meta')
maps = {n.targets[0].id:ast.literal_eval(n.value) for n in meta.body if isinstance(n,ast.Assign)}
HM = {p:(h,maps['frequency_map'][p]) for p,h in maps['horizons_map'].items()}
assert list(HM.values())==[(6,1),(8,4),(18,12),(13,1),(14,1),(48,24)]

def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def write(path,fn):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    fn(tmp)
    tmp.replace(path)

def save(path,obj):
    write(path,lambda t:t.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf8'))

def verify_file(path):
    info=TREE[path.name]
    g=hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): g.update(b)
    if g.hexdigest()!=info['sha']: raise ValueError(f'Blob divergente {path}')
    return dict(path=str(path),url=f"https://github.com/Mcompetitions/M4-methods/blob/{SHA}/{info['path']}",git=g.hexdigest(),sha256=digest(path))

def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=csv.reader(f)
        next(rows)
        for key,*row in rows:
            while row and row[-1]=='': row.pop()
            if '' in row or not row: raise ValueError(('lacuna',key))
            x=np.asarray(row,float)
            if not np.isfinite(x).all(): raise ValueError(('não finito',key))
            yield key,x

def cuts(T,h):
    V=np.maximum(h,np.minimum(3*h,T-3*h))
    assert np.all(T>V)
    return T-V,V

def prepare():
    start=time.perf_counter()
    info=DATA/'M4-info.csv'
    manifest=[verify_file(info)]
    md=pd.read_csv(info,index_col=0)
    assert md.index.is_unique
    for p,(h,m) in HM.items():
        path=DATA/f'{p}-train.csv'
        manifest.append(verify_file(path))
        ids,xs=zip(*read_csv(path))
        a=md.loc[list(ids)]
        assert a.index.is_unique and set(ids)==set(md.index[md.SP==p]) and (a.Horizon==h).all() and (a.Frequency==m).all()
        T=np.array(list(map(len,xs)))
        C,V=cuts(T,h)
        frame=pd.DataFrame(dict(unique_id=ids,category=a.category.values,T=T,C=C,V=V,constant=[np.ptp(x)==0 for x in xs]))
        for stage,b in [('development',C),('final_refit',T)]:
            frame[stage+'_short_L']=b<2*h
            frame[stage+'_short_LH']=b<3*h
            frame[stage+'_pairs']=np.maximum(b-m,0)
            frame[stage+'_zero']= [np.array_equal(x[m:k],x[:k-m]) if k>m else False for k,x in zip(b,xs)]
            frame[stage+'_padding']=np.maximum(2*h-b,0)/(2*h)
            if p in CFG['panels']:
                assert len(ids)==CFG['panels'][p]['n_series']
                def valid(x,k):
                    diff=(x[m:k]!=x[:k-m]).astype(int)
                    cum=np.r_[0,diff.cumsum()]
                    t=np.arange(max(1,k-int(1.5*h)),k)
                    return int((cum[np.maximum(0,t-m)]>cum[np.maximum(0,t-2*h)]).sum())
                frame[stage+'_valid_windows']=[valid(x,k) for x,k in zip(xs,b)]
        dest=BASE/p
        write(dest/'ids.parquet',lambda t:frame.to_parquet(t,index=False))
        import pyarrow as pa, pyarrow.parquet as pq
        def long_file(tmp):
            with pq.ParquetWriter(tmp,pa.schema([('unique_id',pa.string()),('ds',pa.int32()),('y',pa.float64())]),compression='zstd') as w:
                for j in range(0,len(ids),512):
                    n=T[j:j+512]
                    w.write_table(pa.table(dict(unique_id=np.repeat(ids[j:j+512],n),ds=np.concatenate([np.arange(1,k+1,dtype='i4') for k in n]),y=np.concatenate(xs[j:j+512]))))
        write(dest/'train.parquet',long_file)
        print(p,len(ids),T.sum(),C.sum(),V.sum(),flush=True)
    save(BASE/'manifest.json',dict(inputs=manifest,elapsed=time.perf_counter()-start,files={str(f.relative_to(BASE)):digest(f) for f in BASE.glob('*/*.parquet') if f.stem in ('train','ids')}))

def panel(p):
    a=pd.read_parquet(BASE/p/'ids.parquet')
    y=pd.read_parquet(BASE/p/'train.parquet',columns=['y']).y.to_numpy()
    return a,np.split(y,a['T'].cumsum().values[:-1])

def naive2(x,h,m):
    n=len(x)
    flat=np.full(h,x[-1],float)
    if m==1 or n<3*m: return flat
    z=x-x.mean()
    power=z@z
    if not power: return flat
    ac=np.array([z[k:]@z[:-k] for k in range(1,m+1)])/power
    if abs(ac[-1])<=1.645*np.sqrt((1+2*(ac[:-1]@ac[:-1]))/n): return flat
    kernel=np.r_[.5,np.ones(m-1),.5]/m
    trend=np.convolve(x,kernel,'valid')
    phase=np.arange(m//2,n-m//2)%m
    ratios=x[m//2:n-m//2]/trend
    factors=np.bincount(phase,ratios)/np.bincount(phase)
    return x[-1]/factors[(n-1)%m]*factors[(n+np.arange(h))%m]

def spectral(x):
    if len(x)<4 or np.ptp(x)==0: return np.nan
    a=np.abs(np.fft.rfft(x-x.mean())[1:])**2
    a[:len(a)-(len(x)%2==0)]*=2
    if a.sum()==0: return np.nan
    p=a[a>0]/a.sum()
    return 1+(p@np.log(p))/np.log(len(a))

def features(x):
    u=np.arange(len(x),dtype=float)
    u-=u.mean()
    return spectral(x),spectral(x-x.mean()-u*((u@x)/(u@u))),spectral(np.diff(x))

def smape(y,f):
    d=abs(y)+abs(f)
    return np.divide(200*abs(y-f),d,out=np.zeros_like(d,dtype=float),where=d!=0)

def describe():
    for p,(h,m) in HM.items():
        a,xs=panel(p)
        rows=[]
        for s in xs:
            x,y=s[:-h],s[-h:]
            d=np.mean(abs(x[m:]-x[:-m])) if len(x)>m else np.nan
            row=[*features(x),*(features(x[-48:]) if len(x)>=48 else [np.nan]*3),d]
            for f in [x[-1],np.resize(x[-m:],h) if len(x)>=m else np.full(h,np.nan),naive2(x,h,m)]:
                row.extend([np.mean(abs(y-f))/d if d>0 else np.nan,smape(y,f).mean()])
            rows.append(row)
        names=['F','linear','diff','F48','linear48','diff48','scale']+[n+'_'+k for n in ('N1','SN','N2') for k in ('MASE','sMAPE')]
        b=pd.concat([a[['unique_id','category']],pd.DataFrame(rows,columns=names)],axis=1)
        b['length']=a['T']-h
        b['ratio']=b.length/h
        for k in ('length','ratio','F','F48'):
            b[k+'_q']=pd.cut(b[k],[-np.inf,*b[k].quantile([.25,.5,.75]).unique(),np.inf],labels=False).add(1).fillna(0).astype(int)
        b['coverage48']=b.length>=48
        b['all']='all'
        dest=BASE/p
        write(dest/'diagnostic.parquet',lambda t:b.to_parquet(t,index=False))
        summaries=[]
        for group in ('all','category','length_q','ratio_q','F_q','F48_q','coverage48'):
            for key,g in b.groupby(group):
                s=g[names+['length','ratio']].describe().T
                s['group'],s['value'],s['n']=group,key,len(g)
                summaries.append(s)
        pd.concat(summaries).to_csv(dest/'summary.csv')
        b[names].corr(method='spearman').to_csv(dest/'spearman.csv')
        print(p,b.F.median(),b.F.isna().sum(),flush=True)

if __name__=='__main__':
    prepare()
    describe()
