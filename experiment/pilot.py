import time,psutil,shutil,platform,subprocess
from .model import *
from .data import BASE,ROOT,panel,save,pd
from .archive import pack,concat,unpack

@torch.no_grad()
def infer(net,xs,idx,t,h,m,full):
    batch=windows(xs,idx,t,h)
    x,mask,_,ym,meta=normalize(batch,m)
    f,d=forward(net.eval(),tensor(x),tensor(mask),full)
    out=predict(f,meta,batch[2],ym)
    if full:
        z=d['level'].double()
        for part in d['parts'].unbind(1): z=z+part.double()
        delta=(z-f.double()).abs()
        assert (delta<=2e-6*(1+d['level'].abs()+d['parts'].abs().sum(1))).all()
    return dict(idx=idx,t=t,**out,**{k:v.cpu().numpy() for k,v in d.items()})

def measure(p):
    h,m=HM[p]
    seed_all(101)
    a,xs=panel(p)
    train=[x[:c] for x,c in zip(xs,a.C)]
    net=build(p)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    stream=sampler(train,h)
    if DEVICE=='cuda': torch.cuda.reset_peak_memory_stats()
    rows=[]
    records=[]
    for j in range(1,36):
        if j==4: start=time.perf_counter()
        i,t,b=draw(stream)
        d,log=update(net,opt,b,m,j)
        assert log is not None
        if j>=4: rows.append(dict(idx=i,t=t,**d))
    def record(name,rows,total,start):
        elapsed=time.perf_counter()-start
        begin=time.perf_counter()
        arr=concat(rows)
        path=BASE/'pilot'/p/(name+'.zst')
        info=pack(path,arr)
        disk=time.perf_counter()-begin
        n=info['rows']
        raw=sum(v.nbytes for v in arr.values())
        rec=dict(panel=p,collection=name,windows=int(total),positions=int(total*h),sample=n,
                 estimated_GB=total*info['bytes']/n/1e9,raw_GB=total*raw/n/1e9,
                 compute_hours=elapsed*total/n/3600,write_hours=disk*total/n/3600,
                 seconds=elapsed,write_seconds=disk,RSS_MB=psutil.Process().memory_info().rss/1e6,
                 peak_GPU_MB=torch.cuda.max_memory_allocated()/1e6 if DEVICE=='cuda' else 0)
        print(rec,flush=True)
        records.append(rec)
        np.testing.assert_equal(unpack(path,['pred'])['pred'],arr['pred'])
    record('training_batches',rows,20*15000*1024,start)
    for name,total in [('fitted_train',10*(a['T']+a.C-2).sum()),('validation_rolling',10*a.V.sum()),('official_test',10*len(a))]:
        rows=[]
        start=time.perf_counter()
        for j in range(8):
            idx=np.arange(j*1024,(j+1)*1024,dtype='i4')*5%len(a)
            t=a.C.values[idx].astype('i4')
            if name=='fitted_train': t=np.maximum(1,t//2)
            # Only development prefixes, including the proxy for official_test.
            d=infer(net,train,idx,t,h,m,name!='fitted_train')
            if name=='fitted_train': d['sampled']=np.zeros(len(idx),bool)
            rows.append(d)
        record(name,rows,total,start)
    return records,sum(v.numel()*v.element_size() for v in net.parameters())

def pilot():
    records=[]
    weights=0
    for p in CFG['panels']:
        r,size=measure(p)
        records.extend(r)
        weights+=20*size*19
    table=pd.DataFrame(records)
    table.to_csv(BASE/'pilot/estimate.csv',index=False)
    # Mean, median, standard deviation, two errors, keys, and scored test copy.
    ensemble=sum((r['positions']*40+8*r['windows'])/10 for r in records if r['collection']!='training_batches')
    extra=10560000*16+1056000*24
    total=table.estimated_GB.sum()+(weights+ensemble+extra)/1e9
    result=dict(estimated_GB=total,raw_GB=table.raw_GB.sum()+(weights+ensemble+extra)/1e9,
                reserved_GB=total*1.25+10,free_GB=shutil.disk_usage(ROOT).free/1e9,
                weights_GB=weights/1e9,ensemble_GB=ensemble/1e9,
                compute_hours=table.compute_hours.sum(),write_hours=table.write_hours.sum(),
                gpu=torch.cuda.get_device_name() if DEVICE=='cuda' else None,
                driver=subprocess.getoutput('nvidia-smi --query-gpu=driver_version --format=csv,noheader'),
                ram=psutil.virtual_memory().total,cpu=platform.processor(),python=sys.version,
                torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    save(BASE/'pilot/capacity.json',result)
    print(result)

if __name__=='__main__': pilot()
