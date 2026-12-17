from . import *
from experiment.evaluate import METHODS,METRICS,scores,average,summarize,score_panel
from experiment.data import DATA,verify_file,read_csv

def score_test(root,p):
    h,m=HM[p]
    a,xs=panel(p)
    folder=root/p/STAGE
    dest=root/'metrics'/p/TEST
    dest.mkdir(parents=True,exist_ok=True)
    path=DATA/f'{p}-test.csv'
    save(dest/'targets.json',verify_file(path))
    pairs=list(read_csv(path))
    lookup=dict(pairs)
    assert len(lookup)==len(pairs)==len(a)
    targets=np.stack([lookup[k] for k in a.unique_id])
    assert targets.shape==(len(a),h)
    ref=pd.read_csv(BASE/'submission-Naive2.csv',index_col=0).loc[a.unique_id].values[:,:h]
    groups=pd.read_parquet(BASE/p/'diagnostic.parquet').set_index('unique_id').loc[a.unique_id].F_q.values
    metrics=[]
    sums=np.zeros((len(METHODS),h,len(METRICS)))
    counts=np.zeros_like(sums)
    for file,i,t in test_grid(a):
        preds=[]
        for member in [*(f'seed_{s}' for s in CFG['seeds']),'ensemble']:
            names=['mean','median'] if member=='ensemble' else ['pred']
            b=unpack(folder/member/TEST/file,['idx','t','cutoff',*names])
            np.testing.assert_equal(b['idx'],i)
            np.testing.assert_equal(b['t'],t)
            np.testing.assert_equal(b['cutoff'],a.C.values[i])
            preds.extend(b[k] for k in names)
        np.testing.assert_equal(np.mean(preds[:10],0),preds[10])
        np.testing.assert_equal(np.median(preds[:10],0),preds[11])
        delta=[xs[k][m:]-xs[k][:-m] for k in i]
        d=np.array([abs(z).mean() for z in delta])
        q=np.array([(z*z).mean() for z in delta])
        preds.extend([np.array([np.full(h,xs[k][-1]) for k in i]),
                      np.array([np.resize(xs[k][-m:],h) for k in i]),ref[i]])
        F=np.stack(preds,1)
        assert np.isfinite(F).all()
        y=targets[i]
        pack(dest/'errors'/file,dict(idx=i,t=t,d=d,q=q,y=y,reference=F[:,-3:],error=y[:,None,:]-F))
        s=scores(y,F,d,q)
        sums+=np.nansum(s,axis=0)
        counts+=np.isfinite(s).sum(0)
        z=average(s,2)
        z[:,:,[3,5]]=np.sqrt(z[:,:,[3,5]])
        metrics.append(z)
    v=np.concatenate(metrics)
    names=['RMSE' if k=='MSE' else 'RMSSE' if k=='MSSE' else k for k in METRICS]
    df=pd.DataFrame(v.reshape(len(a),-1),columns=[f'{k}_{c}' for k in METHODS for c in names])
    df.insert(0,'unique_id',a.unique_id)
    write(dest/'test.parquet',lambda f:df.to_parquet(f,index=False))
    by_h=sums/np.where(counts,counts,np.nan)
    by_h[:,:,[3,5]]=np.sqrt(by_h[:,:,[3,5]])
    out=[]
    for j in range(h):
        frame=pd.DataFrame(by_h[:,j],columns=names,index=METHODS)
        frame['h']=j+1
        frame['n']=len(a)
        out.append(frame)
    pd.concat(out).to_csv(dest/'horizon.csv',index_label='method')
    summarize({'test':v},groups,dest,True)
    save(dest/'methods.json',dict(order=METHODS,stage=STAGE,refit=False,cutoff='C',origin='T'))

def report(root):
    for p in CFG['panels']:
        score_panel(root,p,False)
        score_test(root,p)
    lines=['# N-BEATS-I sem reajuste','',
           'As 20 redes foram treinadas até C. Para o teste em T, o contexto inclui a validação já observada. Os pesos permanecem congelados. A avaliação oficial corresponde a uma única trajetória por série.',
           'As métricas móveis usam trajetórias completas sobrepostas. As tabelas por horizonte incluem as posições observadas. O bootstrap compara OWA da referência menos OWA da média, com reamostragem pareada por ID.']
    for p in CFG['panels']:
        for name in ['validation_rolling',TEST]:
            for f in sorted((root/'metrics'/p/name).glob('*.csv')):
                lines.extend(['',f'## {p} · {name} · {f.stem}','','~~~',f.read_text().strip(),'~~~'])
    write(root/'results_no_refit.md',lambda t:t.write_text('\n'.join(lines),encoding='utf8'))
