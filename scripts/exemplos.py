"""Gera exemplos legíveis diretamente das partições do acervo, sem treino."""
from pathlib import Path
import os, sys, json
import pandas as pd
import numpy as np
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.leitura import unpack

def gerar(base,p,dest):
    src=base/'runs/m4_author_fixed_01'
    folder=src/p/'development'
    a=pd.read_parquet(base/'prepared'/p/'ids.parquet')
    key=a.unique_id.iat[0]
    T,C,V=map(int,a.loc[0,['T','C','V']])
    data=pd.read_parquet(base/'prepared'/p/'train.parquet',filters=[('unique_id','=',key)])
    y=data.sort_values('ds').y.to_numpy()
    assert len(y)==T and V==T-C
    dest.mkdir(parents=True,exist_ok=True)
    data.assign(fase=np.where(data.ds<=C,'ajuste','validação')).to_csv(dest/f'{key}_historico.csv',index=False)
    file='000000000.zst'
    test='official_test_no_refit'
    obs=unpack(src/'metrics'/p/test/'errors'/file)
    assert obs['idx'][0]==0 and obs['t'][0]==T
    H=obs['y'].shape[-1]
    for name,label in [('fitted_train','ajuste'),('validation_rolling','validacao'),(test,'teste')]:
        d=unpack(folder/'ensemble'/name/file)
        mask=d['idx']==0
        t=d['t'][mask]
        expected={'ajuste':np.arange(1,C),'validacao':np.arange(C,T),'teste':[T]}[label]
        np.testing.assert_array_equal(t,expected)
        h=np.arange(1,H+1)
        ds=t[:,None]+h
        mean=d['mean'][mask]
        if label=='teste':
            real=obs['y'][:1]
            np.testing.assert_allclose(real-mean,obs['error'][:1,10],rtol=0,atol=0)
        else:
            real=np.where(ds<=(C if label=='ajuste' else T),y[np.minimum(ds,T)-1],np.nan)
            np.testing.assert_equal(real-mean,d['mean_error'][mask])
        table=pd.DataFrame(dict(unique_id=key,t=np.repeat(t,H),h=np.tile(h,len(t)),ds=ds.ravel(),y=real.ravel(),
                           media=mean.ravel(),mediana=d['median'][mask].ravel(),desvio=d['std'][mask].ravel(),erro=(real-mean).ravel()))
        if label=='teste':
            members=json.loads((src/'metrics'/p/test/'methods.json').read_text())['order']
            for seed in members[:10]:
                b=unpack(folder/f'seed_{seed}'/name/file,['idx','t','pred','cutoff'])
                assert b['idx'][0]==0 and b['t'][0]==T and b['cutoff'][0]==C
                table[f'seed_{seed}']=b['pred'][0]
            table['N2']=obs['reference'][0,-1]
            np.testing.assert_allclose(table.filter(regex='^seed_').mean(axis=1),mean[0])
        table.to_csv(dest/f'{key}_{label}.csv',index=False)
    b=unpack(folder/'seed_101'/test/file,['center','scale','level','parts','pred'])
    parts=b['parts'][0].astype(float)*b['scale'][0]
    level=b['level'][0,0]*b['scale'][0]+b['center'][0]
    np.testing.assert_allclose(level+parts.sum(0),b['pred'][0],rtol=1e-5,atol=.001)
    pd.DataFrame(dict(h=h,nivel=level,**{f'bloco_{j+1}':v for j,v in enumerate(parts)},previsao=b['pred'][0])).to_csv(dest/f'{key}_blocos.csv',index=False)
    print(key,T,C,V,H)

if __name__=='__main__':
    for p in ['Monthly','Quarterly']:
        gerar(Path(os.environ.get('M4_ARCHIVE',REPO)),p,REPO/'exemplos')

