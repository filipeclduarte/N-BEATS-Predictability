from .data import *

def audit():
    summary=[]
    coverage=[]
    ref=pd.read_csv(BASE/'submission-Naive2.csv',index_col=0)
    assert ref.index.is_unique
    save(BASE/'reference.json',dict(archive=verify_file(BASE/'submission-Naive2.rar'),csv=digest(BASE/'submission-Naive2.csv')))
    for p,(h,m) in HM.items():
        a,xs=panel(p)
        b=pd.read_parquet(BASE/p/'diagnostic.parquet')
        r=dict(panel=p,n=len(a),constant=a.constant.sum(),undefined=b.F.isna().sum(),n48=b.coverage48.sum(),zero=(b.scale==0).sum(),
               rho=b.F.corr(b.N2_MASE,method='spearman'),rho48=b.F48.corr(b.N2_MASE,method='spearman'))
        for k in ['F','F48','N1_MASE','SN_MASE','N2_MASE','N2_sMAPE']:
            r[k]=b[k].median()
        for q,v in zip(['min','q1','median','q3','max'],a['T'].quantile([0,.25,.5,.75,1])): r[q]=v
        if p in CFG['panels']:
            f=np.stack([naive2(x,h,m) for x in xs])
            official=ref.loc[a.unique_id].values[:,:h]
            gap=np.max(abs(f-official),axis=1)
            r['max_gap']=gap.max()
            r['different']=(gap>1e-5).sum()
            pd.DataFrame(dict(unique_id=a.unique_id,max_gap=gap)).to_csv(BASE/p/'reference_gap.csv',index=False)
            for stage,B in [('development',a.C),('final_refit',a['T'])]:
                for name,start,end in [('fitted_train',B*0+1,B),('validation_rolling',B,a['T']) if stage=='development' else ('official_test',B,B+1)]:
                    n=end-start
                    pad=lambda t:np.maximum(2*h-t,0)*(np.maximum(2*h-t,0)+1)//2
                    pad_n=(pad(start)-pad(end)).sum()
                    for j in range(1,h+1):
                        count=n if name=='official_test' else np.maximum(n-j+1,0)
                        coverage.append(dict(panel=p,stage=stage,collection=name,h=j,windows=n.sum(),observed=count.sum(),ids=(count>0).sum(),min=count.min(),max=count.max(),padding=pad_n/(2*h*n.sum()),effective=2*h-pad_n/n.sum(),short_L=(B<2*h).sum(),short_LH=(B<3*h).sum(),no_valid=(a[stage+'_valid_windows']==0).sum()))
        summary.append(r)
    pd.DataFrame(summary).to_csv(BASE/'overview.csv',index=False)
    pd.DataFrame(coverage).to_csv(BASE/'coverage.csv',index=False)
if __name__=='__main__': audit()
