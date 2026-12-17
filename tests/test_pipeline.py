import experiment.evaluate as ev
from experiment.evaluate import *

def test_pipeline(tmp_path,monkeypatch):
    p='Quarterly'
    h,m=HM[p]
    xs=[np.arange(n,dtype=float)+1 for n in [16,25,60]]
    a=pd.DataFrame({'unique_id':['Q1','Q2','Q3'],'T':[16,25,60],'C':[8,17,36],'V':[8,8,24]})
    monkeypatch.setattr(ev,'panel',lambda p:(a,xs))
    monkeypatch.setattr(ev,'BASE',tmp_path)
    monkeypatch.setattr(ev,'DATA',tmp_path)
    monkeypatch.setattr(ev,'verify_file',lambda p:{})
    (tmp_path/p).mkdir()
    a.assign(F_q=[1,2,4]).to_parquet(tmp_path/p/'diagnostic.parquet')
    (tmp_path/'Quarterly-test.csv').write_text('id,f\n'+''.join(k+',1,2,3,4,5,6,7,8\n' for k in a.unique_id))
    pd.DataFrame(np.ones((3,8)),index=a.unique_id).to_csv(tmp_path/'submission-Naive2.csv')
    for stage in CFG['stages']:
        folder=tmp_path/p/stage
        train_x=[x[:c] for x,c in zip(xs,a.C)] if stage=='development' else xs
        net=build(p)
        for name in collections(stage):
            for file,i,t in grid(a,stage,name):
                d=infer(net,train_x if name=='fitted_train' else xs,i,t,h,m,name!='fitted_train')
                for s in CFG['seeds']: pack(folder/f'seed_{s}'/name/file,d)
        aggregate(folder,p,stage,a,xs,train_x)
        score_panel(tmp_path,p,stage=='final_refit')
    frame=pd.read_csv(tmp_path/'metrics'/p/'official_test/test.csv')
    assert frame.query("method=='N2'").OWA.eq(1).all()

