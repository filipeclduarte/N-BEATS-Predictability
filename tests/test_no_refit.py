import sem_refit as nr
import sem_refit.avaliacao as ev
from experiment.evaluate import CFG,pd,np,unpack,build,state_hash

def test_frozen(tmp_path,monkeypatch):
    p='Quarterly'
    xs=[np.arange(n,dtype=float)+1 for n in [16,25,60]]
    a=pd.DataFrame({'unique_id':['Q1','Q2','Q3'],'T':[16,25,60],'C':[8,17,36],'V':[8,8,24]})
    monkeypatch.setattr(ev,'panel',lambda p:(a,xs))
    monkeypatch.setattr(ev,'BASE',tmp_path)
    monkeypatch.setattr(ev,'DATA',tmp_path)
    monkeypatch.setattr(ev,'verify_file',lambda p:{})
    folder=tmp_path/p/nr.STAGE
    net=build(p).eval()
    sha=state_hash(net)
    for seed in CFG['seeds']:
        nr.predict_test(folder/f'seed_{seed}',p,a,xs,net)
    assert sha==state_hash(net)
    nr.aggregate_test(folder,p,a,xs)
    b=unpack(folder/'ensemble'/nr.TEST/'000000000.zst')
    np.testing.assert_equal(b['t'],a['T'].values)
    np.testing.assert_equal(b['cutoff'],a.C.values)
    assert np.isnan(b['mean_error']).all()
    a.assign(F_q=[1,2,4]).to_parquet(tmp_path/p/'diagnostic.parquet')
    (tmp_path/'Quarterly-test.csv').write_text('id,f\n'+''.join(k+',1,2,3,4,5,6,7,8\n' for k in a.unique_id))
    pd.DataFrame(np.ones((3,8)),index=a.unique_id).to_csv(tmp_path/'submission-Naive2.csv')
    ev.score_test(tmp_path,p)
    dest=tmp_path/'metrics'/p/nr.TEST
    assert pd.read_csv(dest/'test.csv').query("method=='N2'").OWA.eq(1).all()
    assert unpack(dest/'errors/000000000.zst')['error'].shape==(3,15,8)
    assert not (tmp_path/p/'final_refit').exists()
