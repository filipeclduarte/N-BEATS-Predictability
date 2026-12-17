from experiment.train import *

def test_resume(tmp_path):
    xs=[np.arange(30+k,dtype=float)**1.3 for k in range(6)]
    def run(folder,n):
        return train(tmp_path/folder,'Quarterly','development',101,xs,'synthetic',steps=n,interval=2,batch=8,chunk=2)
    expected=state_hash(run('continuous',4))
    run('split',2)
    assert state_hash(run('split',4))==expected
    assert state_hash(load(tmp_path/'split/weights/00004.pt'))==expected
    for n in [2,4]:
        a,b=[unpack(tmp_path/f/'training_batches'/f'{n:05}.zst') for f in ['continuous','split']]
        for key in a: np.testing.assert_equal(a[key],b[key])
