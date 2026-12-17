import numpy as np
import torch, pytest
from experiment.model import *
from experiment.data import cuts,naive2,spectral,smape
from experiment.archive import pack,unpack

@pytest.mark.parametrize('p',CFG['panels'])
def test_native(p):
    seed_all(101)
    h,m=HM[p]
    net=build(p)
    xs=[np.arange(k,dtype=float)**1.1 for k in (h+3,3*h,6*h)]
    np.random.seed(10)
    original=next(iter(TimeseriesSampler(xs,2*h,h,int(1.5*h),12)))
    np.random.seed(10)
    i,t,b=draw(sampler(xs,h,12))
    for a,u,v in zip(original,b,windows(xs,i,t,h)):
        np.testing.assert_array_equal(a,u)
        np.testing.assert_array_equal(a,v)
    x,mask,y,ym=map(tensor,b)
    f=net(x,mask)
    l=mase_loss(x,m,f,y,ym)
    l.backward()
    g=[v.grad.clone() for v in net.parameters() if v.requires_grad]
    net.zero_grad()
    f2,d=forward(net,x,mask,hidden=True)
    l2=mase_loss(x,m,f2,y,ym)
    l2.backward()
    for a,u in zip([f,l,*g],[f2,l2,*[v.grad for v in net.parameters() if v.requires_grad]]):
        torch.testing.assert_close(a,u,atol=0,rtol=0)
    assert len(d['parts'][0])==6
    for j in range(24):
        assert (d[f'post{j}']>=0).all()
    assert np.isclose(net.blocks[3].basis_function.frequency/h,1/m).any()==(p=='Quarterly')
    print(p,sum(v.numel() for v in net.parameters() if v.requires_grad))

def test_norm():
    b=windows([np.array([2.,2.,2.,2.,2.,4.,3.])],[0,0,0],np.array([2,5,6]),4)
    x,m,y,v,d=normalize(b,4)
    assert list(d['fallback'])==[2,2,1] and list(d['mase'])==[0,0,1]
    assert (x[~m]==0).all()
    np.testing.assert_allclose((x*d['scale'][:,None]+d['center'][:,None])[m],b[0][m])

def test_leakage():
    h,m=8,4
    c,_=cuts(60,h)
    outputs=[]
    for delta in [0,1000]:
        seed_all(101)
        net=build('Quarterly')
        xs=[np.arange(60,dtype=float)+1]
        xs[0][c:]+=delta
        _,_,b=draw(sampler([xs[0][:c]],h,8))
        update(net,torch.optim.Adam(net.parameters()),b,m,1)
        x,mask,*_=windows(xs,[0,0],np.array([c,c+1]),h)
        outputs.append(net(tensor(x),tensor(mask)).detach())
    assert torch.equal(outputs[0][0],outputs[1][0]) and not torch.equal(outputs[0][1],outputs[1][1])

def test_io(tmp_path):
    path=tmp_path/'a.zst'
    a=np.arange(12)
    pack(path,dict(idx=a))
    np.testing.assert_equal(unpack(path)['idx'],a)

def test_baselines():
    x=np.tile([1.,2.,3.,4.],20)
    np.testing.assert_allclose(naive2(x,8,4),x[:8])
    assert (naive2(x[:11],8,4)==3).all()
    assert np.isnan(spectral(np.ones(20)))
    assert smape(np.zeros(1),np.zeros(1))[0]==0
