"""Emissão em T com a rede treinada até C. Não abre alvos."""
from experiment.export import *
from experiment.data import ROOT,BASE
STAGE='development'
TEST='official_test_no_refit'
DEFAULT=ROOT/'runs/m4_author_fixed_01'

def test_grid(a):
    for j in range(0,len(a),8192):
        i=np.arange(j,min(j+8192,len(a)),dtype='i4')
        yield f'{j:09}.zst',i,a['T'].values[i].astype('i4')

def valid_part(path,n):
    if not path.exists() or not path.with_suffix('.json').exists(): return False
    if check(path)['rows']!=n: raise ValueError(path)
    return True

def predict_test(folder,p,a,xs,net):
    h,m=HM[p]
    if net.training: raise ValueError('Modelo precisa estar em modo de avaliação')
    for file,i,t in test_grid(a):
        path=folder/TEST/file
        if valid_part(path,len(i)): continue
        d=concat([infer(net,xs,i[j:j+1024],t[j:j+1024],h,m,True) for j in range(0,len(i),1024)])
        d['cutoff']=a.C.values[i].astype('i4')
        assert np.all(d['cutoff']<t) and np.all(d['ny']==0)
        _,_,y,ym=windows(xs,i,t,h)
        assert not ym.any()
        validate(d,i,t,y,ym)
        pack(path,d)

def export_test(folder,p,a,xs,sig,seed,net=None):
    path=folder/'weights/15000.pt'
    sha=check(path)['sha256']
    reload_info=json.loads((folder/'reload.json').read_text())
    obj=torch.load(path,map_location='cpu',weights_only=True)
    assert (obj['stage'],obj['seed'],obj['step'],obj['panel'],obj['signature'])==(STAGE,seed,15000,p,sig)
    assert reload_info['exact'] and reload_info['hash']==obj['hash']
    if net is None: net=load(path,DEVICE)
    assert state_hash(net)==obj['hash']
    predict_test(folder,p,a,xs,net)
    assert state_hash(net)==obj['hash']
    save(folder/TEST/'source.meta',dict(panel=p,seed=seed,stage=STAGE,step=15000,sha256=sha,
         training_end='C',forecast_origin='T',refit=False,ids=len(a)))
    print(time.ctime(),p,seed,TEST,len(a),'IDs',flush=True)

def aggregate_test(folder,p,a,xs):
    for file,i,t in test_grid(a):
        path=folder/'ensemble'/TEST/file
        if valid_part(path,len(i)): continue
        _,_,y,ym=windows(xs,i,t,HM[p][0])
        assert not ym.any()
        out=merge([folder/f'seed_{s}'/TEST/file for s in CFG['seeds']],i,t,y,ym,True)
        out['cutoff']=a.C.values[i].astype('i4')
        pack(path,out)

def long_test(path,p,method='pred',targets=None):
    """Passar alvos alinhados somente após o congelamento das duas frequências."""
    if path.parent.name!=TEST: raise ValueError(path)
    frame=long_view(path,p,STAGE,method)
    if targets is not None:
        d=unpack(path,['idx'])
        frame['y']=targets[d['idx']].ravel()
        frame['observed']=frame['complete']=True
        frame['error']=frame.y-frame.forecast
        frame['absolute']=abs(frame.error)
        frame['squared']=frame.error**2
    return frame
