"""Execução de desenvolvimento com teste em T, sem etapa de reajuste."""
import argparse,shutil
from . import *
from .avaliacao import report
from experiment.__main__ import setup

def bind(root):
    if not (root/'experiment.json').exists(): raise FileNotFoundError(root)
    # PowerShell added a final CRLF to some LF files in the signed snapshot.
    # Restore only that byte when the candidate exactly matches the original SHA.
    meta=json.loads((root/'experiment.json').read_text(encoding='utf8'))
    if hashlib.sha256(json.dumps(meta['details'],sort_keys=True).encode()).hexdigest()!=meta['signature']:
        raise ValueError('Manifesto inválido')
    for rel,expected in meta['details']['files'].items():
        path=(ROOT/rel).resolve()
        if path.parent not in (ROOT/'experiment',ROOT/'configs'): continue
        b=path.read_bytes()
        if hashlib.sha256(b).hexdigest()==expected: continue
        candidate=b[:-1]+b'\r\n'
        if not b.endswith(b'\n') or hashlib.sha256(candidate).hexdigest()!=expected:
            raise ValueError(path)
        write(path,lambda tmp:tmp.write_bytes(candidate))
        print('Restaurado CRLF final original',rel,flush=True)
    sig=setup(root,True)
    change=dict(training_signature=sig,stage=STAGE,training_end='C',issue='T',refit=False,
                seeds=CFG['seeds'],panels=CFG['panels'],updates=300000,models=20,
                files={p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
    path=root/'no_refit.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf8'))!=change: raise ValueError('Assinatura divergente')
    else: save(path,change)
    return sig

def audit(root,deep=False):
    rows=[]
    hashes={}
    def record(path,name,n,expected):
        rows.append(dict(path=str(path.relative_to(root)),requirement=name,expected=int(expected),found=int(n),
                         status='verificado' if n==expected else 'pendente' if n<expected else 'falho'))
    def verify(path,n=None):
        entry=check(path)
        if n is not None: assert entry['rows']==n
        hashes[str(path.relative_to(root))]=entry['sha256']
    for p in CFG['panels']:
        a=pd.read_parquet(BASE/p/'ids.parquet')
        h,m=HM[p]
        folder=root/p/STAGE
        for member in [*(f'seed_{s}' for s in CFG['seeds']),'ensemble']:
            d=folder/member
            if member!='ensemble':
                record(d,'pesos',len(list((d/'weights').glob('*.pt'))),16)
                for file in ['resume/latest.pt','done.json','reload.json',TEST+'/source.meta']:
                    record(d,file,int((d/file).exists()),1)
                batches=list((d/'training_batches').glob('*.json'))
                record(d,'training_batches',sum(json.loads(f.read_text())['rows'] for f in batches),15360000)
                if deep:
                    for k in range(0,15001,1000): verify(d/'weights'/f'{k:05}.pt')
                    for k in range(100,15001,100): verify(d/'training_batches'/f'{k:05}.zst',102400)
                    assert json.loads((d/TEST/'source.meta').read_text())['sha256']==digest(d/'weights/15000.pt')
            for name,total in [('fitted_train',(a.C-1).sum()),('validation_rolling',a.V.sum()),(TEST,len(a))]:
                n=sum(json.loads(f.read_text())['rows'] for f in (d/name).glob('*.json'))
                record(d,name,n*h,total*h)
                if deep:
                    for file,i,t in (test_grid(a) if name==TEST else grid(a,STAGE,name)):
                        verify(d/name/file,len(i))
    frame=pd.DataFrame(rows)
    write(root/'acceptance_no_refit.csv',lambda t:frame.to_csv(t,index=False))
    if deep:
        if not frame.status.eq('verificado').all(): raise RuntimeError('Arquivos incompletos')
        frozen=root/'frozen_no_refit.json'
        hashes['no_refit.json']=digest(root/'no_refit.json')
        if frozen.exists():
            if json.loads(frozen.read_text())!=hashes: raise ValueError('Congelamento divergente')
        else: save(frozen,hashes)
    return frame

def run(root,sig):
    for p in CFG['panels']:
        folder=root/p/STAGE
        a,xs=panel(p)
        train_x=[x[:k].copy() for x,k in zip(xs,a.C)]
        for seed in CFG['seeds']:
            d=folder/f'seed_{seed}'
            print(time.ctime(),d,flush=True)
            if shutil.disk_usage(root).free<15e9: raise OSError('Reserva de disco atingida')
            net=None
            if (d/'done.json').exists():
                assert json.loads((d/'done.json').read_text())['signature']==sig
            else:
                net=train(d,p,STAGE,seed,train_x,sig)
                pack(d/'probe.zst',probe(net,train_x,*HM[p]))
                subprocess.run([sys.executable,'-m','experiment.train',str(d),p,STAGE],check=True)
                export(d,net,p,STAGE,a,xs,train_x)
                save(d/'done.json',dict(signature=sig,completed=time.time()))
            export_test(d,p,a,xs,sig,seed,net)
            del net
            audit(root)
        print(time.ctime(),p,'Agregando ajuste, validação e teste',flush=True)
        aggregate(folder,p,STAGE,a,xs,train_x)
        aggregate_test(folder,p,a,xs)
        audit(root)

def main():
    import msvcrt
    if not __debug__: raise RuntimeError('Execute sem -O')
    ap=argparse.ArgumentParser()
    ap.add_argument('command',choices=['run','verify','evaluate'])
    ap.add_argument('--output',type=Path,default=DEFAULT)
    args=ap.parse_args()
    root=args.output.resolve()
    with (root.parent/(root.name+'.lock')).open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        sig=bind(root)
        if args.command=='run':
            audit(root)
            run(root,sig)
        print(time.ctime(),'Conferindo as duas frequências',flush=True)
        audit(root,True)
        assert bind(root)==sig
        if args.command!='verify':
            print(time.ctime(),'Previsões congeladas. Avaliando.',flush=True)
            report(root)
            print(time.ctime(),'Concluído sem reajuste',flush=True)

if __name__=='__main__': main()
