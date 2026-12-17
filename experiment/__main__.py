import argparse,shutil,platform
from .evaluate import *
from .data import prepare,describe
from .audit import audit
from .pilot import pilot
from .inspect_run import replay,inspect_window

def provenance():
    manifest=json.loads((BASE/'manifest.json').read_text(encoding='utf8'))
    for k,v in manifest['files'].items(): assert digest(BASE/k)==v
    for item in manifest['inputs']: assert digest(Path(item['path']))==item['sha256']
    assert digest(BASE/'submission-Naive2.csv')==json.loads((BASE/'reference.json').read_text())['csv']
    sha=subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()
    assert sha=='c746a4f13ffc957487e0c3279b182c3030836053'
    assert not subprocess.check_output(['git','-C',str(VENDOR),'status','--porcelain'])
    files=[*sorted((ROOT/'experiment').glob('*.py')),*sorted((ROOT/'configs').glob('*')),ROOT/'requirements.txt',BASE/'reference.json',*(BASE/p/'diagnostic.parquet' for p in CFG['panels'])]
    return dict(author=sha,files={str(f.relative_to(ROOT)):digest(f) for f in files},data=manifest['files'],
                python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                device=torch.cuda.get_device_name() if DEVICE=='cuda' else 'cpu',platform=platform.platform())

def setup(root,resume):
    info=provenance()
    sig=hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()
    path=root/'experiment.json'
    if path.exists():
        if not resume: raise FileExistsError('Use --resume ou outro --output')
        if json.loads(path.read_text(encoding='utf8'))['signature']!=sig: raise ValueError('Código, ambiente ou dados divergentes')
    else:
        if any(root.iterdir()): raise FileExistsError(root)
        cap=json.loads((BASE/'pilot/capacity.json').read_text())
        if shutil.disk_usage(root).free<cap['reserved_GB']*1e9: raise OSError('Espaço insuficiente. Use --output.')
        save(path,dict(signature=sig,details=info,config=CFG,capacity=cap,command=sys.argv,started=time.time()))
        gin=(VENDOR/'experiments/m4/interpretable.gin').read_text()
        (root/'resolved.gin').write_text(gin.split('build.lookbacks')[0]+"build.lookbacks = [2]\nbuild.losses = ['MASE']\n",encoding='utf8')
    return sig

def acceptance(root,deep=False):
    rows=[]
    frozen={}
    def report(path,req,exp,n):
        status='verificado' if n==exp else ('pendente' if n<exp else 'falho')
        rows.append(dict(path=str(path.relative_to(root)),requirement=req,expected=exp,found=n,status=status))
    for stage in CFG['stages']:
        for p in CFG['panels']:
            a=pd.read_parquet(BASE/p/'ids.parquet')
            h,m=HM[p]
            folder=root/p/stage
            for member in [*(f'seed_{k}' for k in CFG['seeds']),'ensemble']:
                d=folder/member
                if member!='ensemble':
                    weights=list((d/'weights').glob('*.pt'))
                    report(d,'pesos',16,len(weights))
                    report(d,'recarga',1,int((d/'reload.json').exists()))
                    report(d,'retomada',1,int((d/'resume/latest.pt').exists()))
                    if deep:
                        for k in range(0,15001,1000):
                            path=d/'weights'/f'{k:05}.pt'
                            frozen[str(path.relative_to(root))]=check(path)['sha256']
                    batches=list((d/'training_batches').glob('*.json'))
                    count=sum(json.loads(f.read_text())['rows'] for f in batches)
                    report(d,'training_batches',15360000,count)
                    if deep:
                        for k in range(100,15001,100):
                            path=d/'training_batches'/f'{k:05}.zst'
                            assert check(path)['rows']==102400
                for name in collections(stage):
                    total={'fitted_train':int(((a.C if stage=='development' else a['T'])-1).sum()),'validation_rolling':int(a.V.sum()),'official_test':len(a)}[name]
                    paths=list((d/name).glob('*.json'))
                    n=sum(json.loads(f.read_text())['rows'] for f in paths)
                    report(d,name,total*h,n*h)
                    if deep:
                        first=0
                        for file,i,t in grid(a,stage,name):
                            path=d/name/file
                            rec=check(path)
                            assert rec['rows']==len(i)
                            frozen[str(path.relative_to(root))]=rec['sha256']
                            if name=='validation_rolling': first+=int((t==a.C.values[i]).sum())
                        if name=='validation_rolling': report(d,'initial',len(a)*h,first*h)
    df=pd.DataFrame(rows)
    write(root/'acceptance.csv',lambda t:df.to_csv(t,index=False))
    if deep:
        if not df.status.eq('verificado').all(): raise RuntimeError('Incompleto')
        path=root/'frozen.json'
        if path.exists(): assert json.loads(path.read_text())==frozen
        else: save(path,frozen)
    return df

def run(root,sig):
    for stage in CFG['stages']:
        for p in CFG['panels']:
            folder=root/p/stage
            a,xs=panel(p)
            train_x=[x[:k].copy() for x,k in zip(xs,a.C)] if stage=='development' else xs
            for seed in CFG['seeds']:
                d=folder/f'seed_{seed}'
                if (d/'done.json').exists():
                    assert json.loads((d/'done.json').read_text())['signature']==sig
                    continue
                print(time.ctime(),d,flush=True)
                if shutil.disk_usage(root).free<15e9: raise OSError('Reserva de disco atingida')
                net=train(d,p,stage,seed,train_x,sig)
                pack(d/'probe.zst',probe(net,train_x,*HM[p]))
                subprocess.run([sys.executable,'-m','experiment.train',str(d),p,stage],check=True)
                export(d,net,p,stage,a,xs,train_x)
                save(d/'done.json',dict(signature=sig,completed=time.time()))
                acceptance(root)
                del net
            aggregate(folder,p,stage,a,xs,train_x)

def finish(root):
    acceptance(root,True)
    setup(root,True)
    evaluate(root)
    lines=['# Avaliação das redes','',f"Tempo de calendário em horas {(time.time()-json.loads((root/'experiment.json').read_text(encoding='utf8'))['started'])/3600:.2f}",'']
    for f in sorted((root/'metrics').glob('*/*/*.csv')):
        lines.extend(['## '+str(f.relative_to(root)),'','~~~',f.read_text().strip(),'~~~',''])
    lines.append('Os intervalos condicionam nos ajustes e numa janela oficial por série. Os erros de ajuste são retrospectivos. A validação móvel contém trajetórias sobrepostas.')
    write(root/'results.md',lambda t:t.write_text('\n'.join(lines),encoding='utf8'))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('cmd',choices=['prepare','pilot','estimate','run','verify','evaluate','status','inspect','replay'])
    ap.add_argument('--profile',choices=['m4_author_fixed'],default='m4_author_fixed')
    ap.add_argument('--output',type=Path,default=ROOT/'runs/m4_author_fixed_01')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--path',type=Path)
    ap.add_argument('--id')
    ap.add_argument('--t',type=int)
    args=ap.parse_args()
    root=args.output.resolve()
    if args.cmd=='prepare':
        prepare()
        describe()
        audit()
        return
    if args.cmd=='pilot': return pilot()
    if args.cmd=='estimate': return print((BASE/'pilot/capacity.json').read_text())
    if args.cmd=='inspect': return print(inspect_window(args.path,args.id,args.t)['forecast'])
    if args.cmd=='replay': return print(state_hash(replay(args.path,args.t)))
    if args.cmd=='status': return print(pd.read_csv(root/'acceptance.csv').status.value_counts())
    if args.cmd!='run' and not (root/'experiment.json').exists(): raise FileNotFoundError(root)
    root.mkdir(parents=True,exist_ok=True)
    import msvcrt
    with (root.parent/(root.name+'.lock')).open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        sig=setup(root,args.resume or args.cmd!='run')
        if args.cmd=='run':
            acceptance(root)
            run(root,sig)
        if args.cmd=='verify': return acceptance(root,True)
        finish(root)

if __name__=='__main__': main()

