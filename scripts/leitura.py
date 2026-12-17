"""Leitura de uma partição Zstandard sem dependências da rede neural."""
import io,json,hashlib,csv,argparse
from pathlib import Path
import zstandard as zstd
import numpy as np

def sha256(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def unpack(path, keys=None):
    path=Path(path)
    meta=json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
    if sha256(path)!=meta['sha256']: raise ValueError(f'Arquivo divergente {path}')
    with path.open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as buf:
        with np.load(io.BytesIO(buf.read()),allow_pickle=False) as data:
            d={k:data[k] for k in (keys or data.files)}
    if any(len(v)!=meta['rows'] for v in d.values()): raise ValueError('Quantidade inesperada de linhas')
    return d

def verificar(base,prefixo=''):
    catalogo=Path(__file__).resolve().parents[1]/'catalogo/inventario.csv'
    ok=0
    falhas=[]
    with catalogo.open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            k=row['caminho']
            if not k.startswith(prefixo): continue
            path=Path(base)/k
            if not path.is_file() or path.stat().st_size!=int(row['bytes']) or sha256(path)!=row['sha256']:
                falhas.append(k)
                print('Ausente ou divergente',k)
            else: ok+=1
    if ok==0 or falhas: raise SystemExit(f'Verificados {ok}. Falhas {len(falhas)}. Confira o caminho e o prefixo.')
    print(f'{ok} arquivos verificados por SHA-256.')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('base',type=Path)
    ap.add_argument('--prefixo',default='')
    a=ap.parse_args()
    verificar(a.base,a.prefixo)
