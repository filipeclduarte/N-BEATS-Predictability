import io,json,os
import zstandard as zstd
import numpy as np
from .data import digest,write,save

def pack(path,arrays):
    n=len(arrays['idx'])
    assert all(len(v)==n for v in arrays.values())
    def serialize(tmp):
        with tmp.open('wb') as f:
            with zstd.ZstdCompressor(level=1).stream_writer(f,closefd=False) as z:
                buf=io.BytesIO()
                np.savez(buf,**arrays)
                z.write(buf.getbuffer())
            f.flush()
            os.fsync(f.fileno())
    write(path,serialize)
    record=dict(sha256=digest(path),rows=n,bytes=path.stat().st_size)
    save(path.with_suffix('.json'),record)
    return record

def check(path):
    rec=json.loads(path.with_suffix('.json').read_text())
    if digest(path)!=rec['sha256']: raise ValueError(path)
    return rec

def unpack(path,keys=None):
    check(path)
    with path.open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as z:
        with np.load(io.BytesIO(z.read())) as a:
            return {k:a[k] for k in (keys or a.files)}

def concat(rows):
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}

