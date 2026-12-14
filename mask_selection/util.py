import os, json, hashlib, csv, time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def require(x,msg):
    if not x: raise ValueError(msg)

def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def save(p,obj):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.part')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    tmp.replace(p)

def arrays(p,**kw):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.part')
    with tmp.open('wb') as f: np.savez_compressed(f,**kw)
    tmp.replace(p)

def table(p,rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def decode(seg):
    runs=[]
    acc=shift=0
    for char in seg['counts']:
        d=ord(char)-48
        require(0<=d<64,'RLE digit')
        acc|=(d&31)<<shift
        shift+=5
        if d&32:continue
        if d&16:acc-=1<<shift
        if len(runs)>2:acc+=runs[-2]
        require(acc>=0,'RLE run')
        runs.append(acc)
        acc=shift=0
    require(shift==0 and sum(runs)==int(np.prod(seg['size'])),'RLE shape')
    return np.repeat(np.arange(len(runs))%2==1,runs).reshape(seg['size'],order='F')

