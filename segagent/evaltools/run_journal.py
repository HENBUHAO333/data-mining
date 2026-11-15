"""Durable per-expression checkpoints for a single SegAgent evaluation run."""
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path


def canonical_hash(value):
    raw=json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()


def sample_hash(sample):
    return canonical_hash({key: sample[key] for key in ('img_path','height','width','caption','gt_mask')})


def atomic_json(path, value):
    path=Path(path)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(value,f,ensure_ascii=False,separators=(',',':'))
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        dirfd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(dirfd)
        finally:os.close(dirfd)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


class RunJournal:
    def __init__(self, directory, identity, resume=False):
        self.directory=Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        self.lock=(self.directory/'run.lock').open('a+')
        try:
            fcntl.flock(self.lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError('Another process is using this run journal')
        self.manifest_path=self.directory/'manifest.json'
        self.records_dir=self.directory/'records'
        try:
            if self.manifest_path.exists():
                if not resume:raise RuntimeError('Run already exists; use --resume or choose a new output directory')
                with self.manifest_path.open(encoding='utf-8') as f: existing=json.load(f)
                if existing != identity:raise RuntimeError('Run configuration or inputs changed; refusing to resume')
                if not self.records_dir.is_dir():raise RuntimeError('Run records directory is missing')
            else:
                if resume:raise RuntimeError('Cannot resume: run manifest not found')
                if self.records_dir.exists() and any(self.records_dir.iterdir()):raise RuntimeError('Records exist without a manifest; refusing to overwrite')
                self.records_dir.mkdir(exist_ok=True)
                atomic_json(self.manifest_path,identity)
        except BaseException:
            self.close();raise

    def load(self,index,expected_sample_hash):
        p=self.records_dir/f'{index:08d}.json'
        if not p.exists(): return None
        try:
            with p.open(encoding='utf-8') as f: obj=json.load(f)
            if obj['index']!=index or obj['sample_sha256']!=expected_sample_hash:raise ValueError('sample identity mismatch')
            rec=obj['record']
            if not isinstance(rec,dict) or not isinstance(rec.get('pred_list'),list):raise ValueError('invalid prediction record')
            if canonical_hash(rec)!=obj['record_sha256']:raise ValueError('record checksum mismatch')
            return rec
        except (ValueError,KeyError,TypeError,json.JSONDecodeError) as e:
            raise RuntimeError(f'Invalid checkpoint {p}: {e}') from e

    def commit(self,index,expected_sample_hash,record):
        p=self.records_dir/f'{index:08d}.json'
        if p.exists():raise RuntimeError(f'Refusing to overwrite checkpoint {p}')
        if not isinstance(record,dict) or not isinstance(record.get('pred_list'),list):raise ValueError('Invalid prediction record')
        obj={'index':index,'sample_sha256':expected_sample_hash,'record_sha256':canonical_hash(record),'record':record}
        atomic_json(p,obj)

    def close(self):
        if not self.lock.closed:
            fcntl.flock(self.lock.fileno(),fcntl.LOCK_UN)
            self.lock.close()
