"""Offline integrity check. Does not load models or inspect reference mask contents."""
from util import *
from collections import Counter

DATA=HERE/'data'
INDEX=HERE/'payload_manifest.json'

def verify():
    files=read(INDEX)['files']
    for fn,digest in files.items():
        p=(HERE/fn).resolve()
        image_file=(fn.startswith('data/images/') and p.parent==(DATA/'images').resolve()
                    and p.name==Path(fn).name and p.suffix=='.jpg')
        require((p.is_relative_to(HERE) or image_file) and sha(p)==digest,'Wrong package file '+fn)
    cfg=read(HERE/'recipe.json')
    manifest=read(DATA/'inference.json')
    samples=manifest['samples']
    n=cfg['fit']+cfg['calib']+cfg['eval']
    require(len(samples)==len({s['image_id'] for s in samples})==len(manifest['image_sha256'])==n,'Duplicate or missing IDs')
    require(len(set(manifest['image_sha256'].values()))==n,'Duplicate JPEG content')
    require(read(DATA/'dedup.json')['unique_new_pixels']==n,'Missing pixel check')
    require(Counter(s['split'] for s in samples)==dict(train=cfg['fit'],calib=cfg['calib'],eval=cfg['eval']),'Split counts')
    require(Counter(s['split'] for s in samples[:cfg['pilot']])==dict(train=400,calib=100),'Pilot membership')
    for s in samples:
        require(set(s)=={'image','image_id','height','width','split','caption'},'Unexpected inference field')
        require(s['image']==f"images/COCO_train2014_{s['image_id']:012d}.jpg",'Wrong image')
        require(manifest['image_sha256'][s['image']]==files['data/'+s['image']],'Image hash mismatch')
    assets=read(HERE/'assets.json')
    for n,digest in assets['code_sha256'].items():
        require(files['runtime/segagent/'+n]==digest,'Runtime drift '+n)
    info=dict(images=len(samples),files=len(files),sha256=sha(INDEX))
    print('Verified package',info,flush=True)
    return info

if __name__=='__main__':verify()
