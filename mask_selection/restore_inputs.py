"""Restore the recorded split from licensed, local copies of the original data."""
from util import HERE,read,save,sha,require
from pathlib import Path
import sys
if len(sys.argv)!=3:
    raise SystemExit('Usage: python restore_inputs.py ANNOTATIONS_JSON TRAIN2014_DIRECTORY')
ann,images=map(lambda p:Path(p).resolve(),sys.argv[1:])
split=read(HERE/'split.json')
require(sha(ann)==split['annotation_sha256'],'Unexpected RefCOCO+ annotation version')
records=read(ann)['data']
samples=[]; fit={}; evaluation={}; hashes={}
D=HERE/'data'
D.mkdir(exist_ok=True)
if not (D/'images').exists(): (D/'images').symlink_to(images,target_is_directory=True)
require((D/'images').resolve()==images,'Existing input folder differs')
for i,j,c,part,digest in split['rows']:
    r=records[j]
    name=f'images/COCO_train2014_{i:012d}.jpg'
    require(int(r['image_name'])==i and sha(D/name)==digest,name)
    hashes[name]=digest
    samples.append(dict(image_id=i,image=name,height=int(r['height']),width=int(r['width']),caption=r['gt_ann']['caption'][c],split=part))
    (evaluation if part=='eval' else fit)[str(i)]=r['gt_ann']['segmentation']
require(len(evaluation)==500 and len(fit)==4500 and not set(evaluation)&set(fit),'invalid partition')
save(D/'inference.json',dict(samples=samples,image_sha256=hashes,seed=20261214))
save(D/'fit_labels.json',fit)
save(D/'eval_labels.json',evaluation)
from PIL import Image
from hashlib import sha256
seen=set()
for name in hashes:
    with Image.open(D/name) as im:
        seen.add(sha256(im.convert('RGB').tobytes()).hexdigest())
require(len(seen)==5000,'duplicate image')
save(D/'dedup.json',dict(unique_new_pixels=len(seen)))
files={p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.json') and p.name!='payload_manifest.json'}
for p in list(D.glob('*.json'))+list((HERE/'runtime').rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts:files[str(p.relative_to(HERE))]=sha(p)
files.update({'data/'+k:v for k,v in hashes.items()})
save(HERE/'payload_manifest.json',dict(files=files))
from verify_bundle import verify
verify()
