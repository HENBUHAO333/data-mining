"""Run frozen SimpleClick only, on the previous training split. No ground truth access."""
from pathlib import Path
import argparse, hashlib, json, os, sys, time
import numpy as np

HERE=Path(__file__).resolve().parent
BATCH=HERE.parent/'training_batch_20261212'
SOURCE=BATCH/'runs/decision_heads_v2_20261213a'
OUT=BATCH/'runs/box_recovery_train_20261213a'
WEIGHT=Path(os.environ.get('SIMPLECLICK_CHECKPOINT', 'cocolvis_vit_large.pth'))
sys.path[:0]=[str(BATCH),str(BATCH.parents[3]/'runtime/segagent/third_party/SimpleClick')]
from common import sha,atomic_json
from diagnose_candidates import box_center
def read(p):
    return json.loads(p.read_text())
def require(test,msg):
    if not test:raise ValueError(msg)

def plan():
    metadata=read(SOURCE/'cache/metadata.json')
    manifest=read(BATCH/'data/inference_manifest.json')
    require(sha(BATCH/'data/inference_manifest.json')==metadata['manifest_sha256'],'manifest mismatch')
    items=[]
    for s in manifest['samples']:
        if s['split']!='train':continue
        iid=s['image_id']
        path=SOURCE/f'collection/records/{iid}.json'
        require(sha(path)==metadata['record_sha256'][str(iid)],'prior record mismatch')
        record=read(path)
        require(record['image_id']==iid and record['split']=='train','training split only')
        cand=record['candidates']
        require(cand[0]['valid'] and cand[0]['click']['is_positive'],'unexpected baseline')
        alts=[c for c in cand[1:] if c['valid'] and not c['duplicate']]
        seen={tuple(c['click']['coords']) for c in cand if c['valid'] and c['click']['is_positive']}
        boxes=[]
        for c in cand[1:]:
            if c['valid']:continue
            point=box_center(c['outputs'],s['height'],s['width'],'xy')
            if point is None or point in seen:continue
            seen.add(point)
            boxes.append(dict(candidate=c['candidate'],point=list(point)))
        items.append(dict(image_id=iid,image=s['image'],image_sha256=manifest['image_sha256'][Path(s['image']).name],
            h=s['height'],w=s['width'],greedy=cand[0]['click']['coords'],old_alts=len(alts),
            first_alt=alts[0]['candidate'] if alts else 0,boxes=boxes))
    # Process the primary comparison first. Inside each group use original manifest order.
    items.sort(key=lambda r:(not (not r['old_alts'] and r['boxes']),not r['boxes']))
    require(len({r['image_id'] for r in items})==len(items)==400,'train IDs')
    require(sum(len(r['boxes']) for r in items)==463 and sum(not r['old_alts'] and bool(r['boxes']) for r in items)==91,'plan changed')
    return items

def predictor(checkpoint,device):
    import torch
    from isegm.model.modeling.transformer_helper.cross_entropy_loss import CrossEntropyLoss,cross_entropy
    from isegm.utils.serialization import load_model
    from isegm.model.modeling.pos_embed import interpolate_pos_embed_inference
    from isegm.inference.predictors import get_predictor
    from isegm.inference.clicker import Click,Clicker
    with torch.serialization.safe_globals([CrossEntropyLoss,cross_entropy]):
        payload=torch.load(checkpoint,weights_only=True,map_location='cpu',mmap=True)
    model=load_model(payload['config'],False)
    model.load_state_dict(payload['state_dict'],strict=True,assign=True)
    del payload
    model.requires_grad_(False).to(device).eval()
    interpolate_pos_embed_inference(model.backbone,(448,448),device)
    p=get_predictor(model,'NoBRS',device,prob_thresh=.49,with_flip=True,
                    predictor_params={},zoom_in_params={'skip_clicks':-1,'target_size':(448,448)})
    @torch.inference_mode()
    def predict(rgb,point):
        start=time.perf_counter()
        p.set_input_image(rgb)
        clicker=Clicker()
        clicker.add_click(Click(is_positive=True,coords=tuple(point)))
        mask=np.asarray(p.get_prediction(clicker))>.49
        require(mask.shape==rgb.shape[:2],'mask shape')
        return mask,time.perf_counter()-start
    return predict

def original(iid):
    p=SOURCE/f'collection/records/{iid}.npz'
    require(sha(p)==read(p.with_suffix('.json'))['npz_sha256'],'old mask hash')
    with np.load(p,allow_pickle=False) as f:
        return {int(k):m.astype(bool) for k,m in zip(f['candidate'],f['masks'])}
def match(a,b):
    return float((a&b).sum()/max(1,(a|b).sum())) if a.any() or b.any() else 1.0

def main():
    import cv2,torch
    ap=argparse.ArgumentParser()
    ap.add_argument('--limit',type=int)
    ap.add_argument('--device',choices=['mps','cpu'],default='mps')
    ap.add_argument('--checkpoint',type=Path,default=WEIGHT)
    ap.add_argument('--out',type=Path,default=OUT)
    args=ap.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    out=args.out
    rows=plan()
    ck=sha(args.checkpoint)
    require(ck==read(SOURCE/'collection/identity.json')['checkpoint_sha256'],'wrong checkpoint')
    (out/'predictions').mkdir(parents=True,exist_ok=True)
    fingerprint=dict(sha256=ck,device=args.device,torch=str(torch.__version__),cv2=cv2.__version__,
        script=sha(Path(__file__)),extractor=sha(BATCH/'diagnose_candidates.py'),
        plan=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),threshold=.49,
        scope='400 training images only. No GT used to choose actions. Positive click at each unique xy box center.')
    ident=out/'identity.json'
    if ident.exists():require(read(ident)==fingerprint,'run changed, use another --out')
    atomic_json(ident,fingerprint)
    atomic_json(out/'plan.json',rows)
    t0=time.perf_counter()
    run=predictor(args.checkpoint,torch.device(args.device))
    print('Loaded',args.device,round(time.perf_counter()-t0,2),'s',flush=True)
    active=[r for r in rows if r['boxes']]
    times=[]
    for i,r in enumerate(active[:args.limit],1):
        iid=r['image_id']
        target=out/f'predictions/{iid}.npz'
        info=target.with_suffix('.json')
        if info.exists():
            require(sha(target)==read(info)['sha256'],'prediction hash')
            continue
        img=BATCH/'data'/r['image']
        require(sha(img)==r['image_sha256'],'image changed')
        rgb=cv2.cvtColor(cv2.imread(str(img)),cv2.COLOR_BGR2RGB)
        require(rgb.shape[:2]==(r['h'],r['w']),'shape changed')
        ref=original(iid)[0]
        local,sec=run(rgb,r['greedy'])
        agreement=match(local,ref)
        if agreement<.98:raise RuntimeError(f'Original click replay differs on {iid}: {agreement}')
        masks=[local]
        secs=[sec]
        for b in r['boxes']:
            m,sec=run(rgb,b['point'])
            masks.append(m)
            secs.append(sec)
        with target.with_suffix('.part').open('wb') as f:
            np.savez_compressed(f,masks=np.stack(masks),seconds=np.array(secs))
        target.with_suffix('.part').replace(target)
        atomic_json(info,dict(sha256=sha(target),image_id=iid,seconds=secs,
            replay_iou=agreement,changed_pixels=int((ref^local).sum())))
        times.extend(secs)
        if i<=4 or i%20==0 or i in (91,len(active)):
            print(f'{i}/{len(active)} id={iid} replay={agreement:.7f} centers={len(masks)-1} median={np.median(times):.3f}s elapsed={time.perf_counter()-t0:.1f}s',flush=True)
    if not args.limit:
        atomic_json(out/'complete.json',dict(images=len(active),new_centers=sum(len(r['boxes']) for r in active),
            plan=fingerprint['plan'],script=fingerprint['script'],elapsed_last_process=time.perf_counter()-t0))
if __name__=='__main__':main()
