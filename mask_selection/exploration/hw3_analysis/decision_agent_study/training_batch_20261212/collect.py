"""GPU collection. Reads images/captions only; never opens offline_labels.json."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
import numpy as np
from common import FEATURE_VERSION, atomic_json, precall_geometry, sha

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True); p.add_argument('--checkpoint',required=True)
    p.add_argument('--segagent-code',default=str(HERE.parents[3]/'runtime/segagent'))
    p.add_argument('--data',default=str(HERE/'data')); p.add_argument('--config',default=str(HERE/'batch.json'))
    p.add_argument('--out',required=True); p.add_argument('--limit',type=int)
    a=p.parse_args(); data=Path(a.data).resolve(); out=Path(a.out).resolve(); code=Path(a.segagent_code).resolve()
    out.mkdir(parents=True,exist_ok=True); (out/'records').mkdir(exist_ok=True); (out/'tmp').mkdir(exist_ok=True)
    os.environ['VIS_DIR']=str(out/'tmp')
    for path in (code/'evaltools',code,code/'third_party/SimpleClick'): sys.path.insert(0,str(path))
    import torch
    import transformers
    from PIL import Image
    from config import get_config
    from model_loader import load_model
    from evaltools.first_click_qwen import make_generate,make_apply_action,generation_overrides
    from evaltools.prm_k1_runtime import parse_qwen_click
    from evaltools.visual_utils import overlay_mask
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required for frozen backbone collection')
    cfg=json.loads(Path(a.config).read_text()); manifest=json.loads((data/'inference_manifest.json').read_text())
    samples=manifest['samples']
    if a.limit: samples=samples[:a.limit]
    # Hash every checkpoint shard once per invocation, including custom model code.
    model_path=Path(a.model).resolve()
    shards=sorted(model_path.glob('*.safetensors'))
    if not shards: raise ValueError('Model safetensors not found')
    identity={'feature_version':FEATURE_VERSION,'uses_candidate_mask_features':False,
        'config_sha256':sha(a.config),'manifest_sha256':sha(data/'inference_manifest.json'),
        'checkpoint_sha256':sha(a.checkpoint),
        'model_sha256':{x.name:sha(x) for x in sorted(model_path.iterdir()) if x.is_file() and x.suffix in {'.py','.json','.safetensors','.tiktoken'}},
        'code_sha256':{str(x.relative_to(code)):sha(x) for x in sorted(code.rglob('*')) if x.suffix in {'.py','.yml'}},
        'collector_sha256':sha(__file__),'common_sha256':sha(HERE/'common.py'),
        'versions':{'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,'cuda':torch.version.cuda},
        'gpu':torch.cuda.get_device_name(0)}
    identity_file=out/'identity.json'
    if identity_file.exists() and json.loads(identity_file.read_text())!=identity:
        raise ValueError('Resume identity changed; use a NEW output directory')
    atomic_json(identity_file,identity)
    identity_hash=sha(identity_file)
    sys.argv=[sys.argv[0],'NoBRS','--model',str(model_path),'--img',str(data/'images'),
        '--json',str(data/'inference_manifest.json'),'--checkpoint',a.checkpoint,
        '--config-path',str(code/'third_party/SimpleClick/config.yml'),'--no_use_mask_module',
        '--use_previous_mask','1','--n-clicks','1','--seg_model','simple_click','--grounding_model','qwen-full','--gpus','0']
    args=get_config(); args.device=torch.device('cuda:0'); args.target_iou=max(.8,args.target_iou)
    start=time.perf_counter(); segmenter,grounding=load_model(args); torch.cuda.synchronize()
    grounding.model.requires_grad_(False); grounding.model.eval()
    load_seconds=time.perf_counter()-start
    def timed(fn):
        torch.cuda.synchronize(); t=time.perf_counter(); value=fn(); torch.cuda.synchronize()
        return value,time.perf_counter()-t
    def embed(overlay_path,caption,action_text):
        prompt,_=grounding.build_prompt({'img_path':str(overlay_path),'caption':[caption]},None)
        prompt+=action_text
        ids=grounding.tokenizer([prompt],return_tensors='pt',padding='longest').input_ids.cuda()
        with torch.inference_mode():
            result=grounding.model.transformer(input_ids=ids,use_cache=False,output_hidden_states=False,return_dict=True)
            vector=result.last_hidden_state[0,-1].float().cpu().numpy().copy()
        if vector.ndim!=1 or not np.isfinite(vector).all(): raise ValueError('Invalid frozen representation')
        return vector
    def canonical(raw):
        # Preserve original normalized row/column coordinates, do not re-quantize pixels.
        match=re.search(r'(Positive|Negative)\s+point\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)',raw)
        return f'Proposed action: reset the segmentation state and apply {match[1]} point: ({match[2]}, {match[3]}).'
    def mask_array(mask,h,w): return mask.detach().cpu().numpy().reshape(h,w).astype(np.uint8)
    processed=restored=0; loop_start=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    for number,s in enumerate(samples,1):
        iid=s['image_id']; h=s['height']; w=s['width']; record_path=out/'records'/f'{iid}.json'; npz=record_path.with_suffix('.npz')
        image_path=data/s['image']
        if sha(image_path)!=manifest['image_sha256'][image_path.name]: raise ValueError('Image hash changed')
        if record_path.exists():
            r=json.loads(record_path.read_text())
            if r['identity_sha256']!=identity_hash or sha(npz)!=r['npz_sha256']: raise ValueError('Record integrity failure')
            restored+=1; continue
        sample_start=time.perf_counter(); empty=torch.zeros((1,h,w),dtype=torch.uint8)
        inputs={'img_path':str(image_path),'caption':[s['caption']]}
        generate=make_generate(grounding,inputs,str(image_path),empty,strategy='sample',
            temperature=cfg['temperature'],top_p=cfg['top_p'],seed=cfg['generation_seed']+iid*10)
        apply=make_apply_action(segmenter,segmenter.image_process(img_path=str(image_path)),h,w)
        rows=[]; embeddings=[]; geometry=[]; masks=[]; row_ids=[]; seen=set(); greedy_click=None
        base=np.zeros((h,w),dtype=np.uint8)
        overlay_path=out/'tmp'/f'{iid}_greedy.jpg'
        for candidate in range(cfg['candidate_count']):
            with torch.inference_mode(),generation_overrides(grounding.model,max_new_tokens=cfg['max_new_tokens']):
                raw,gen_time=timed(lambda:generate(candidate,()))
            click=parse_qwen_click(raw,h,w)
            key=None if click is None else (click['is_positive'],*click['coords'])
            duplicate=key in seen if key is not None else False
            entry={'candidate':candidate,'outputs':raw,'click':click,'valid':click is not None,'duplicate':duplicate,
                'seconds':{'generate':gen_time,'segment':0.,'feature':0.},'feature_row':None}
            if candidate==0:
                greedy_click=click
                if click is not None:
                    with torch.inference_mode(): mask,secs=timed(lambda:apply(click))
                    base=mask_array(mask,h,w); entry['seconds']['segment']=secs; seen.add(key)
                image=np.asarray(Image.open(image_path).convert('RGB'))
                Image.fromarray(overlay_mask(image,torch.from_numpy(base),color=(0,255,0))).save(overlay_path)
                vector,secs=timed(lambda:embed(overlay_path,s['caption'],'Proposed action: keep the current mask without another segmentation call.'))
                entry['seconds']['feature']=secs
                current=base; geom=precall_geometry(base,None,greedy_click,s['caption'])
            elif click is not None and not duplicate:
                # These inputs exist BEFORE the candidate tool call. Candidate mask is never passed to embed.
                vector,secs=timed(lambda:embed(overlay_path,s['caption'],canonical(raw)))
                entry['seconds']['feature']=secs; geom=precall_geometry(base,click,greedy_click,s['caption'])
                with torch.inference_mode(): mask,secs=timed(lambda:apply(click))
                current=mask_array(mask,h,w); entry['seconds']['segment']=secs; seen.add(key)
            else:
                rows.append(entry); continue
            entry['feature_row']=len(row_ids); row_ids.append(candidate)
            embeddings.append(vector); geometry.append(geom); masks.append(current); rows.append(entry)
        tmp=npz.with_suffix('.npz.part')
        with tmp.open('wb') as f: np.savez_compressed(f,embedding=np.stack(embeddings),geometry=np.stack(geometry),
            masks=np.stack(masks),candidate=np.asarray(row_ids,dtype=np.int16))
        tmp.replace(npz)
        atomic_json(record_path,{'image_id':iid,'split':s['split'],'height':h,'width':w,'caption':s['caption'],
            'identity_sha256':identity_hash,'npz_sha256':sha(npz),'candidates':rows,
            'sample_seconds':time.perf_counter()-sample_start})
        overlay_path.unlink(missing_ok=True); processed+=1
        print(f'[{number}/{len(samples)}] {iid}: {len(row_ids)-1} distinct alternative(s); {time.perf_counter()-sample_start:.1f}s',flush=True)
    atomic_json(out/'collection_summary.json',{'images':len(samples),'processed':processed,'restored':restored,
        'model_load_seconds':load_seconds,'loop_seconds_this_process':time.perf_counter()-loop_start,
        'peak_cuda_memory_MiB':torch.cuda.max_memory_allocated()/2**20,'identity_sha256':identity_hash,
        'gpu':torch.cuda.get_device_name(0)})

if __name__=='__main__': main()
