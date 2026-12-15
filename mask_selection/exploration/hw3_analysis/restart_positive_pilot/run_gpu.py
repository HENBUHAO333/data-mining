#!/usr/bin/env python3
"""Model-run entry point. Needs existing SegAgent dependencies and a GPU.

Creates a new output directory; never overwrites/resumes. The ten-image pilot
is scored only by this experiment's separate offline scoring script.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
STUDY=HERE.parent/'restart_study'
REPO=ROOT/'../runtime/segagent'


def filehash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--image-dir',type=Path,required=True,help='directory containing COCO_train2014_*.jpg')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--max-samples',type=int,choices=[1,10],required=True,
                   help='1 for smoke test or 10 for the fixed development pilot')
    args=p.parse_args()
    ann=STUDY/'samples/refcoco+_restart_development.json'
    if args.output_dir.exists(): p.error('output directory exists; choose a new one')
    if args.max_samples is not None and args.max_samples <= 0: p.error('max-samples must be positive')
    records=json.loads(ann.read_text())['data']
    if args.max_samples: records=records[:args.max_samples]
    for rec in records:
        path=args.image_dir/f"COCO_train2014_{rec['image_name']:012d}.jpg"
        if not path.is_file(): p.error(f'missing image {path}')
    if not args.model.is_dir() or not args.checkpoint.is_file(): p.error('model directory or checkpoint missing')
    weights=sorted([*args.model.glob('*.safetensors'),*args.model.glob('*.bin')])
    if not weights: p.error('no model weight files found')
    args.output_dir.mkdir(parents=True)
    os.environ['VIS_DIR']=str(args.output_dir.resolve())
    sys.path[:0]=[str(HERE),str(STUDY),str(REPO),str(REPO/'third_party/SimpleClick'),str(REPO/'evaltools')]
    from evaltools.config import get_config
    # Reuse the baseline CLI defaults and the previously recorded settings.
    sys.argv=['baseline','NoBRS','--model',str(args.model.resolve()),'--checkpoint',str(args.checkpoint.resolve()),
              '--config-path',str((REPO/'third_party/SimpleClick/config.yml').resolve()),
              '--no_use_mask_module','--use_previous_mask','1','--n-clicks','2',
              '--seg_model','simple_click','--grounding_model','qwen-full']
    cfg=get_config()
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA not available; no experiment was run')
    cfg.device=torch.device('cuda:0')
    from evaltools.model_loader import load_model
    from third_party.SimpleClick.isegm.inference.clicker import Click,Clicker
    from evaltools.eval_result_iou import _parse_model_iou
    from pycocotools import mask as coco
    from qwen_adapter import run_model_pair,RESTART_INSTRUCTION
    import numpy as np
    code=[HERE/'run_gpu.py',HERE/'qwen_adapter.py',STUDY/'branch_runtime.py',STUDY/'simpleclick_adapter.py',
          REPO/'evaltools/model_loader.py',REPO/'evaltools/config.py',
          REPO/'third_party/SimpleClick/isegm/inference/predictors/base.py']
    config={'model_weights':{x.name:filehash(x) for x in weights},
            'model_configs':{x.name:filehash(x) for x in sorted(args.model.glob('*.json'))},
            'checkpoint_sha256':filehash(args.checkpoint),
            'code_sha256':{str(x.relative_to(ROOT)):filehash(x) for x in code},
            'settings':{'model':'qwen-full','segmenter':'simple_click','mode':'NoBRS',
                        'previous_mask':1,'max_clicks':2,'undo_radius':cfg.undo_radius,
                        'restart_instruction':RESTART_INSTRUCTION,'generation':'model generation config, do_sample=False',
                        'sample_count':args.max_samples,'sample_selection':'first records of fixed development manifest'},
            'torch_version':torch.__version__}
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    (args.output_dir/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    segmenter,grounder=load_model(cfg)
    def encode(a):
        enc=coco.encode(np.asfortranarray(a,dtype=np.uint8)); enc['counts']=enc['counts'].decode('ascii'); return enc
    results=[]
    for idx,rec in enumerate(records):
        image_path=args.image_dir/f"COCO_train2014_{rec['image_name']:012d}.jpg"
        caption=rec['gt_ann']['caption'][0]  # Only caption, not GT, enters inference.
        out=run_model_pair(image_path=str(image_path),caption=caption,height=rec['height'],width=rec['width'],
                           grounder=grounder,segmenter=segmenter,click_class=Click,
                           clicker_class=Clicker,undo_radius=cfg.undo_radius)
        if not out['initial_valid']:
            item={'image_id':rec['image_name'],'masks':{'first':None,'refine':None,'restart':None},
                  'initial_valid':False,'self_score':None,'valid':{'refine':False,'restart':False},
                  'initial_raw':out['initial_raw'],'cost':{'initial_model_calls':1,'initial_segmentation_calls':0,
                     'initial_generation_seconds':out['initial_generation_seconds'],'initial_segmentation_seconds':0.0}}
        else:
            branches=out['branches']; refine=branches['refine']; restart=branches['restart']
            item={'image_id':rec['image_name'],'initial_valid':True,
                  'masks':{'first':encode(out['first_mask']),'refine':encode(refine['mask']),'restart':encode(restart['mask'])},
                  'initial_raw':out['initial_raw'],'first_action':asdict(out['first_action']),
                  'self_score':_parse_model_iou({'outputs':refine['raw']}),
                  'valid':{'refine':refine['valid'],'restart':restart['valid']},
                  'branches':{name:{'raw':b['raw'],'action':asdict(b['action']) if b['action'] else None,
                                      'elapsed_seconds':b['elapsed_seconds'],'model_calls':b['model_calls'],
                                      'generation_seconds':b['generation_seconds'],
                                      'segmentation_seconds':b['segmentation_seconds'],
                                      'segmentation_calls':b['segmentation_calls']} for name,b in branches.items()},
                  'cost':{key:out[key] for key in ['initial_model_calls','initial_segmentation_calls',
                     'diagnostic_replay_segmentation_calls','branch_generation_calls','branch_segmentation_calls',
                     'diagnostic_elapsed_seconds','initial_generation_seconds','initial_segmentation_seconds']}}
        results.append(item)
        # JSONL append survives a failure without pretending an incomplete batch
        # is a complete evaluation. Never resume silently with changed settings.
        with (args.output_dir/'records.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(item,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())
        print(f'{idx+1}/{len(records)} image {rec["image_name"]}',flush=True)
    payload={'annotation_sha256':filehash(ann),'config_sha256':fingerprint,'records':results}
    (args.output_dir/'predictions.json').write_text(json.dumps(payload)+'\n')
    print(f'Finished {len(results)} development pilot samples. These are exploratory, not a final evaluation.')


if __name__=='__main__': main()
