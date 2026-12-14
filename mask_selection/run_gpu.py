"""One-GPU queue. A time limit applies to this process only. This code never manages a Pod."""
import argparse, fcntl, subprocess, sys, math
from util import *
from verify_bundle import DATA,INDEX,verify

ROOT=Path('/workspace/segagent')
STAGES={'smoke':['smoke'],'pilot':['smoke','pilot'],'train':['smoke','train'],
        'evaluate':['evaluate'],'all':['smoke','pilot','train','evaluate']}

def tasks(stage):
    result=['preflight']
    for step in STAGES[stage]:
        result.append('collect_'+step)
        if step!='smoke':result.append(step)
    return result

def subset(samples,step,cfg):
    if step=='smoke': return samples[:2]
    if step=='pilot': return samples[:cfg['pilot']]
    if step=='train': return [s for s in samples if s['split'] in ('train','calib')]
    if step=='evaluate': return [s for s in samples if s['split']=='eval']
    raise ValueError('Unknown step')

def throughput(cache,samples,out,step,cfg):
    records=[read(cache/f"{s['image_id']}.json") for s in samples]
    elapsed=[r['wall'] for r in records]
    info=dict(images=len(samples),mean_sec=float(np.mean(elapsed)),median_sec=float(np.median(elapsed)),
              p95_sec=float(np.quantile(elapsed,.95)),candidates=sum(len(r['items']) for r in records),
              rule_has_alternate=sum(int(r['rule']>0) for r in records),
              mean_by_stage_sec={k:float(np.mean([r['seconds'].get(k,0.) for r in records]))
                                for k in sorted({k for r in records for k in r['seconds']})})
    if step in ('smoke','pilot'):
        info['estimated_full_collection_hours_excluding_load']=info['mean_sec']*(cfg['fit']+cfg['calib']+cfg['eval'])/3600
    save(out/(step+'_timing.json'),info)
    print('Collection timing, excludes startup and disk I/O',info,flush=True)

def worker(a):
    step=a.worker
    out=a.out
    index=out/'identity.json'
    cfg=read(HERE/'recipe.json')
    if step=='preflight':
        pack=verify()
        from collect_gpu import preflight
        env=preflight(a.model,a.checkpoint,out)
        content=dict(package=pack,device=env,refine=a.refine)
        if index.exists(): require(read(index)==content,'Changed device, recipe or input. Use a different output directory.')
        else:save(index,content)
        print('Environment OK',env,flush=True)
        return
    info=read(index)
    identity=sha(index)
    require(info['refine']==a.refine and info['package']['sha256']==sha(INDEX),'Changed job identity')
    manifest=read(DATA/'inference.json')
    phase=step.removeprefix('collect_')
    samples=subset(manifest['samples'],phase,cfg)
    cache=out/'records'
    if phase=='evaluate':
        from heads import frozen
        frozen(out/'full',identity,cfg,a.refine)
    if step.startswith('collect_'):
        from collect_gpu import collect
        collect(DATA,cache,manifest,samples,identity,a.model,a.checkpoint,cfg,a.refine,info['device'])
        throughput(cache,samples,out,phase,cfg)
    elif step in ('pilot','train'):
        from heads import train,load_groups
        labels=read(DATA/'fit_labels.json')
        require(set(labels)=={str(s['image_id']) for s in manifest['samples'] if s['split']!='eval'},'Wrong fit labels')
        groups=load_groups(cache,samples,labels,identity)
        scope='pilot' if step=='pilot' else 'full'
        train(groups,out/scope,identity,cfg,a.refine,'cuda',scope)
    elif step=='evaluate':
        from evaluate import evaluate
        evaluate(cache,samples,DATA/'eval_labels.json',out/'full',out/'evaluation',identity,cfg,a.refine,'cuda')
    else:raise ValueError('Unexpected worker')

def limited(cmd,deadline,env):
    left=deadline-time.monotonic()
    if left<=0:raise subprocess.TimeoutExpired(cmd,0)
    subprocess.run(cmd,check=True,timeout=left,env=env,cwd=HERE)

def queue(a):
    a.out.mkdir(exist_ok=True,parents=True)
    deadline=time.monotonic()+a.minutes*60
    env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
             PYTHONUNBUFFERED='1')
    with (a.out/'.running.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=dict(stage=a.stage,minutes=a.minutes,refine=a.refine,start_unix=time.time(),completed=[])
        path=a.out/'queue_status.json'
        try:
            for step in tasks(a.stage):
                status.update(current=step,state='running')
                save(path,status)
                print('Starting',step,'remaining minutes',round((deadline-time.monotonic())/60,2),flush=True)
                args=[sys.executable,'-u',str(HERE/'run_gpu.py'),'--out',str(a.out),'--model',str(a.model),
                    '--checkpoint',str(a.checkpoint),'--worker',step,'--minutes',str(a.minutes)]
                if a.refine:args.append('--refine')
                started=time.monotonic()
                limited(args,deadline,env)
                status['completed'].append(dict(step=step,wall_seconds=time.monotonic()-started))
            status.update(state='complete',current=None)
            return 0
        except subprocess.TimeoutExpired:
            status['state']='time_limit'
            print('Time limit reached. This script does not stop billing. Resume using the same output path.',flush=True)
            return 124
        except BaseException:
            status['state']='failed'
            raise
        finally:
            status['end_unix']=time.time()
            save(path,status)
            with (a.out/'history.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=STAGES,default='smoke')
    p.add_argument('--minutes',required=True,type=float)
    p.add_argument('--out',type=Path,default=ROOT/'runs/multi_candidate_20261214')
    p.add_argument('--model',type=Path,default=ROOT/'assets/segagent_qwen_runtime')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'assets/simpleclick/cocolvis_vit_large.pth')
    p.add_argument('--refine',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    require(math.isfinite(a.minutes) and a.minutes>0,'Supply a positive time limit')
    a.out,a.model,a.checkpoint=[v.resolve() for v in (a.out,a.model,a.checkpoint)]
    if a.worker:return worker(a)
    return queue(a)

if __name__=='__main__':sys.exit(main())
