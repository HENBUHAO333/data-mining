"""Generate masks + two views per candidate. No label file is opened here."""
import os, sys, tempfile, shutil, platform
from pathlib import Path
import numpy as np
from PIL import Image
from util import HERE, read, require, save, sha, arrays, time
from selection import geometry,proposals

CODE=HERE/'runtime/segagent'

def verify_assets(model,ckpt):
    assets=read(HERE/'assets.json')
    require(sha(ckpt)==assets['checkpoint_sha256'],'SimpleClick checkpoint mismatch')
    for name,digest in assets['model_sha256'].items():
        require(sha(model/name)==digest,'Unexpected Qwen weight or code '+name)
    for name,digest in assets['code_sha256'].items():
        require(sha(CODE/name)==digest,'Runtime mismatch '+name)

def import_runtime():
    for p in (CODE/'evaltools',CODE,CODE/'third_party/SimpleClick'):
        if str(p) not in sys.path:sys.path.insert(0,str(p))
    import torch, transformers, cv2, timm, accelerate, tiktoken, einops
    from config import get_config
    from model_loader import load_model
    from evaltools.first_click_qwen import make_generate,make_apply_action,generation_overrides
    from evaltools.prm_k1_runtime import parse_qwen_click
    from evaltools.visual_utils import overlay_mask
    from third_party.SimpleClick.isegm.inference.clicker import Click,Clicker
    return locals()

def preflight(model,ckpt,out):
    verify_assets(model,ckpt)
    env=import_runtime()
    torch=env['torch']
    require(torch.cuda.is_available(),'CUDA required')
    require(shutil.disk_usage(out).free>5*1024**3,'Less than 5 GiB free for results')
    require(env['transformers'].__version__=='4.37.2','Use the archived transformers 4.37.2 environment')
    device=torch.cuda.get_device_properties(0)
    require(device.total_memory/2**30>=23,'Insufficient VRAM for this frozen model')
    a=torch.ones((32,32),device='cuda',dtype=torch.float16)
    require(bool(torch.all(a@a==32)),'CUDA failed')
    return dict(gpu=device.name,vram=device.total_memory/2**30,torch=str(torch.__version__),
                transformers=env['transformers'].__version__,cuda=torch.version.cuda,python=platform.python_version())

class Engine:
    def __init__(self,model,ckpt,data,tmp,config):
        os.environ['VIS_DIR']=str(tmp)
        self.tmp,self.cfg=tmp,config
        env=import_runtime()
        self.env=env
        torch=env['torch']
        saved=sys.argv
        try:
            sys.argv=[saved[0],'NoBRS','--model',str(model),'--img',str(data/'images'),
                      '--json',str(data/'inference.json'),'--checkpoint',str(ckpt),
                      '--config-path',str(CODE/'third_party/SimpleClick/config.yml'),
                      '--no_use_mask_module','--use_previous_mask','1','--n-clicks','1',
                      '--seg_model','simple_click','--grounding_model','qwen-full','--gpus','0']
            args=env['get_config']()
        finally:
            sys.argv=saved
        args.device=torch.device('cuda:0')
        args.target_iou=max(.8,args.target_iou)
        self.seg,self.ground=env['load_model'](args)
        self.ground.model.requires_grad_(False).eval()
        torch.cuda.synchronize()

    def embed(self,path,caption):
        # The prompt ends at the same query for every candidate. Only its image and caption vary.
        torch=self.env['torch']
        prompt,_=self.ground.build_prompt({'img_path':str(path),'caption':[caption]},None)
        prompt+='Current IOU:'
        ids=self.ground.tokenizer([prompt],return_tensors='pt',padding='longest').input_ids.cuda()
        out=self.ground.model.transformer(input_ids=ids,use_cache=False,output_hidden_states=False,return_dict=True)
        vec=out.last_hidden_state[0,-1].float().cpu().numpy().copy()
        require(vec.ndim==1 and np.isfinite(vec).all(),'Nonfinite embedding')
        return vec

    def one(self,path,s,refine):
        torch=self.env['torch']
        with torch.inference_mode():
            return self.forward(path,s,refine)

    def forward(self,path,s,refine):
        e=self.env; torch=e['torch']; cfg=self.cfg
        h,w=s['height'],s['width']
        t0=time.perf_counter()
        times={}
        def timed(key,fn):
            torch.cuda.synchronize()
            t=time.perf_counter()
            value=fn()
            torch.cuda.synchronize()
            times[key]=times.get(key,0.)+time.perf_counter()-t
            return value
        zero=torch.zeros((1,h,w),dtype=torch.uint8)
        prompt={'img_path':str(path),'caption':[s['caption']]}
        generate=e['make_generate'](self.ground,prompt,str(path),zero,strategy='sample',
                 temperature=cfg['temperature'],top_p=cfg['top_p'],seed=cfg['seed']+s['image_id']*10)
        image=self.seg.image_process(img_path=str(path))
        apply=e['make_apply_action'](self.seg,image,h,w)
        cands=[]
        for i in range(cfg['samples']+1):
            with e['generation_overrides'](self.ground.model,max_new_tokens=cfg['max_new_tokens']):
                output=timed('generate',lambda:generate(i,()))
            cands.append(dict(click=e['parse_qwen_click'](output,h,w),outputs=output))
        items,rule=proposals(cands,h,w)
        masks=[]
        for p in items:
            click=p['click']
            mask=timed('segment',lambda:apply(click)) if click else zero
            masks.append(mask.detach().cpu().numpy().reshape(h,w).astype(bool))
        extra=None
        if refine and items[rule]['click']:
            # Only the rule mask receives a second click. Full click history, no oracle.
            base=items[rule]['click']
            p,conv=self.ground.build_prompt(prompt,None)
            with e['generation_overrides'](self.ground.model,max_new_tokens=cfg['max_new_tokens']):
                extra=timed('refine_generate',lambda:self.ground.generate_response(
                    p,str(path),torch.from_numpy(masks[rule][None].astype(np.uint8)),conv))
            action=e['parse_qwen_click'](extra,h,w)
            if action and action!=base:
                def correct():
                    self.seg.set_input_image(image)
                    tracker=e['Clicker']()
                    for i,act in enumerate([base,action]):
                        tracker.add_click(e['Click'](is_positive=act['is_positive'],coords=tuple(act['coords'])))
                        value=self.seg.get_prediction(tracker,box=None,mask=None)
                        if isinstance(value,tuple):value=value[0]
                        value=np.asarray(value,dtype=bool).copy()
                        if i==0:require(np.array_equal(value,masks[rule]),'Refine first mask drift')
                    return value
                masks.append(timed('refine_segment',correct))
                items.append(dict(source='refine',step=cfg['samples']+1,click=action))
        masks=np.stack(masks)
        rgb=np.array(Image.open(path).convert('RGB'))
        features=[]
        for j,mask in enumerate(masks):
            overlay=e['overlay_mask'](rgb,torch.from_numpy(mask),color=(0,255,0))
            target=self.tmp/f'view{j}.jpg'
            Image.fromarray(overlay).save(target)
            try:
                visual=timed('neutral',lambda:self.embed(target,'object'))
                language=timed('matched',lambda:self.embed(target,s['caption']))
                features.append(np.stack([visual,language]))
            finally:
                target.unlink(missing_ok=True)
        meta=dict(rule=rule,items=items,generations=cands,extra=extra,
                  seconds=times,wall=time.perf_counter()-t0)
        return masks,np.stack(features),meta


def encode_record(masks,emb,meta):
    items,rule=meta['items'],meta['rule']
    n,h,w=masks.shape
    require(n==len(items) and emb.shape[:2]==(n,2) and emb.ndim==3 and np.isfinite(emb).all(),'Feature count')
    # Exclude unavailable masks before computing agreement in each ablation.
    nc=sum(c['source'] in ('greedy','click') for c in items)
    nf=sum(c['source']!='refine' for c in items)
    require(0<=rule<nc<=nf<=n<=5,'Invalid choice group')
    result=dict(masks=masks,emb=emb.astype(np.float32))
    for k,size in [('clicks',nc),('pool',nf),('extra',n)]:
        prefix=items[:size]
        x=geometry(masks[:size],prefix,rule)
        result[k]=np.column_stack([x,[p['source']=='refine' for p in prefix]]).astype(np.float32)
    return result

def status(folder,s,identity):
    stem=folder/str(s['image_id'])
    f=stem.with_suffix('.json')
    if not f.exists():return False
    r=read(f)
    require(r['image_id']==s['image_id'] and r['split']==s['split'] and r['identity']==identity,'Different run')
    require(r['sha256']==sha(stem.with_suffix('.npz')),'Broken mask cache '+str(f))
    return True

def store_record(folder,s,identity,masks,emb,meta):
    stem=folder/str(s['image_id'])
    packed=encode_record(masks,emb,meta)
    arrays(stem.with_suffix('.npz'),**packed)
    save(stem.with_suffix('.json'),dict(**meta,identity=identity,image_id=s['image_id'],split=s['split'],
                                        sha256=sha(stem.with_suffix('.npz'))))

def collect(data,folder,manifest,samples,identity,model,ckpt,config,refine,device):
    folder.mkdir(exist_ok=True,parents=True)
    pending=[s for s in samples if not status(folder,s,identity)]
    if not pending:
        print('Verified all cached images',len(samples),flush=True)
        return
    print('Remaining',len(pending),'of',len(samples),flush=True)
    with tempfile.TemporaryDirectory(prefix='seg_mc_') as tmp:
        engine=Engine(model,ckpt,data,Path(tmp),config)
        torch=engine.env['torch']
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        for i,s in enumerate(pending,1):
            path=data/s['image']
            require(sha(path)==manifest['image_sha256'][s['image']],'Image mismatch')
            masks,emb,meta=engine.one(path,s,refine)
            store_record(folder,s,identity,masks,emb,meta)
            if i<=3 or i%20==0 or i==len(pending):
                secs=time.monotonic()-start
                info=dict(completed=len(samples)-len(pending)+i,total=len(samples),
                          avg_seconds=secs/i,remaining_hours=(len(pending)-i)*secs/i/3600,
                          peak_gib=torch.cuda.max_memory_allocated()/2**30,device=device)
                save(folder.parent/'progress.json',info)
                print(info,flush=True)

