"""Offline regression tests. Synthetic images and scores are never included in research results."""
import contextlib, io, tempfile, types, sys, subprocess
from unittest.mock import patch
from PIL import Image
from util import *
from collect_gpu import CODE,Engine,store_record,status,encode_record
from selection import proposals,choose
from heads import load_groups,train,frozen,flatten,transform
from evaluate import evaluate
from run_gpu import tasks,subset,limited
import torch

def reject(fn):
    try:fn()
    except (ValueError,FileNotFoundError,subprocess.TimeoutExpired):return
    raise AssertionError('Unexpected acceptance')

def mock_engine(root,cfg):
    sys.path.insert(0,str(CODE))
    with patch.dict(sys.modules,{'cv2':types.ModuleType('cv2'),'matplotlib':types.ModuleType('matplotlib'),
                                 'matplotlib.pyplot':types.ModuleType('matplotlib.pyplot')}):
        from third_party.SimpleClick.isegm.inference.clicker import Click,Clicker
        clickmod=sys.modules[Click.__module__]
        from evaltools.first_click_qwen import make_generate,make_apply_action,generation_overrides
        from evaltools.prm_k1_runtime import parse_qwen_click
        from evaltools.visual_utils import overlay_mask
    class Ground:
        def __init__(self):
            self.model=self;self.calls=[]
            self.answers=iter(['Positive point: (252,250)','<box>(300,300),(700,700)</box>',
                'Positive point: (751,750)','Positive point: (751,750)','Positive point: (380,380)'])
        def build_prompt(self,prompt,_):return prompt,None
        def generate_response(self,prompt,path,mask,conv):return self.generate(do_sample=False)
        def generate(self,**kw):
            self.calls.append(kw)
            return next(self.answers)
    class Seg:
        def image_process(self,img_path):return img_path
        def set_input_image(self,im):pass
        def get_prediction(self,tracker,box=None,mask=None):
            x=np.zeros((16,16),bool)
            for a in tracker.get_clicks():x[a.coords]=True
            return x
    ground=Ground()
    engine=Engine.__new__(Engine)
    engine.tmp=root;engine.cfg=cfg;engine.ground=ground;engine.seg=Seg()
    engine.env=dict(torch=torch,make_generate=make_generate,make_apply_action=make_apply_action,
        generation_overrides=generation_overrides,parse_qwen_click=parse_qwen_click,overlay_mask=overlay_mask,
        Click=Click,Clicker=Clicker)
    engine.embed=lambda path,caption:np.array([len(caption),int(path.exists())],dtype=np.float32)
    Image.new('RGB',(16,16)).save(root/'toy.jpg')
    s=dict(image_id=1,height=16,width=16,caption='something')
    with patch.dict(sys.modules,{Click.__module__:clickmod}), patch.object(torch.cuda,'synchronize',lambda:None):
        m,e,meta=engine.one(root/'toy.jpg',s,True)
    assert [p['source'] for p in meta['items']]==['greedy','click','box','refine']
    assert [x['do_sample'] for x in ground.calls]==[False,True,True,True,False]
    assert all(x['max_new_tokens']==128 for x in ground.calls)
    assert m.shape==(4,16,16) and m[-1].sum()==2 and meta['rule']==1
    assert (e[:,0,0]==6).all() and (e[:,1,0]==9).all()
    rec=encode_record(m,e,meta)
    assert [len(rec[k]) for k in ('clicks','pool','extra')]==[2,3,4]
    m[-1]=~m[-1]
    assert np.array_equal(encode_record(m,e,meta)['pool'],rec['pool'])
    m[-2]=~m[-2]
    assert np.array_equal(encode_record(m,e,meta)['clicks'],rec['clicks'])
    assert choose([3,0,4],1,[1.,1.,.4],5)==1 and choose([3,0,4],1,[1.,1.,.4],1)==2
    assert len(proposals([dict(click=None,outputs='')]*4,10,10)[0])==1
    return meta

def run():
    torch.set_num_threads(1)
    cfg=read(HERE/'recipe.json')
    assert tasks('all')==['preflight','collect_smoke','collect_pilot','pilot','collect_train','train','collect_evaluate','evaluate']
    samples=[dict(image_id=r[0],split=r[3]) for r in read(HERE/'split.json')['rows']]
    assert [len(subset(samples,k,cfg)) for k in ('smoke','pilot','train','evaluate')]==[2,500,4500,500]
    assert not set(x['image_id'] for x in subset(samples,'train',cfg)) & set(x['image_id'] for x in subset(samples,'evaluate',cfg))
    reject(lambda:limited([sys.executable,'-c','import time; time.sleep(2)'],time.monotonic()+.05,dict(os.environ)))
    cfg.update(steps=4,pca=5,hidden=12,fit=30,calib=10,eval=10)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        meta=mock_engine(root,cfg)
        identity='test-only'
        rng=np.random.default_rng(100)
        samples=[];labels={}
        for i in range(50):
            s=dict(image_id=i,split='train' if i<30 else 'calib' if i<40 else 'eval')
            samples.append(s)
            labels[str(i)]=dict(size=[16,16],counts='0P8') # 0 background, then 256 foreground
            m=rng.uniform(size=(4,16,16))<rng.uniform(.5,.95,size=(4,1,1))
            e=rng.normal(size=(4,2,12)).astype('float32')
            store_record(root,s,identity,m,e,meta)
        groups=load_groups(root,samples[:40],labels,identity)
        d,_,_=flatten(groups,'fusion')
        x,p=transform('fusion',d,dim=5)
        tr=d['split']=='train'
        d['raw'][~tr]=100
        x2,p2=transform('fusion',d,dim=5)
        assert np.allclose(x[tr],x2[tr])
        folder=root/'full'
        save(root/'eval.json',{str(i):labels[str(i)] for i in range(40,50)})
        def execute():return evaluate(root,samples[40:],root/'eval.json',folder,root/'results',identity,cfg,True,'cpu')
        reject(execute)
        reject(lambda:train(groups+groups[:1],folder,identity,cfg,True,'cpu','full'))
        reject(lambda:train(groups+load_groups(root,samples[40:41],labels,identity),folder,identity,cfg,True,'cpu','full'))
        with contextlib.redirect_stdout(io.StringIO()):
            train(groups,folder,identity,cfg,True,'cpu','full')
            stamp=frozen(folder,identity,cfg,True)
            assert len(stamp['jobs'])==18
            first={x:sha(x) for x in folder.glob('*.npz')}
            with patch('heads.fit',side_effect=AssertionError('Unnecessary training on resume')):
                train(groups,folder,identity,cfg,True,'cpu','full')
            assert all(sha(x)==h for x,h in first.items())
            results=execute()
            assert len(results['by_seed'])==20 and results['n']==10 and len(results['paired_contrasts'])==4
            assert results==execute()
        reject(lambda:frozen(folder,'changed',cfg,True))
        reject(lambda:frozen(folder,identity,cfg,False))
        path=folder/stamp['jobs'][0]['file']
        path.write_bytes(b'broken')
        reject(execute)
        reject(lambda:status(root,samples[0],'other'))
        (root/'0.npz').write_bytes(b'broken')
        reject(lambda:status(root,samples[0],identity))
        print('PASS | adapter controls, 50 synthetic images, 18 CPU heads, frozen evaluation, 10000 resamples, resume, isolation, corruption and timeout')

if __name__=='__main__':run()
