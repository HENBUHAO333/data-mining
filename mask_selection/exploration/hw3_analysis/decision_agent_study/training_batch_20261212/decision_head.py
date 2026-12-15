"""Inference-only trained head. Inputs are frozen pre-call embedding + geometry, no GT."""
import json
from pathlib import Path
import numpy as np
import torch
from train_batch import Head
from common import sha

class DecisionHead:
    def __init__(self,job_dir):
        job=Path(job_dir);self.frozen=json.loads((job/'frozen.json').read_text())
        if sha(job/'head.pt')!=self.frozen['checkpoint_sha256']:raise ValueError('Checkpoint hash mismatch')
        freeze=json.loads((job.parent/'ALL_MODELS_FROZEN.json').read_text())
        if sha(job.parent/'preprocessing.npz')!=freeze['preprocessing_sha256']:raise ValueError('Preprocessing hash mismatch')
        with np.load(job.parent/'preprocessing.npz',allow_pickle=False) as f:self.prep={k:f[k] for k in f.files}
        b=torch.load(job/'head.pt',map_location='cpu',weights_only=True)
        self.method=b['method'];self.model=Head(b['input_dim'],self.method,b['config']);self.model.load_state_dict(b['state_dict']);self.model.eval()

    def raw_score(self,embedding,geometry):
        e=np.asarray(embedding,dtype=np.float32).reshape(1,-1);g=np.asarray(geometry,dtype=np.float32).reshape(1,-1)
        e=e/np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-8)
        x=np.concatenate(((e-self.prep['center'])@self.prep['components'].T,g),axis=1)
        x=((x-self.prep['mean'])/self.prep['std']).astype(np.float32)
        with torch.no_grad():y=self.model(torch.from_numpy(x))
        if self.method=='mlp_risk':p=y.softmax(1)[0];return float(p[2]-p[0])
        return float(y[0,0])

    def decide(self,embedding,geometry,keep_score=None):
        score=self.raw_score(embedding,geometry)
        if self.method=='mlp_pairwise':
            if keep_score is None:raise ValueError('Pairwise head needs the current keep-action score')
            score-=keep_score
        threshold=self.frozen['threshold']
        return {'accept':threshold is not None and score>threshold,'score':score,'threshold':threshold}
