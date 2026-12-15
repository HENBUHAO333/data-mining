#!/usr/bin/env python3
"""Descriptive calibration of per-candidate scores on the development set."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from train_pairwise import ev

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
ann=ev.expand_annotation(ROOT/'runpod_preparation/final_project_20261130/splits_ready/refcoco+_development.json')
fig,axes=plt.subplots(1,2,figsize=(10,4.7),layout='constrained')
summary={}
for ax,(strategy,label,color) in zip(axes,[('sample','Sampling','#2563eb'),('exclude','Masked regions','#c2410c')]):
    records=json.loads((HERE/f'dev200_{strategy}_candidates.json').read_text())
    ev.evaluate(records,ann,.5)
    scores=[];truth=[];sample_ids=[]
    for rec in records:
        gt=ev.decode(ann[rec['index']]['gt'],rec['height'],rec['width'])
        for c in rec['pred_list']:
            v=c.get('self_score')
            if not c['valid'] or c['duplicate_of'] is not None or v is None: continue
            mask=ev.decode(c['mask'],*gt.shape)
            i,u=ev.inter_union(mask,gt)
            scores.append(float(v));truth.append(100*ev.ratio(i,u));sample_ids.append(rec['index'])
    s=np.asarray(scores);t=np.asarray(truth)
    count=int(((s>=80)&(t<10)).sum())
    summary[strategy]={'images':len(records),'scored_distinct_clicks':len(s),
                       'self_score_at_least_80_true_iou_below_10':count,
                       'images_with_at_least_one_high_score_low_iou':len(set(np.asarray(sample_ids)[(s>=80)&(t<10)].tolist()))}
    ax.scatter(s,t,s=12,alpha=.22,c=color,edgecolors='none')
    ax.plot([0,100],[0,100],'--',color='#888',linewidth=1)
    ax.axvline(80,color='#777',linewidth=.8,linestyle=':')
    ax.axhline(10,color='#777',linewidth=.8,linestyle=':')
    ax.set(xlim=(-3,103),ylim=(-3,103),xlabel='Model self-score',ylabel='True mask IoU (%)',title=label)
    ax.text(.03,.92,f'{count} high-score / low-IoU candidates',transform=ax.transAxes,fontsize=8)
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
fig.suptitle('Candidate self-scores on the 200-image development set',weight='bold')
fig.text(.5,-.03,'Candidates from the same image are correlated; ground truth is used only for offline analysis.',ha='center',fontsize=8)
fig.savefig(HERE/'dev200_selfscore_calibration.png',dpi=180,bbox_inches='tight')
fig.savefig(HERE/'dev200_selfscore_calibration.pdf',bbox_inches='tight')
(HERE/'dev200_selfscore_calibration.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
