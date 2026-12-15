"""Extract the Table 2 per-image counts from the archived candidate outputs."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

def main(root, splits, images, out):
    sys.path.insert(0, str(root))
    from train_pairwise import ev, mask_features
    ann = ev.expand_annotation(splits / 'refcoco+_heldout.json')
    model = json.loads((root / 'pairwise_joint_ranker_v1.json').read_text())
    mean, scale, coef = [np.asarray(model[k]) for k in ('mean', 'scale', 'coef')]
    with out.open('x', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['strategy','image_id','k','policy','index','intersection','union'])
        for strategy in ['sample','exclude']:
            data = json.loads((root / f'heldout300_{strategy}_candidates.json').read_text())
            ev.evaluate(data, ann, .5)
            for rec in data:
                iid = int(Path(rec['img_path']).stem.split('_')[-1])
                image = np.asarray(Image.open(images / Path(rec['img_path']).name).convert('RGB'))
                items = rec['pred_list']
                assert len(items) == 8 and items[0]['valid']
                scores = {i:float(((mask_features(c, image, rec['caption'][0])-mean)/scale)@coef)
                          for i,c in enumerate(items) if c['valid'] and c['duplicate_of'] is None}
                h,w = rec['height'], rec['width']
                gt = ev.decode(ann[rec['index']]['gt'], h, w)
                for k in [1,2,4,8]:
                    picks = {'greedy':0} if k==1 else {
                        'self_score':ev.select_by_self_score(items[:k]),
                        'pairwise':max((i for i in scores if i<k),key=lambda i:(scores[i],-i))}
                    for policy, j in picks.items():
                        mask = ev.decode(items[j]['mask'], h, w)
                        writer.writerow([strategy,iid,k,policy,j,*ev.inter_union(gt,mask)])

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
