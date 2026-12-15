"""Retrospective analysis of the opportunity from boxes. Never used for selection."""
from util import *
from collections import defaultdict
OUT=HERE/'local_results'

def main():
    groups=defaultdict(list)
    with (OUT/'candidates1305.csv').open(encoding='utf-8-sig') as fp:
        for r in csv.DictReader(fp):groups[int(r['image_id'])].append(r)
    def value(r):return 100*int(r['inter'])/int(r['union'])
    def describe(gains):
        return dict(n=len(gains),help=sum(x>1 for x in gains),harm=sum(x< -1 for x in gains),
                    large_win=sum(x>10 for x in gains),severe=sum(x< -10 for x in gains))
    rows=[];changed=defaultdict(list)
    for iid,g in groups.items():
        b=max((r for r in g if r['source']!='box'),key=value)
        a=max(g,key=value)
        ref=next(r for r in g if r['rule']=='1')
        pred=next(r for r in g if r['selected']=='1')
        if pred!=ref:changed[pred['source']].append(value(pred)-value(ref))
        rows.append(dict(image_id=iid,rule=value(ref),best_click_iou=value(b),best_pool_iou=value(a),
                         extra_possible_pp=value(a)-value(b),selected_iou=value(pred),selected_source=pred['source'],
                         delta_pp=value(pred)-value(ref)))
    table(OUT/'box_opportunity.csv',sorted(rows,key=lambda r:-r['extra_possible_pp']))
    save(OUT/'diagnosis.json',dict(incremental_box_opportunity=describe([r['extra_possible_pp'] for r in rows]),
                mean_extra_possible_pp=float(np.mean([r['extra_possible_pp'] for r in rows])),
                switched_to={k:describe(v) for k,v in changed.items()},note='Uses reference masks in hindsight. Not a deployable selector.'))
if __name__=='__main__':main()
