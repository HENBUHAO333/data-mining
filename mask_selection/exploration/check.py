"""CPU replay of Tables 2 and 3 plus checks of additional Section 4 records."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def read(name):
    return json.loads((RESULTS / (name + '.json')).read_text(encoding='utf-8'))


def rows(name):
    with (RESULTS / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(test, label):
    if not test:
        raise ValueError(label)


def score(pairs):
    intersections, unions = zip(*pairs)
    check(all(0 <= i <= u and u > 0 for i, u in zip(intersections, unions)), 'invalid count')
    return 100 * sum(intersections) / sum(unions)


def show(label, values, expected):
    check(len(values) == len(expected) and all(abs(x-y) < .005001 for x,y in zip(values,expected)),
          f'{label} mismatch {values} vs {expected}')
    print(f'{label:32}', ' '.join(f'{v:.2f}' for v in values))


def search():
    groups = defaultdict(dict)
    for r in rows('search'):
        k = int(r['k'])
        bucket = groups[r['strategy'], r['policy'], k]
        iid = int(r['image_id'])
        check(0 <= int(r['index']) < k and iid not in bucket, 'prefix or duplicate')
        bucket[iid] = int(r['intersection']), int(r['union'])
    base = groups['sample','greedy',1]
    check(len(groups) == 14 and len(base) == 300 and base == groups['exclude','greedy',1]
          and all(x.keys()==base.keys() for x in groups.values()), 'unmatched search samples')
    print('Table 2   greedy, self-score K=2/4/8, joint ranker K=2/4/8')
    for strategy, reference in [('sample',[68.27,69.50,69.13,70.50,69.51,69.56,70.63]),
                                ('exclude',[68.27,56.91,55.34,55.43,66.03,62.57,62.54])]:
        values = [score(base.values())]
        original = read(strategy + '_prefixes')['by_k']
        for p in ['self_score','pairwise']:
            for k in [2,4,8]:
                v = score(groups[strategy,p,k].values())
                check(abs(v - 100*original[str(k)][p]['ciou']) < 1e-7, 'prefix score')
                values.append(v)
        show(strategy,values,reference)
    return set(base)


def recovery():
    records = rows('boxes')
    centers = {x['image_id']:x for x in rows('centers')}
    check(len(records)==len(centers)==len({r['image_id'] for r in records})==91,'box count')
    print('Table 3   cIoU, gains, losses, severe losses')
    scores = []
    for policy, expected in [('keep',[82.77,0,0,0]),('always',[69.25,10,23,18]),
                             ('inside',[76.96,9,11,7]),('geo_B',[81.67,1,4,3]),
                             ('rank_B',[80.58,3,4,4]),('mask_B',[82.97,5,3,1])]:
        pairs, delta = [], []
        for r in records:
            inside = centers[r['image_id']]['first_center_inside_current']=='True'
            use = {'keep':False,'always':True,'inside':inside}.get(policy,r.get(policy)=='1')
            a,b = [(int(r[k+'_inter']),int(r[k+'_union'])) for k in 'AB']
            pairs.append(b if use else a)
            delta.append(100*(b[0]/b[1]-a[0]/a[1]) if use else 0.)
        scores.append(score(pairs))
        show(policy,[scores[-1],sum(d>1 for d in delta),sum(d < -1 for d in delta),
                     sum(d < -10 for d in delta)], expected)
    show('Both masks minus keep (pp)',[scores[-1]-scores[0]],[.19])


def pool():
    candidates = {(r['image_id'],r['index']):(int(r['inter']),int(r['union']))
                  for r in rows('candidates1305')}
    d = rows('decisions400')
    ids = {int(r['image_id']) for r in d}
    check(len(candidates)==1305 and len(ids)==len(d)==400, 'pool size')
    def picks(name):
        return [candidates[r['image_id'],r[name+'_index']] for r in d]
    ref = picks('rule')
    show('Rule, clicks, clicks + boxes',[score(picks(k)) for k in ['rule','click','multi']],
         [76.25,76.57,75.44])
    show('Severe losses vs rule',[sum(i/u-a/b < -.10 for (i,u),(a,b) in zip(picks(k),ref))
                                   for k in ['click','multi']],[1,9])
    return ids


def diagnostics():
    restart = read('restart40')['rows']
    show('Continue, restart',[score(r[k] for r in restart) for k in ['refine','restart']],[77.98,65.01])
    check(len(restart)==40 and sum(r['valid']['restart'] for r in restart)==20, 'restart counts')
    positive = read('restart10')['rows']
    show('Positive pilot: continue, reset',
         [score((r['scores'][k]['intersection'],r['scores'][k]['union']) for r in positive)
          for k in ['refine','restart']], [71.67,64.53])
    stop = read('stopping')['splits']['exploratory_300']['methods']
    show('Stop rule, continue',[100*stop[k]['ciou'] for k in ['rule','second']],[68.27,70.17])
    show('Budget gate: dev, replay',[100*read(k)['methods']['learned_gate']['ciou']
                                    for k in ['budget_dev','budget300']], [76.50,69.02])
    risk = read('risk')['results']
    check([risk[k]['risk_aware_selective']['actions']['ASK_HUMAN']
           for k in ['dev50','exploratory300']]==[41,234], 'deferrals')
    show('Frozen 12: greedy, rule, ridge',[read('frozen12')['image_level_policy_metrics'][k]['cIoU_pct']
         for k in ['greedy_k1','first_valid_unique','frozen_decision_agent']],[75.406,80.285,80.266])
    show('Rule, mask ridge, pairwise',[r['metrics']['cIoU_pct']
         for r in read('mask_aware')['dev_policies']],[75.97,75.17,75.18])
    jobs = rows('heads')
    check(len(jobs)==12 and sum(r['threshold']=='KEEP' for r in jobs)==8, 'head counts')
    for name,v in [('linear_huber',75.26),('mlp_huber',75.26),('mlp_risk',75.26),('mlp_pairwise',75.63)]:
        runs = [r for r in jobs if r['method']==name]
        check(sorted(int(r['seed']) for r in runs)==[17,29,43],name)
        show(name,[mean(float(r['dev_ciou']) for r in runs)],[v])


if __name__ == '__main__':
    early = search()
    recovery()
    earlier_training = pool()
    diagnostics()
    final = json.loads((ROOT.parent/'split.json').read_text())['rows']
    holdout = {r[0] for r in final if r[3]=='eval'}
    check(len(holdout)==500 and holdout.isdisjoint(early|earlier_training),'evaluation overlap')
    print('Section 4 checks passed.')
