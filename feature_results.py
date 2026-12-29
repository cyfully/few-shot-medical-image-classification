"""Tables used in the talk and report. Never mix overall and class-averaged accuracy."""
from pathlib import Path
import csv
F=Path('results/feature_study')
P,B='pathmnist','bloodmnist'
scenarios=[(d,n) for d,k in [(P,9),(B,8)] for n in (5*k,10*k,20*k)]
def read_file(p):
    with p.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
rows={(r['dataset'],int(r['budget']),r['feature'],r['policy']):r for r in read_file(F/'summary.csv')}
def val(d,n,feat='Fusion',policy='Random',metric='acc'):
    return float(rows[d,n,feat,policy][metric])
def pct(x):return f'{x:.2f}%'
def fixed(d,n):return val(d,n,'Fusion','Balanced','ba')
def gap(d,n):return val(d,n)-val(d,n,'DINOv2-S')
def feat_table():
    return [['特征与标注方式','组织 45 张','血液 40 张']]+[[name]+[pct(val(d,n,feat,pol)) for d,n in [(P,45),(B,40)]] for name,feat,pol in [('通用模型＋随机','DINOv2-S','Random'),('专科模型＋随机','Specialist','Random'),('融合特征＋随机','Fusion','Random'),('融合特征＋主动','Fusion','Active agent')]]
def feature_budgets():
    return [['任务与标签','通用＋随机','专科＋随机','融合＋随机','融合＋主动','主动增益']]+[[('组织  ' if d==P else '血液  ')+str(n),*[pct(val(d,n,feat)) for feat in ['DINOv2-S','Specialist','Fusion']],pct(val(d,n,policy='Active agent')),f"{val(d,n,policy='Active agent')-val(d,n):+.2f}"] for d,n in scenarios]
guard_summary=[r for r in read_file(Path('results/coverage_guard/summary.csv')) if r['group']=='additional']
guard_rates=[r for r in read_file(Path('results/coverage_guard/coverage_summary.csv')) if r['group']=='additional']
def guard_table():
    return [['选图方式','漏任一类','准确率']]+[[name,f"{r['missing_any']} / 1,000",pct(float(a['acc']))] for name,r,a in zip(('纯随机','随机＋补选','主动选图'),guard_rates,guard_summary)]
SPARSE='https://arxiv.org/pdf/2508.06429#page=14'
TRIPLE='https://arxiv.org/abs/1703.02291'
PROTO='https://arxiv.org/abs/1703.05175'
# Single source for all published few-shot scores: SPARSE preprint, appendix p. 14.
literature={'TripleGAN':[67.6,79.2,80.1,86.2,89.0,91.7],'SPARSE':[75.1,83.5,89.4,86.8,89.5,92.5],'SPARSE 集成':[77.8,87.3,90.9,88.7,90.7,93.9]}
proto={(r['dataset'],int(r['budget'])):float(r['ba']) for r in read_file(F/'prototype_summary.csv')}
few={**literature,'本组仅用类别中心':[proto[d,n] for d,n in scenarios],'本组中心＋近邻':[fixed(d,n) for d,n in scenarios]}
def few_table():
    return [['每类标注张数','组织 5','组织 10','组织 20','血液 5','血液 10','血液 20']]+[[m]+[f'{x:.2f}' for x in v] for m,v in few.items()]
def short_table():
    return [['每类 5 张','组织 BA','血液 BA']]+[[m,pct(v[0]),pct(v[3])] for m,v in few.items() if m!='SPARSE']
def export():
    with (F/'few_shot_ba.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        a=csv.writer(fp)
        a.writerow(['method','source','path_5','path_10','path_20','blood_5','blood_10','blood_20'])
        for m,v in few.items():a.writerow([m,SPARSE if m in literature else 'Local balanced evaluation, no acquisition',*v])
if __name__=='__main__':export()
