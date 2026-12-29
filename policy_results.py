"""Shared tables for the learned-policy report, slides and reproducibility checks."""
import policy_train as pt
from policy_train import OUT,METHODS,ACTIONS,DATASETS,get_rows,read
from pathlib import Path
P,B=DATASETS
CN={P:'组织',B:'血液'}
SC=[(d,c*k) for d,c in pt.ap.CLASSES.items() for k in (5,10,20)]
def fresh(name):
    return [r for r in get_rows(name+'.csv') if r['group']=='fresh' and r['split']=='test']+get_rows('extension_'+name+'.csv')
stats={(r['dataset'],int(r['budget']),r['method']):r for r in fresh('summary')}
contrasts={(r['dataset'],int(r['budget']),r['reference']):r for r in fresh('paired')}
def acc(d,n,m=3):
    return float(stats[d,n,METHODS[m]]['acc'])
def dif(d,n,m=1):
    return float(contrasts[d,n,METHODS[m]]['delta'])
def interval(d,n,m=1):
    r=contrasts[d,n,METHODS[m]]
    return f"[{float(r['low']):+.3f}, {float(r['high']):+.3f}]"
def summary():
    return [['目标标签','随机抽图','固定规则','随机切换','学习策略','学习 − 规则']]+[
        [f'{CN[d]}  {n}',*[f'{acc(d,n,j):.2f}%' for j in range(4)],f'{dif(d,n):+.2f}'] for d,n in SC]
def compare():
    return [['目标标签','学习 − 随机','学习 − 规则','对规则 95% 区间','胜 / 平 / 负']]+[
        [f'{CN[d]}  {n}',f'{dif(d,n,0):+.2f}',f'{dif(d,n):+.2f}',interval(d,n),
         ' / '.join(contrasts[d,n,'Rule'][k] for k in ('wins','ties','losses'))] for d,n in SC]
def action_table(d):
    return [['累计标注','综合规则','外观覆盖','分类难例','梯度多样性']]+[
        [f"{r['start']} → {r['end']}",*[r[a] for a in ACTIONS]] for r in get_rows('extension_actions.csv') if r['dataset']==d]
def scheduled():
    return [['目标标签','固定顺序','学习策略','差值','95% 区间']]+[
        [f"{CN[r['dataset']]}  {r['budget']}",f"{float(r['schedule']):.2f}%",f"{acc(r['dataset'],int(r['budget'])):.2f}%",
        f"{float(r['delta']):+.3f}",f"[{float(r['low']):+.3f}, {float(r['high']):+.3f}]"] for r in get_rows('scheduled_contrasts.csv')]
def md(table):
    lines=['| '+' | '.join(str(x) for x in r)+' |' for r in table]
    lines.insert(1,'|'+'---|'*len(table[0]))
    return '\n'.join(lines)
def export():
    pt.save_rows('combined_80.csv',[dict(dataset=d,budget=n,analysis='primary' if n in (40,45) else 'follow-up',
        **{m:acc(d,n,i) for i,m in enumerate(METHODS)},delta_vs_rule=dif(d,n),ci_vs_rule=interval(d,n),delta_vs_random=dif(d,n,0),
        delta_vs_uniform_switch=dif(d,n,2)) for d,n in SC])
if __name__=='__main__':
    export()
    print(md(summary()));print(md(scheduled()))
