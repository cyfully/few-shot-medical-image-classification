"""All published tables derive from the paired predictions and the labelled sources."""
from five_protocol import *
from five_literature import LARGE,FEWM,FEW,SP,KAN,PROTO
NAMES=dict(hog_svm='HOG + SVM',lbp_svm='LBP + SVM',glcm_svm='GLCM + SVM',joint_svm='三种手工特征 + SVM',scratch_cnn='从零训练 CNN',resnet18_probe='ResNet18 仅训练分类头',resnet18_tune='ResNet18 微调末段',general_ridge='通用特征 + 岭分类器',special_ridge='专科特征 + 岭分类器',fusion_ridge='融合特征 + 岭分类器',general_proto='通用特征 + 原型',special_proto='专科特征 + 原型',fusion_proto='融合特征 + 原型',uniform='六模型固定等权',agent='智能体自适应加权')
KEYS=['joint_svm',*DEEP,'general_ridge','special_ridge','fusion_ridge','uniform','agent']
SC=[(d,k) for d in (P,B) for k in (5,10,20)]
def lookup(name):
    p=OUT/(name+'.csv')
    return rows(p) if p.exists() else []
S={(r['dataset'],int(r['shot']),r['method']):r for r in lookup('summary')}
T={(r['dataset'],int(r['shot']),r['model'],r['control']):r for r in lookup('paired')}
F=lookup('cnn_curve')
def metric(d,k,m='agent',field='ba'):return float(S[d,k,m][field])
def val(d,k,m='agent',field='ba'):return f'{metric(d,k,m,field):.2f}'
def diff(d,k,b='uniform',a='agent'):return float(T[d,k,a,b]['delta'])
def dv(d,k,b='uniform',a='agent'):return f'{diff(d,k,b,a):+.2f}'
def ci(d,k,b='uniform',a='agent'):
    r=T[d,k,a,b]
    return f"[{float(r['lo']):+.2f}, {float(r['hi']):+.2f}]"
def wins(d,k,b='uniform',a='agent'):
    return ' / '.join(T[d,k,a,b][s] for s in ('wins','ties','losses'))
def avg_curve(d,k,e,field):
    r=[float(z[field]) for z in F if z['dataset']==d and int(z['shot'])==k and int(z['epoch'])==e]
    assert len(r)==10
    return np.mean(r)
def curve(d,field):return [avg_curve(d,5,e,field) for e in (1,10,30,60)]
def matrix(methods=KEYS,field='ba'):
    return [['方法']+[f'{CN[d]} {k}' for d,k in SC]]+[[NAMES[m]]+[val(d,k,m,field) for d,k in SC] for m in methods]
def ci_table():
    return [['任务 · 每类','自适应','固定等权','配对差','95% 配对区间','胜 / 平 / 负']]+[[CN[d]+' '+str(k),val(d,k),val(d,k,'uniform'),dv(d,k),ci(d,k),wins(d,k)] for d,k in SC]
def few_table():
    return [['方法']+[f'{CN[d]} {k}' for d,k in SC]]+[[m]+[f'{FEW[d,k][i]:.1f}' for d,k in SC] for i,m in enumerate(FEWM)]+[['本组智能体']+[val(d,k) for d,k in SC]]
def std_table():
    return [['常规训练研究','组织 ACC','血液 ACC']]+[[m,f'{p:.2f}',f'{b:.2f}'] for m,t,p,b,*_ in LARGE]+[['本组每类 20 张',val(P,20,'agent','acc'),val(B,20,'agent','acc')]]
def fmt(t):
    st=['| '+' | '.join(str(x) for x in r)+' |' for r in t]
    st.insert(1,'|'+'---|'*len(t[0]))
    return '\n'.join(st)
def small(d,i):
    r=next(r for r in rows(OUT/(d+'_decisions.csv')) if r['seed']==str(i) and r['shot']=='5')
    return [float(r[m]) for m in EXPERTS]
def between(d,k):
    m=max(EXPERTS,key=lambda m:metric(d,k,m))
    return m,diff(d,k,m)
def evidence():
    return [['任务','相对融合岭','相对等权','最佳固定单模型','相对最佳单模型']]+[
        [f'{CN[d]} {k}',dv(d,k,'fusion_ridge'),dv(d,k),NAMES[between(d,k)[0]],f'{between(d,k)[1]:+.2f}'] for d,k in SC]

def swaps():
    v={(r['dataset'],int(r['shot'])):r for r in lookup('swap_summary')}
    return [['借用其他批次权重']+[f"{float(v[t]['other']):.2f}" for t in SC],
            ['本批减借用（点）']+[f"{float(v[t]['delta']):+.2f}" for t in SC]]
