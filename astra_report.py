"""Audit the three matched model runs, including the independent raw RGB replay."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import Counter
from statistics import median
import numpy as np
from scale_plan import P,B,TOOLS,read,write,digest,ROOT,OUT,HOSTED,BANK
from scale_eval import TRIPLETS,verify
from scale_report import D,CN,tools_cn,tab,folder as old_folder
from five_protocol import rows,save,target
from five_score import paired
from scale_codex import SIZE as GPT
S=('2b','35b',GPT)
M=('direct','hybrid')
TITLE={'2b':'千问 2B','35b':'千问 35B',GPT:'GPT-6.3 Astra'}
MODE={'direct':'直接提取','hybrid':'融合'}
folder=OUT/('_'.join(S)+'_30')
report=OUT/'GPT6.3与千问特征决策对照.md'
scores={d['dataset']:d for d in rows(folder/'summary.csv')}
pairs={(x['dataset'],x['model'],x['control']):x for x in rows(folder/'paired.csv')}
trials=rows(folder/'trials.csv')
checks=read(folder/'checks.json')
tasks=read(OUT/'design.json')['tasks']
assert len(tasks)==len(trials)==checks['trials']==30
assert checks['script']==digest(ROOT/'scale_eval.py') and checks['plans_verified']
for s in S:verify(s,30)
for a,b in zip(rows(old_folder/'trials.csv'),trials,strict=True):
    for k in a:
        if a[k]!=b[k]:assert abs(float(a[k])-float(b[k]))<1.e-8
assert all(digest(BANK/(t['name']+'.png'))==t['image_hash'] for t in tasks)
rec={(t['dataset'],t['draw'],s):read(OUT/s/(t['name']+'.json')) for t in tasks for s in S}
assert all(r['model']==HOSTED and r['transport']=='codex exec' and r['tool_calls']==0
           for (d,i,s),r in rec.items() if s==GPT)
def counts(d,s=GPT):
    return Counter(tuple(e['tools']) for (ds,i,size),e in rec.items() if ds==d and size==s)
def timing(s=GPT):
    return median(v['seconds'] for (ds,i,z),v in rec.items() if z==s)
def f(d,key):
    return f'{float(scores[d][key]):.2f}'
def model(m,s=GPT):return m+'_'+s
def cmp(m,t):
    return (model(m),t if t=='base' else model(m,t))
def delta(d,m,t):
    return float(pairs[d,*cmp(m,t)]['delta'])
def pp(d,m,t):
    v=delta(d,m,t)
    return '0.00' if abs(v)<.005 else f'{v:+.2f}'
def effect(m,t):return ' / '.join(pp(d,m,t) for d in D)
def ci(d,m,t):
    e=pairs[d,*cmp(m,t)]
    return f"[{float(e['lo']):+.2f}, {float(e['hi']):+.2f}]"
def signs(d,m,t):
    p=pairs[d,*cmp(m,t)]
    return ' / '.join(str(p[k]) for k in ('wins','ties','losses'))
def match(d,s):
    return sum(v['tools']==rec[d,i,s]['tools'] for (ds,i,k),v in rec.items() if ds==d and k==GPT)
def tool_index(rec):
    return TRIPLETS.index(tuple(TOOLS.index(k) for k in rec['tools']))
def both(key):
    return ' / '.join(f(d,key) for d in D)
def values(s):
    return [f(d,model(m,s)) for m in M for d in D]
def difftext(d,m,t):
    x=delta(d,m,t)
    return ('提高' if x>0 else '降低')+f' {abs(x):.2f} 个百分点' if abs(x)>.005 else '持平'

audit=0
text={}
plain=[]
acc={}
perclass=[]
classes={P:['脂肪','背景','碎屑','淋巴细胞','黏液','平滑肌','正常黏膜','肿瘤基质','肿瘤上皮'],
         B:['嗜碱粒细胞','嗜酸粒细胞','幼红细胞','未成熟粒细胞','淋巴细胞','单核细胞','中性粒细胞','血小板']}
for ds in D:
    with np.load(target(ds)) as fdata:y=fdata['test_labels'].ravel().astype(int)
    file=OUT/'raw_direct'/f'{ds}_astra_cli_all.json'
    meta=read(file)
    assert meta['check'] and meta['groups']==15 and meta['sizes']==[GPT]
    assert meta['script']==digest(ROOT/'scale_direct.py') and meta['pred_file']==digest(file.with_suffix('.npz'))
    audit+=meta['predictions']
    with np.load(file.with_suffix('.npz')) as replay:
        raw=replay['pred']
        order=replay['draws']
    def evaluate(k,a):
        per=np.stack([(a[:,y==j]==j).mean(1)*100. for j in range(len(classes[ds]))])
        acc[ds,k]=float((a==y).mean()*100.)
        for j,v in enumerate(per):
            perclass.append(dict(dataset=ds,method=k,label=j,category=classes[ds][j],n=int((y==j).sum()),
                                 recall=v.mean(),worst=v.min(),zero=int((v==0.).sum())))
        return per.mean(0)
    bank=OUT/f'{ds}_bank.npz'
    assert digest(bank)==checks['inputs'][ds]
    with np.load(bank) as z:
        assert np.array_equal(z['draws'],order)
        batch=[v for v in trials if v['dataset']==ds]
        assert [int(v['draw']) for v in batch]==order.tolist()
        np.testing.assert_allclose(evaluate('base',z['base']),[float(v['base']) for v in batch])
        for s in S:
            path=OUT/'text'/s/(ds+'.json')
            assert digest(path)==read(path.parent/'sealed.json')[ds]
            text[ds,s]=read(path)
            assert text[ds,s]['prompt']==text[ds,'2b']['prompt']
            if s==GPT:assert text[ds,s]['model']==HOSTED and text[ds,s]['tool_calls']==0
        for m in M:
            arr=z[m]
            evaluate(model(m,'all'),arr[:,-1])
            for s in S:
                k=model(m,s)
                picks=[tool_index(rec[ds,i,s]) for i in order]
                a=arr[np.arange(len(order)),picks]
                if k==model('direct'):np.testing.assert_array_equal(raw,a)
                actual=evaluate(k,a)
                np.testing.assert_allclose(actual,[float(v[k]) for v in batch],atol=1.e-8)
                noimage=tool_index(text[ds,s])
                text_ba=evaluate(k+'_text',arr[:,noimage])
                diff=actual-text_ba
                diff[np.abs(diff)<1.e-10]=0.
                scores[ds][k+'_text']=text_ba.mean()
                pairs[ds,k,k+'_text']=paired(diff)
                plain.append(dict(dataset=ds,method=k,text_tools='+'.join(text[ds,s]['tools']),
                                   same=sum(i==noimage for i in picks),image_ba=actual.mean(),
                                   text_ba=text_ba.mean(),**paired(diff)))
assert audit==15*(7180+3421)
def changed(ds):
    return 15-counts(ds)[tuple(text[ds,GPT]['tools'])]
def stable(m,s):
    return [float(pairs[d,*cmp(m,s)]['lo'])>0 for d in D]
def cls(ds,m,j):
    return next(t for t in perclass if t['dataset']==ds and t['method']==m and t['label']==j)
def conclusion(m='hybrid'):
    return '，'.join(CN[d]+difftext(d,m,'35b') for d in D)
def rawrow(k):
    x=cls(P,k,6)
    return [f"{x['recall']:.2f}%",f"{x['worst']:.2f}%",str(x['zero'])+' / 15']
def export():
    save(folder/'text_control.csv',plain)
    save(folder/'class_recall.csv',perclass)
    choices=[dict(dataset=d,size=s,combination='+'.join(c),frequency=n) for d in D for s in S
             for c,n in counts(d,s).most_common()]
    save(folder/'combinations.csv',choices)
    write(folder/'audit.json',dict(script=digest(__file__),total_groups=30,gpt_raw_replay=audit,
             unchanged_qwen_trials=True,all_main_scores_checked=True,
             all_30_grids_matched=True,verified_all_plans=True,
             cli_versions=sorted(set(v['cli_version'] for (d,i,k),v in rec.items() if k==GPT)),
             text_only_mismatches={d:changed(d) for d in D},plan_seals={
               k:digest(OUT/k/'sealed_30.json') for k in S}))
    print('Independent predictions matched:',audit)
    for d in D:
        print(d,'image vs text',changed(d),'changed',counts(d),'text',text[d,GPT]['answer'])
        for m in M:
            print(m,f(d,model(m)),[(s,pp(d,m,s),ci(d,m,s)) for s in ('35b','2b','base','random','all')])
    print('Normal mucosa',rawrow(model('hybrid')))

def gain():
    return ' / '.join(format(float(pairs[d,model('hybrid'),model('direct')]['delta']),'+.2f') for d in D)

def report_md():
    export()
    core=[['单用 DINOv2-S','—','—',f(P,'base'),f(B,'base')]]
    core.extend([[TITLE[s],*values(s)] for s in S])
    controls=[[name,*values(k)] for k,name in [('field','固定全图三项'),('random','随机三项的期望'),('all','固定全部六项'),
        (GPT+'_text','GPT 只看类别名'),(GPT+'_other','GPT 借用其他组选择'),(GPT,'GPT 看本组样图')]]
    comps=[]
    for m in M:
        for s,title in [('2b','千问 2B'),('35b','千问 35B'),('base','DINOv2-S'),
                        ('random','随机三项'),('all','全部六项'),(GPT+'_text','GPT 只看类别名')]:
            for d in D:
                comps.append([MODE[m],CN[d],title,pp(d,m,s),ci(d,m,s),signs(d,m,s)])
    heads=['决策方案','直接·组织','直接·血细胞','融合·组织','融合·血细胞']
    selections=[[CN[d],TITLE[s],tools_cn(k),str(n)] for d in D for s in S for k,n in counts(d,s).most_common()]
    recall=[[name,*rawrow(k)] for k,name in [('base','仅通用模型'),(model('direct'),'GPT 直接提取'),
             (model('hybrid','35b'),'千问 35B 融合'),(model('hybrid'),'GPT 融合'),('hybrid_all','六项全用并融合')]]
    major=[]
    for ds in D:
        ch=[(cls(ds,model('hybrid'),j)['recall']-cls(ds,model('hybrid','35b'),j)['recall'],name)
            for j,name in enumerate(classes[ds])]
        major.append(f"{CN[ds]}中，GPT 融合相对千问 35B 融合，召回率变化最大的是{max(ch,key=lambda t:abs(t[0]))[1]}（{max(ch,key=lambda t:abs(t[0]))[0]:+.2f} 个百分点）。")
    lines=[
        '# GPT-6.3 Astra 与两种千问模型的少样本分类对照',
        '本轮补充真实在线模型推理。三种模型看相同的训练拼图、读相同的用户提示词，分别从六种工具中选三种。每种模型的同一次选择进入两条路线。所有结果按组织、血细胞的顺序给出。',
        '## 主要结果',
        '**血细胞上，GPT 融合在 15 组中均超过千问 35B 融合，平均高 1.04 个百分点，95% 配对区间为 [0.68, 1.40]。** 但在无图对照里，仅凭类别名也选中了同样的三项工具，固定执行即可复现这一成绩。组织上两者的融合差值为 −0.10 个百分点，区间为 [−0.59, 0.39]，未显示明确优势。',
        tab(heads,core),
        '表中为平衡准确率 BA（%），即各类别召回率的平均值。每列对 15 次训练抽样取平均。单用 DINOv2-S 仅作为通用基线。差值先在同一组相减，再求平均，展示时保留两位小数。',
        f"**模型换成 GPT 后的变化**　对比千问 35B，直接提取时{conclusion('direct')}。融合时{conclusion()}。对比千问 2B，直接提取和融合的变化分别为 {effect('direct','2b')} 和 {effect('hybrid','2b')} 个百分点。",
        f"**保留通用视觉特征的价值**　相同的 GPT 决策下，从直接提取变为融合，组织和血细胞分别变化 {gain()} 个百分点。GPT 融合与单用 DINOv2-S 相比，分别变化 {effect('hybrid','base')} 个百分点。后者包含像素特征本身的作用。",
        '## 真实调用与训练路径',
        '以 BloodMNIST 第 30 号支持集为例。模型看到八类血细胞各一张训练图及对应名称。两种千问都选择全图颜色、全图纹理和全图空间分布。GPT 返回 color,layout,crop_texture，把全图纹理改为局部纹理。这一组用于说明执行过程，结论使用所有 30 组。[GPT 原始回复](astra_cli/bloodmnist_30.json) · [千问 35B 原始回复](35b/bloodmnist_30.json) · [千问 2B 原始回复](2b/bloodmnist_30.json)',
        '1. 组织为 PathMNIST 九分类，血细胞为 BloodMNIST 八分类。每类标注五张，同一任务 15 组训练图互不重叠。每组每类按固定顺序取第一张给 Agent 看，分类器用全部 45 或 40 张训练图。\n2. 两个视野分别是压缩后的全图与深紫色信号最强的局部 64 × 64 窗口。每个视野提供颜色直方图、邻域纹理和空间分布统计。模型只决定三个工具的名称，数值向量由同一段程序计算。\n3. 直接提取只平均三组特征的相似度，全程不依赖 DINOv2-S。融合路线将像素相似度与冻结的 DINOv2-S 相似度按 40% 和 60% 合并。两条路线都只用本组训练样本拟合核岭分类器，正则系数 0.30。\n4. 同一方案应用到全部测试图。官方测试集有 7,180 张组织图和 3,421 张血细胞图。在线模型未收到测试图、测试标签、其他模型的输出或评分。',
        '## 固定规则、随机组合与看图决策',
        tab(heads,controls),
        f"固定使用全部六项特征时计算量更大。与它相比，GPT 融合在组织与血细胞上的变化为 {effect('hybrid','all')} 个百分点。与同样只选三项的随机期望相比，变化为 {effect('hybrid','random')} 个百分点。随机期望通过穷举 20 种组合后取均值得到。",
        *[f"{CN[d]}只给类别名时，GPT 选择{tools_cn(text[d,GPT]['tools'])}。给出样图后有 {changed(d)}/15 组改变选择，直接提取与融合的 BA 分别变化 {pp(d,'direct',GPT+'_text')}、{pp(d,'hybrid',GPT+'_text')} 个百分点。" for d in D],
        f"借用其他组选择的对照将同一数据集其余 14 组的决策逐一应用到本组再取均值。相对这项对照，GPT 使用本组样图后，融合变化为 {effect('hybrid',GPT+'_other')} 个百分点。借用导致组间依赖，故只作描述。无图指令每个任务只调用一次，指令开头也有变化。在线生成存在波动，不能把每次决策变化都归因于图像。",
        tab(['任务','模型','三项工具','组数'],selections),
        '## 每个类别与正常黏膜',
        tab(['方案','正常黏膜平均召回率','最低召回率','零召回组数'],recall),
        ''.join(major)+'类别差异仅用于解释误差，详见[全类别数据](2b_35b_astra_cli_30/class_recall.csv)。',
        '## 差值及不确定性',
        '每行都是 GPT 减去参照方法，差值和双侧 95% 配对 t 区间的单位为百分点。胜平负比较每一组的 BA。区间只反映在固定测试集上更换训练图的波动，未作多重比较校正。测试集在前期项目中已使用，结果属于探索性证据。',
        tab(['路线','任务','参照','平均差','95% 区间','胜 / 平 / 负'],comps),
        '## 可核查的范围',
        f"在线模型指定为 gpt-6.3-astra，通过 {rec[P,30,GPT]['cli_version']} 的现有 ChatGPT 登录逐组调用。共 30 次看图、2 次仅类别名。每组启动独立的临时只读会话，禁用网页搜索，无外部工具调用。自行记录的名称是 CLI 请求的模型标识。没有把当前对话中的回答当成实验结果。",
        f"带图调用时长中位数为 GPT {timing():.1f} 秒，千问 2B {timing('2b'):.1f} 秒，千问 35B {timing('35b'):.1f} 秒。GPT 包含 CLI 启动、服务端推理与网络，千问计本地服务单次请求。计时仅描述本机使用体验。",
        '本地模型为 Qwen3-VL-2B-Instruct 和桌面 Qwen4-35B-A3B-Uncensored 的 Q4_K_M 版本。千问采用固定温度和受限输出语法。在线调用使用 Codex 的系统指令和默认推理设置，输出由本地程序严格校验。三种模型的代际、运行环境和解码条件有差异，只能比较这些配置下的最终表现。工具仅限预先实现的像素统计量，未评估直接读取 GPT 视觉隐藏层或开放式生成特征代码。',
        f"已核对 30 张训练拼图的哈希和训练索引，复算三种模型两条路线的逐组 BA，复核千问原始分数未改变。对 GPT 直接路线，从原图独立重跑得到 {audit:,} 个逐图预测，与评估缓存完全一致。该数量包含跨训练组重复测试。",
        '## 复现',
        '在项目根目录执行。默认复用已保存的 GPT 决策。缺少决策文件时，第一条脚本会通过已登录的 Codex 提交相应训练拼图和提示词，消耗账号额度。只复算成绩可从第二条脚本开始。依赖已有数据、训练划分、预测缓存和本地 Python 环境。',
        '~~~powershell\n$py = ".\\.runtime\\python\\python.exe"\n& $py .\\scale_codex.py --text\n& $py .\\scale_eval.py --sizes 2b 35b astra_cli\n& $py .\\scale_direct.py --sizes astra_cli --check\n& $py .\\astra_report.py\n& $py .\\astra_slides.py\n~~~',
        '[三模型明细](2b_35b_astra_cli_30/trials.csv) · [配对统计](2b_35b_astra_cli_30/paired.csv) · [无图对照](2b_35b_astra_cli_30/text_control.csv) · [工具组合](2b_35b_astra_cli_30/combinations.csv) · [复核记录](2b_35b_astra_cli_30/audit.json) · [原千问实验](千问模型与特征提取实验报告.md)'
    ]
    report.write_text('\n\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':report_md()
