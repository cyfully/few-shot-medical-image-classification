"""Summarize paired comparisons, error transitions and fixed-rule routing."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from agent_gain import OUT,ROOT,SCALE,D,S,G,LABELS,TOOLS,read,digest,rows,save,a,np,target
from scale_report import tab,CNTOOLS
P,B=D
C=a.CN
R=OUT/'DINO与智能体增益分析.md'
check=read(OUT/'audit.json')
assert check['script']==digest(ROOT/'agent_gain.py')
for k,h in check['outputs'].items():assert digest(OUT/(k+'.csv'))==h
for k,h in check['plans'].items():assert digest(SCALE/k/'sealed_30.json')==h
for k,h in check['banks'].items():assert digest(SCALE/(k+'_bank.npz'))==h
tables={k:rows(OUT/(k+'.csv')) for k in check['outputs']}
def index(name,*keys):
    t=tables[name]
    vals={tuple(x[k] for k in keys):x for x in t}
    assert len(vals)==len(t)
    return vals
summary=index('summary','dataset','agent')
diff=index('contrasts','dataset','agent','contrast')
cat=index('classes','dataset','agent','category')
route=index('gating','dataset','agent','fraction')
tool=index('attribution','dataset','agent','tool')
one=index('individual','dataset','tool')
def val(d,k):return float(d[k])
def fmt(d,k='delta',dp=2):return f'{val(d,k):.{dp}f}'
def change(d,k='delta'):
    return f'{val(d,k):+.2f}' if abs(val(d,k))>=.005 else '0.00'
def ci(x):return f"[{fmt(x,'lo')}, {fmt(x,'hi')}]"
def pv(d,s,k='delta'):return change(diff[d,s,k])
def sc(d,s,k='hybrid'):return fmt(summary[d,s],k)
def gain(d,s,frac):return route[d,s,str(frac)]
def example(d,c,k):
    with np.load(target(d)) as f:y=f['test_labels'].ravel()
    with np.load(SCALE/f'{d}_bank.npz') as z:
        base=z['base']
        ids=[a.tool_index(a.rec[d,i,G]) for i in z['draws']]
        h=z['hybrid'][np.arange(len(base)),ids]
    fixes=(base==k)&(h==c)
    candidates=np.flatnonzero((y==c)&(fixes.sum(0)>=5))
    j=int(candidates[0])
    return dict(dataset=d,index=j,truth=a.classes[d][c],confusion=a.classes[d][k],
                corrected_pair=int(fixes[:,j].sum()),base_correct=int((base[:,j]==c).sum()),
                hybrid_correct=int((h[:,j]==c).sum()),candidates=len(candidates))
examples=[example(P,4,7),example(B,1,6)]
def main():
    save(OUT/'examples.csv',examples)
    mainrows=[]
    comparison=[]
    counts=[]
    selective=[]
    for d in D:
        for s in S:
            t=summary[d,s]
            mainrows.append([C[d],LABELS[s],fmt(t,'base'),fmt(t,'direct'),pv(d,s,'direct_minus_base'),
                             fmt(t,'hybrid'),change(t),ci(t),t['wins']+' / 15'])
            comparison.append([C[d],LABELS[s],*[pv(d,s,k) for k in
                ('random_gain','vs_random','vs_fixed','vs_all','vs_text','vs_other')]])
            counts.append([C[d],LABELS[s],*[fmt(t,k+'_per_draw',1) for k in ('corrected','spoiled','net')]])
        for s in ('35b',G,'all'):
            for q in (25,50,100):
                x=gain(d,s,q)
                selective.append([C[d],LABELS.get(s,'固定六项'),str(q)+'%',x['count'],fmt(x,'selective'),
                                  fmt(x,'random'),change(x),fmt(x,'gain_retained',1)+'%'])
    lines=[
        '# 从 DINOv2-S 到智能体辅助分类的增益分析',
        '## 核心结论',
        '在同一批训练图上，千问 35B 选择的像素特征与 DINOv2-S 融合，组织和血细胞的平衡准确率分别提升 **3.75 和 7.55 个百分点**。GPT-6.3 Astra 方案分别提升 **3.65 和 8.60 个百分点**。这两种方案在两个数据集各 15 组中都超过单用通用模型。',
        '**主要收益来自给通用模型补充像素信息。** 即使不调用大模型，直接平均全部 20 种三项组合的成绩，组织和血细胞也分别比 DINOv2-S 高 3.14 和 8.44 个百分点。相对这个同工具数量的随机期望，GPT 选择三项再增加 0.51 和 0.16 个百分点，其中血细胞差值区间跨零。组织上固定全图三项表现也很好。',
        '**现有证据支持按任务设置工具，尚不能证明每组都需要大模型看图。** 血细胞上，GPT 选择全图颜色、全图空间分布和局部纹理，15 组选择完全相同。只给类别名也得到相同组合。组织上 GPT 看图后有 14 组改变了工具，但融合 BA 相对只读类别名只提高 0.04 个百分点。',
        '## 1　从相同的通用基线出发',
        'PathMNIST 是九类组织分类，BloodMNIST 是八类血细胞分类。每类五张标注图，每个任务有 15 组互不重叠的训练图。每组用同一组标注、同一测试集、同类型的核岭分类器和相同正则系数。正文各列以平衡准确率 BA（%）计分，各类召回率等权。差值单位为百分点，在未舍入的同组成绩上计算。',
        tab(['任务','决策模型','仅 DINO','直接提取','直接减基线','融合','融合减基线','融合增益 95% 区间','胜出组数'],mainrows),
        '这里的基线使用原来冻结的 DINOv2-S，在原图和旋转 180° 的图上取特征平均。整图向量、图块均值、图块标准差的相似度权重为 45%、35%、20%。千问和 GPT 不改变编码器权重。它们根据每类一张训练图选择三项像素工具。直接提取只用像素相似度，融合方案使用 60% 通用相似度和 40% 像素相似度。每条路线独立训练核岭分类器。早期十组数据与本次十五组的标注图不同，不能跨表相减。',
        '## 2　分离像素信息与智能体选择的影响',
        '先把总增益拆为两项。第一项是随机三项的期望减去单用 DINOv2-S，衡量加入一组像素特征通常能增加多少分。第二项是模型所选三项减去这个期望，衡量选得是否比随机好。两者之和等于相对基线的提升。其他对照列各自独立，不能继续相加。',
        tab(['任务','模型','随机三项减基线','模型减随机三项','模型减固定全图三项','模型减六项全用','看图减只给类别名','本组减借用其他组'],comparison),
        '固定全图三项是全图颜色、纹理和空间分布。血细胞上，GPT 只把其中的全图纹理换成局部纹理，BA 从 87.83% 提高到 89.05%，差值 +1.22，95% 配对区间 [0.89, 1.55]。与千问 35B 相比差值为 +1.04，区间 [0.68, 1.40]。这个收益可以通过固定组合复现。六项全用达到 89.57%，代价是多计算三项。各工具的计算成本不同。',
        '每个模型每个任务只进行一次无图请求。借用方案逐一采用同任务其他 14 组的选择再取平均，用来检查本组训练图与选择是否特别匹配。无图对照的指令有轻微差别，在线调用也会波动。借用方案产生组间依赖，因此不报告它的独立组区间。',
        '## 3　纠正了哪些错误',
        '下表以每次运行平均图片数表示。改对指基线错、融合对，改错指基线对、融合错。两者相减得到净增加的正确张数。普通张数按图像等权，无法直接换算为 BA。',
        tab(['任务','融合方案','改对','改错','净增加'],counts)]
    for d in D:
        lines.extend(['### '+C[d]+'类别召回率',
           tab(['类别','仅 DINO','千问 35B 融合','GPT 融合','35B 增益','GPT 增益'],
              [[name,fmt(cat[d,G,name],'base'),fmt(cat[d,'35b',name],'hybrid'),fmt(cat[d,G,name],'hybrid'),
                      change(cat[d,'35b',name]),change(cat[d,G,name])] for name in a.classes[d]])])
    lines+=['组织上，GPT 融合将黏液误判为肿瘤基质的比例降低 5.10 个百分点。脂肪的召回率反而降低 0.41 个百分点。血细胞上，嗜酸粒细胞误判为中性粒细胞的比例降低 5.71 个百分点。比例的分母是各自真实类别的图片数。各类的变化不能直接相加求总 BA，需要先取类别平均。',
        '第 9 页的图片按同一规则选取。在指定混淆方向至少改对五次的测试图中，取测试索引最小的一张。图片只用来帮助理解错误类型，表格和结论都使用完整测试集。',
        '## 4　逐项加入特征的实验',
        '一项实验只搭配 DINOv2-S 和某一个像素工具，保持 60% 与 40% 的比例。表中的单项增益是该方案减去基线。另一项实验对模型选中的三个工具穷举六种加入顺序，每加一项都重新训练分类器，对每项的边际增益取平均，得到 Shapley 分摊值。',
        '空集合只用通用特征。任何非空集合把 40% 的像素权重在已有工具之间等分。未选中的工具当组计零，最后对 15 组取平均。每组内所有分摊值之和恰好等于融合减基线。它也受到工具重叠和权重变化的影响，不能解释为模型本身的独立贡献。']

    for d in D:
        lines.extend(['### '+C[d]+'特征增益（百分点）',
            tab(['工具','单项增益','35B 分摊','GPT 分摊','GPT 选择次数'],
                [[name,change(one[d,k]),change(tool[d,'35b',k]),change(tool[d,G,k]),
                tool[d,G,k]['draws_selected']+' / 15'] for k,name in zip(TOOLS,CNTOOLS)])])
    lines+=['GPT 的组织融合中，全图纹理与全图颜色分摊约 1.48 和 1.29 个百分点。血细胞融合中，局部纹理分摊约 3.42 个百分点，全图颜色约 3.16 个百分点。把局部纹理从血细胞方案去掉、用剩余两项均分权重，BA 平均降低约 1.03 个百分点。三项间有重复信息，因此去掉一项的影响与按顺序分摊的数值不同。',
        '## 5　按通用模型的分差选择需要补充特征的图片',
        '这是一项看过主实验结果后的探索性回放。每组先按 DINOv2-S 核岭分类器最高分减去第二高分排序。只给分差最小的部分测试图使用融合预测，其余直接使用原预测。分差规则不读取测试标签，仍需对全部训练图提取像素特征并拟合两个分类器。Agent 只选择特征，选图规则固定。分位数按整个测试批次计算，部署时需另行校准。',
        tab(['任务','方案','补充比例','补充张数','按分差 BA','随机同量 BA','分差减随机','保留全量增益'],selective),
        '随机同量使用均匀抽取相同张数时的精确期望。每张图入选概率相同，所以期望等于基线 BA 加上实际入选比例乘以全量增益。保留全量增益等于选择性融合比基线提高的分数除以全量融合比基线提高的分数。此处没有测量端到端耗时。',
        '对于两种模型，大部分收益都集中在原分类器分差较小的图片。固定六项也有类似现象，因此不能把按分差选择的收益归给大模型。对组间波动和成本敏感的场景，值得先将低分差样本作为进一步验证对象。',
        '## 6　复核与限制',
        '复核沿用此前封存的真实模型回复，不再请求在线推理。重新计算 30 组通用模型基线、全部 20 种三项组合和固定六项的逐图预测，与原始缓存完全一致。配对 t 区间只描述固定官方测试集下更换支持集的波动。项目已经多次使用这些测试图，新增分析具有探索性，未进行多重比较校正。',
        '在保留原项目数据和特征缓存的条件下，从项目根目录执行以下命令。',
        '~~~powershell\n$py = ".\\.runtime\\python\\python.exe"\n& $py .\\agent_gain.py\n& $py .\\agent_gain_report.py\n& $py .\\agent_gain_slides.py\n~~~',
        '[主结果](summary.csv) · [90 组配对记录](trials.csv) · [对照区间](contrasts.csv) · [类别变化](classes.csv) · [混淆方向](confusions.csv) · [单项实验](individual.csv) · [按工具分摊](attribution.csv) · [选择性融合](gating.csv) · [示例索引](examples.csv) · [复核记录](audit.json) · [原三模型实验](../scale/GPT6.3与千问特征决策对照.md)']
    R.write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    print(R)
if __name__=='__main__':main()
