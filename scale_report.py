"""Generate the course report and provide verified figures to the talk."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import Counter
from statistics import median
from scale_eval import P,B,OUT,TOOLS,CL,rows,read,write,ROOT,digest,verify,TRIPLETS,MODES,target,np
from five_protocol import save
from five_score import paired

SIZES=('2b','35b')
D=(P,B)
CN={P:'组织',B:'血细胞'}
CNTOOLS=['全图颜色','全图纹理','全图分布','局部颜色','局部纹理','局部分布']
folder=OUT/'2b_35b_30'
report=OUT/'千问模型与特征提取实验报告.md'
checks=read(folder/'checks.json')
assert checks['script']==digest(ROOT/'scale_eval.py')
assert checks['trials']==30
tasks=read(OUT/'design.json')['tasks']
for size in SIZES:verify(size,30)
records={(t['dataset'],t['draw'],size):read(OUT/size/(t['name']+'.json')) for t in tasks for size in SIZES}
summary={r['dataset']:r for r in rows(folder/'summary.csv')}
trials=rows(folder/'trials.csv')
pairs={(r['dataset'],r['model'],r['control']):r for r in rows(folder/'paired.csv')}
usage={(r['dataset'],r['size'],r['tool']):int(r['times']) for r in rows(folder/'usage.csv')}
extra=[]
textplans={}
acc={}
verified=0
for ds in D:
    assert checks['inputs'][ds]==digest(OUT/f'{ds}_bank.npz')
    audit=OUT/'raw_direct'/f'{ds}_2b_35b_all.json'
    check=read(audit)
    assert check['check'] and check['groups']==15 and check['script']==digest(ROOT/'scale_direct.py')
    assert check['pred_file']==digest(audit.with_suffix('.npz'))
    verified+=check['predictions']
    with np.load(target(ds)) as f:
        truth=f['test_labels'].ravel()
    w=100./(CL[ds]*np.bincount(truth)[truth])
    with np.load(OUT/f'{ds}_bank.npz') as f:
        draws=f['draws']
        for size in SIZES:
            path=OUT/'text'/size/(ds+'.json')
            assert digest(path)==read(path.parent/'sealed.json')[ds]
            textplans[ds,size]=read(path)['tools']
            idx=TRIPLETS.index(tuple(TOOLS.index(z) for z in textplans[ds,size]))
            for mode in MODES:
                m=mode+'_'+size
                preds=f[mode]
                plain=(preds[:,idx]==truth)@w
                chosen=np.stack([preds[j,TRIPLETS.index(tuple(TOOLS.index(k) for k in records[ds,i,size]['tools']))]
                                 for j,i in enumerate(draws)])
                actual=(chosen==truth)@w
                np.testing.assert_allclose(actual,[float(r[m]) for r in trials if r['dataset']==ds])
                acc[ds,m]=100*(chosen==truth).mean()
                summary[ds][m+'_text']=plain.mean()
                delta=actual-plain
                delta[np.abs(delta)<1.e-10]=0.
                pairs[ds,m,m+'_text']=paired(delta)
                extra.append(dict(dataset=ds,model=m,text_ba=plain.mean(),image_ba=actual.mean(),
                      plan='+'.join(textplans[ds,size]),**paired(delta)))
assert verified==30*(7180+3421)

def tools_cn(tools):
    return '、'.join(CNTOOLS[TOOLS.index(t)] for t in tools)
def combo(ds,size):
    return Counter(tuple(r['tools']) for (d,i,s),r in records.items() if s==size and d==ds)
def latency(size):
    return median(r['seconds'] for (d,i,s),r in records.items() if s==size)
def diff(ds,k,b):
    return float(pairs[ds,k,b]['delta'])
def pp(ds,k,b):
    x=diff(ds,k,b)
    return f'{x:+.2f}' if abs(x)>=.005 else '0.00'
def ci(ds,k,b):
    r=pairs[ds,k,b]
    return f"[{float(r['lo']):+.2f}, {float(r['hi']):+.2f}]"
def signs(ds,k,b):
    r=pairs[ds,k,b]
    return ' / '.join(str(r[i]) for i in ('wins','ties','losses'))
def fmt(ds,k):
    return f'{float(summary[ds][k]):.2f}'
def both(k):
    return ' / '.join(fmt(ds,k) for ds in D)
def effect(k,b):
    return ' / '.join(pp(ds,k,b) for ds in D)
def say(ds,k,b):
    r=pairs[ds,k,b]
    return '持平' if float(r['lo'])==float(r['hi'])==0 else '稳定提高' if float(r['lo'])>0 else '稳定降低' if float(r['hi'])<0 else '方向不确定'
def tab(header,data):
    lines=[header,['---']*len(header),*data]
    return '\n'.join('| '+' | '.join(str(x) for x in row)+' |' for row in lines)
def gaps(k,b):
    return [pp(ds,k,b) for ds in D]
def render():
    save(folder/'text_control.csv',extra)
    overview=[['只用 DINOv2-S',*[fmt(ds,'base') for ds in D],'基线']]
    for m,name in [('direct','直接提取'),('hybrid','融合 DINOv2-S')]:
        for s,k in [('2b','2B'),('35b','35B')]:
            overview.append([name+' · '+k,*[fmt(ds,m+'_'+s) for ds in D],effect(m+'_'+s,'base')])
    comparisons=[]
    for a,b,title in [('direct_35b','direct_2b','直接提取，35B 减 2B'),
                 ('hybrid_35b','hybrid_2b','融合，35B 减 2B'),
                 ('hybrid_2b','base','融合 2B 减通用基线'),
                 ('hybrid_35b','base','融合 35B 减通用基线'),
                 ('hybrid_35b','direct_35b','35B，融合减直接'),
                 ('direct_35b','direct_random','直接 35B 减随机'),
                 ('hybrid_35b','hybrid_random','融合 35B 减随机'),
                 ('direct_35b','direct_all','直接 35B 减六项全用'),
                 ('hybrid_35b','hybrid_all','融合 35B 减六项全用')]:
        for ds in D:
            comparisons.append([title,CN[ds],pp(ds,a,b),ci(ds,a,b),signs(ds,a,b)])
    controls=[]
    for k,label in [('field','固定全图三项'),('random','随机三项的期望'),('all','固定六项全用'),
                   ('2b','2B 看样图'),('35b_text','35B 只读类别名'),('35b_other','35B 借用其他组方案'),('35b','35B 看样图')]:
        controls.append([label,*[fmt(d,m+'_'+k) for m in MODES for d in D]])
    menus=[]
    for d in D:
        for s in SIZES:
            for keys,n in combo(d,s).most_common():
                menus.append([CN[d],s.upper(),tools_cn(keys),n])
    assert all(combo(d,'2b')=={TOOLS[:3]:15} for d in D)
    examples='，对'.join(CN[d]+'选'+tools_cn(records[d,30,'35b']['tools']) for d in D)
    assert all(textplans[d,s]==list(TOOLS[:3]) for d in D for s in SIZES)
    assert [sum(records[d,i,'2b']['tools']==records[d,i,'35b']['tools']
                for dd,i,s in records if dd==d and s=='2b') for d in D]==[12,13]
    contents=[
        '# 千问指导的少样本图像特征提取实验',
        '本报告面向第一次接触本实验的同学。项目比较两种千问模型，并单独检验去掉通用视觉编码器后，仅由千问选择图像处理工具能做到什么水平。下文按组织、血细胞的顺序列出成对数字。',
        '## 核心结果',
        tab(['方案','组织 BA（%）','血细胞 BA（%）','相对通用基线的变化（百分点）'],overview),
        'BA 是各类别召回率的平均值。表内差值先按组相减，最后四舍五入，因此可能与两列显示值之差相差 0.01 个百分点。',
        '**本次最稳定的收益来自特征融合。** 35B 融合方案在两个任务各 15 组中均超过单用 DINOv2-S。直接提取在血细胞上也能超过通用基线 3.23 个百分点，但在组织上低 14.80 个百分点。仅靠这套像素工具容易丢失组织分类所需的信息。',
        f"**没有观察到 35B 相对 2B 的稳定优势。** 在直接提取路线，35B 相对 2B 变化 {effect('direct_35b','direct_2b')} 个百分点。在融合路线，变化为 {effect('hybrid_35b','hybrid_2b')} 个百分点。四个差值的配对区间都跨过零。两模型在 30 组里有 25 组选择相同，真正改变特征组合的只有 3 组组织和 2 组血细胞。不能据此断定模型能力相同。",
        f"固定使用 35B 的选择后，再加入 DINOv2-S，两个任务分别变化 {effect('hybrid_35b','direct_35b')} 个百分点。把融合方案和通用模型单独使用相比，变化为 {effect('hybrid_35b','base')} 个百分点。这两个比较分别衡量保留通用特征、增加像素特征的收益。",
        "2B 在 30 组任务上都选择全图颜色、全图纹理和全图空间分布，等价于固定规则。即使这个方案分数较高，也无法据此证明模型会随样图调整特征。",
        '## 从一张样图到一次分类',
        'PathMNIST 按九类组织分类，BloodMNIST 按八类血细胞分类。两个任务分别训练，测试时直接输出所属类别。每类随机取五张带标签的训练图，称为一组支持集。一组有 45 或 40 张图。每个任务使用项目已保存的 15 组支持集，组间训练图互不重叠。官方测试集分别有 7,180 和 3,421 张图。',
        '1. 从每个类别的五张训练图中按既定顺序取第一张，拼成九宫格或两行四列。千问看这张拼图和类别名，每组只做一次决策。分类器训练时仍使用五张。测试图、预测结果和测试分数都不进入提示词。\n2. 千问从六个工具中选三个，程序按名称调用。全图缩小到 64 × 64。局部工具从原图的 25 个候选窗口里选择深紫色信号最强的 64 × 64 区域。这个定位规则固定，可能受到染色伪影干扰。\n3. 直接路线只计算三个工具的图像相似度，等权平均。融合路线再按 60% 通用特征、40% 像素特征合并相似度。两条路线共享同一次决策，全部图片都按同一方案提取，不做初筛。\n4. 每个特征块先归一化，减去本组训练均值，再归一化。由本组训练样本的相似度矩阵 K 和独热标签 Y 解出核岭分类器的权重 W = (K + 0.30 I)⁻¹ Y。测试图和训练图的相似度乘以 W，得分最高的类别即为预测结果。',
        f'例如第 30 号支持集里，35B 对{examples}。可以打开[组织决策原文](35b/pathmnist_30.json)和[血细胞决策原文](35b/bloodmnist_30.json)，核对图片编号、提示词和工具名。',
        tab(['信息','全图 / 局部工具','每个视野的维数','计算内容'],[
            ['颜色','color / crop_color',528,'亮度和红绿、蓝绿色差的联合分布'],
            ['纹理','texture / crop_texture',480,'多尺度局部二值模式和对比度'],
            ['空间分布','layout / crop_layout',768,'不同大小区域的颜色均值和离散程度']]),
        '通用编码器为冻结的 DINOv2-S。原图和旋转 180 度后的特征取平均，整图向量、图块均值和图块标准差的相似度权重分别为 45%、35%、20%。专用医学模型不参与这两条路线。千问负责制定工具组合，实际特征向量由程序计算。本次没有训练千问，也没有直接读取千问的视觉隐藏向量。训练的是每组自己的核岭分类器。',
        '## 区分特征本身与智能体选择的贡献',
        tab(['方案','直接·组织','直接·血细胞','融合·组织','融合·血细胞'],controls),
        '**同样只选三项，结果因任务而异。** 35B 融合在组织上比随机三项平均高 0.61 个百分点，在血细胞上低 0.89 个百分点。固定使用六项在血细胞达到 89.57%，比 35B 融合高 1.56 个百分点，且 15 组全部更高。如果分类准确率优先，现有证据支持在血细胞上保留全部六项。若只能用三项，全图三项是容易复现的起点。',
        '随机三项的期望由全部 20 种组合逐一分类后取平均得到。六项全用是额外的固定方案，计算量更大。借用其他组方案是在同一数据集内，把其余 14 组的选择分别用于当前组，再平均它们的分数。它保留模型的工具偏好，用来检查是否必须为眼前这组图片单独选择。',
        f"35B 看图选择相对同数据集借用方案，直接路线变化 {effect('direct_35b','direct_35b_other')} 个百分点，融合路线变化 {effect('hybrid_35b','hybrid_35b_other')} 个百分点。这是探索性检查，借用产生组间依赖，未计算独立组置信区间。",
        f"移除拼图后，两种模型在两个数据集都选择全图三项。35B 看图相对只看类别名的差值为直接 {effect('direct_35b','direct_35b_text')}、融合 {effect('hybrid_35b','hybrid_35b_text')} 个百分点。无图指令每个模型每个任务只运行一次，复用到 15 组。提示词也有轻微变化，这个检查只能作为辅助证据。",
        tab(['任务','模型','实际选出的工具组合','组数'],menus),
        '## 逐组配对与统计解释',
        '平衡准确率 BA 是每个类别召回率的算术平均。比如组织有九类，就把每类识别正确的比例加起来除以九。下表先在同一组训练样本上相减，再对 15 个差值计算均值和双侧 95% 配对 t 区间。单位为百分点，胜、平、负是前一方案相对后一方案的组数。',
        tab(['对比','任务','平均差','95% 区间','胜 / 平 / 负'],comparisons),
        '所有组共享官方测试集，区间只反映更换训练样本的波动。项目先前已多次评估这批测试图。这里没有进行多重比较校正，也不能用这些结果推断新医院、新染色分布上的效果。',
        '## 具体模型与复现实验',
        'Agent 由千问和预先实现的特征工具组成。两种模型使用相同的中文指令和工具排列次序，固定温度 0、种子 2026、图像 token 上限 512，禁用显式推理，输出限制为三个互不重复的名称。全图三项也排在菜单最前面，结果可能受到选项顺序影响。本实验没有比较开放式推理或由模型自行编写提取代码的表现。',
        tab(['运行项','本地文件名','带图决策次数','每组耗时中位数'],[[s.upper(),records[P,30,s]['model']+'.gguf',30,f'{latency(s):.2f} 秒'] for s in SIZES]),
        '两者使用各自匹配的视觉模块。2B 来自 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF)，35B 来自本机桌面 qwen 目录。两者代际、架构、训练版本和视觉模块均可能不同，35B-A3B 也有稀疏激活的设计。实验证据适用于这两个具体模型与固定提示词，不能把差异全归因于参数量。耗时只计本机单次请求，不含加载和批量特征计算。',
        f'按照已保存的支持集与模型回复，从原始 RGB 独立执行直接路线，核对了 {verified:,} 个逐图预测，全部匹配。数量包含模型和训练组的重复测试，不能视为独立图像数。融合路线的纯通用基线和六项全用基线也分别与旧项目逐图结果一致。',
        '在项目根目录用 PowerShell 执行下列命令。需要原有数据、支持集、DINOv2-S 特征、像素缓存与模型文件。实验程序会复用已保存的决策。单独运行第三行的直接提取示例只需要对应计划、原图与训练索引，不需要 DINOv2-S 权重或特征。',
        '~~~powershell\n$py = ".\\.runtime\\python\\python.exe"\n& $py .\\scale_plan.py prepare\n& $py .\\scale_direct.py --dataset pathmnist --draw 30 --sizes 35b\n& $py .\\scale_plan.py 2b\n& $py .\\scale_plan.py 35b\n& $py .\\scale_eval.py --build --sizes 2b 35b\n& $py .\\scale_direct.py --check\n& $py .\\scale_text.py\n& $py .\\scale_report.py\n& $py .\\scale_slides.py\n~~~',
        '本机未配置 OpenAI API 凭据，本次没有在线模型成绩。已预留单独的可选命令 \u0060scale_plan.py astra\u0060 和 \u0060scale_eval.py --sizes 2b 35b astra\u0060。第一条会通过在线 API 提交训练拼图和类别名，可能产生费用。需要有权使用对应模型的账户及允许外发的样图。',
        '[实验设计](design.json) · [分组明细](2b_35b_30/trials.csv) · [配对区间](2b_35b_30/paired.csv) · [工具频次](2b_35b_30/usage.csv) · [无图对照](2b_35b_30/text_control.csv) · [完整复核目录](raw_direct/)'
    ]
    report.write_text('\n\n'.join(contents)+'\n',encoding='utf8')
    print(report)
if __name__=='__main__':render()
