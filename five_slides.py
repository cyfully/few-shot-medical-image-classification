"""19-slide classroom deck. All tables and plots use the locked scores."""
from routing_layout import *
import five_tables as ft
from five_tables import CN,EXPERTS,HEADS,DEEP,HAND,KEYS,NAMES,metric,val,diff,dv,ci,matrix,curve,small,FEW,LARGE,SP,KAN,PROTO
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from five_copy import build_copy

OUT=ROOT/'docs/five'
ASSETS=OUT/'assets'
deck=Presentation()
deck.slide_width=inch(W);deck.slide_height=inch(H)
notes=['']*19;title=[];LINK=[]
DARK='10283B';BLUE='406389';GOLD='F7C970'
TIMES=[20,40,45,40,45,45,50,55,60,60,45,60,35]
def add(label,h,source='',dark=False):
    title.append(h)
    return slide(deck,notes,label,h,source,dark=dark)
def tag(s,value,x,y,w=4,col=SEA):
    txt(s,value,x,y,w,.34,14,col,True)
def cap(s,t,x,y,w=4):
    txt(s,t,x,y,w,.37,13,DIM)
def tip(s,t,size=17):
    rule(s,.62,6.05,12.04)
    txt(s,t,.63,6.13,12.1,.56,size,SEA,True)
def im(d,j):
    return ASSETS/f'{d}_128_test_{ATLAS[d][j][0]}.png'
def labelimg(s,d,j,x,y,k,fs=13):
    pic(s,im(d,j),x,y,k)
    txt(s,ATLAS[d][j][1],x-.31,y+k+.05,k+.62,.37,fs,INK,True,'c')
def line(s,x,y,u,v,color,width=2):
    e=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,inch(x),inch(y),inch(u),inch(v))
    e.line.color.rgb=C(color); e.line.width=Pt(width)
    return e
def pair(s,x,y,numval,label,part):
    num(s,numval,x,y,3,.7,31,SEA)
    txt(s,label,x+2.13,y,3.4,.65,16,INK,True)
    txt(s,part,x,y+.78,5.78,.69,15,DIM)
def marker(s,x,y,n,h,a):
    num(s,n,x,y,.57,.51,19,SEA)
    txt(s,h,x+.65,y,5.37,.5,18,INK,True)
    txt(s,a,x+.65,y+.57,5.25,.84,15,DIM)
def url(s,label,link,x,y,w):
    a=txt(s,label,x,y,w,.42,13,SEA,True)
    a.click_action.hyperlink.address=link
def plot(s,d,X,Y):
    tag(s,'组织  ·  45 张' if d==P else '血细胞  ·  40 张', X,Y,3)
    x0=X+.52;y0=Y+.74;w=4.4;hh=2.54
    for tick in (0,25,50,75,100):
        y=y0+hh*(1-tick/100)
        num(s,str(tick),X-.02,y-.15,.41,.3,11.7,DIM,'r',False)
        rule(s,x0,y,w+.13,GREY)
    for j,tick in enumerate([1,10,30,60]):
        x=x0+w*(tick-1)/59
        num(s,str(tick),x-.25,y0+hh+.06,.5,.34,12,DIM,'c',False)
    for key,c in [('train',SEA),('test',AMBER)]:
        series=curve(d,key)
        pts=[(x0+w*(epoch-1)/59,y0+hh*(1-v/100)) for epoch,v in zip([1,10,30,60],series)]
        for a,b in zip(pts,pts[1:]):line(s,*a,*b,c,2.6)
        for x,y in pts:dot(s,x,y,.11,c)
        num(s,f'{series[-1]:.1f}',x+.09,y-.18,.74,.37,14,c)
    gap=curve(d,'gap')[-1]
    txt(s,f'第 60 轮训练与测试相差 {gap:.1f} 个百分点',X+.03,Y+3.83,5.68,.43,15,INK,True)
def asset(s,key,x,y,k):
    pic(s,ASSETS/'five'/(key+'.png'),x,y,k)
def cover():
    s=add('','少样本医学图像分类与智能体决策',dark=True)
    rule(s,.77,.74,.53,CYAN,.055)
    txt(s,'模式识别课程项目    /    计算机视觉',1.45,.54,7.2,.42,15,CYAN,True)
    txt(s,'少样本医学图像分类',.7,1.52,8.19,.94,40,WHITE,True)
    txt(s,'与智能体决策',.7,2.49,7.87,.95,40,WHITE,True)
    txt(s,'从手工特征到预训练模型，分离特征与决策的贡献',.75,3.86,8.35,.58,17,SOFT)
    rule(s,.78,5.29,7.24,'416175')
    for i,(name,part) in enumerate([('成员 A','智能体开发'),('成员 B','对照实验'),('成员 C','数据与方案'),('成员 D','分析与撰写')]):
        x=.77+1.88*i
        txt(s,name,x,5.6,1.66,.5,18,WHITE,True)
        txt(s,part,x,6.16,1.66,.37,13,SOFT)
    for row,(d,order) in enumerate([(P,[6,8]),(B,[5,3])]):
        for col,j in enumerate(order):pic(s,im(d,j),9.01+1.57*col,1.86+1.57*row,1.49)
    txt(s,'PathMNIST   /   BloodMNIST',8.64,5.13,3.81,.42,14,CYAN,True,'c',True)
def problems():
    s=add('研究问题    /    PROBLEM','每类只有 5 张标注，模型仍需区分相似的图像','图像来自 MedMNIST+ 官方测试集。示例只用于说明外观差异，训练时不可见。')
    for x,d,h,items,b in [(.67,P,'结直肠组织  ·  9 类',[6,4,7,8],'45 张标注    /    7,180 张测试图'),(6.87,B,'外周血细胞  ·  8 类',[3,5,6,1],'40 张标注    /    3,421 张测试图')]:
        tag(s,h,x,1.68)
        for j,i in enumerate(items):labelimg(s,d,i,x+1.415*j,2.28,1.23,12.5)
        txt(s,b,x,4.29,5.8,.6,19,INK,True)
        txt(s,'九类组织分别预测，不需要判断图像来源。' if d==P else '例如，前两张细胞图的形态和颜色都很接近。',x,5.05,5.9,.49,14.5,DIM)
    tip(s,'我们分别检验图像特征、少样本分类器和智能体自主决策的贡献。')
    s=add('实验设计    /    PROTOCOL','五组方法使用完全相同的标注图片','两个数据集  ×  三档预算  ×  十个起点。主指标 BA 将每个类别的召回率等权平均。')
    rows=[['对照组','用哪些信息做判断','检验的作用'],['01    传统方法','HOG、LBP、GLCM + SVM','人工设计的纹理能分多准'],['02    从零训练','三层卷积网络，随机初始化','少样本下的过拟合'],['03    迁移学习','ResNet18 只训练头 / 微调末段','微调卷积层的收益'],['04    冻结基础模型','通用、专科或融合特征 + 自训分类器','预训练表征的作用'],['05    自适应智能体','根据内部验证结果分配分类器权重','自主决策的额外贡献']]
    grid(s,.65,1.65,[2.95,5.35,3.73],.56,rows,(5,),15.5)
    txt(s,'每类 5、10、20 张   ×   10 次配对抽样',.68,5.28,6.2,.5,18,INK,True)
    txt(s,'共 60 套标注集，15 种具体配置',7.25,5.28,5.25,.5,17,SEA,True,'r')
    tip(s,'每组只使用当次标注训练。智能体不借用另一任务的标签，也不查看额外未标注图像。',16)
def hand():
    s=add('传统模式识别    /    HANDCRAFTED','手工特征把形状和纹理转成数值','BloodMNIST 训练图 2561。三幅特征图为实际计算结果。右表为每类 5 张时的平均 BA（%）。')
    for i,(key,name,desc) in enumerate([('original','单核细胞','原始 RGB 图'),('hog','HOG','边缘方向'),('lbp','LBP','局部纹理'),('glcm','GLCM','灰度共现')]):
        x=.65+i*1.48;asset(s,key,x,2.04,1.31)
        txt(s,name,x-.03,3.48,1.37,.39,15,INK,True,'c')
        txt(s,desc,x-.13,3.94,1.58,.37,13,DIM,False,'c')
    tag(s,'同一张图的三种描述',.65,1.51)
    txt(s,'合并后共 1,976 维，标准化参数只从标注图估计。',.65,4.78,6.15,.42,14.3,INK)
    txt(s,'四种输入均使用相同的 RBF 核支持向量机。',.65,5.25,6,.41,14.3,INK)
    grid(s,6.97,1.79,[2.93,1.38,1.38],.68,[['输入特征','组织','血液']]+[[k,val(P,5,m),val(B,5,m)] for k,m in zip(['HOG','LBP','GLCM','三种拼接'],HAND)],(4,),16)
    tip(s,copy['hand_tip'],16)
def deep():
    s=add('从零训练    /    GENERALIZATION','从零训练的 CNN 在训练和测试之间出现差距','横轴为训练轮数，纵轴为普通准确率 ACC（%）。每类 5 张，10 次均值。固定训练至 60 轮，测试曲线只作事后分析。')
    for j,(t,c) in enumerate([('训练集',SEA),('测试集',AMBER)]):
        x=9.75+j*1.48;rule(s,x,1.68,.36,c,.055);txt(s,t,x+.45,1.47,.95,.4,13,c,True)
    plot(s,P,.73,1.48);plot(s,B,6.92,1.48)
    tip(s,copy['cnn_tip'],16)
    s=add('迁移学习    /    RESNET18','每类 5 张时，微调 ResNet18 未提高平均成绩','ImageNet 预训练，输入 128 × 128。两组共享分类头初值并训练 15 轮，冻结批归一化的运行统计。')
    tag(s,'灰色表示冻结，绿色表示更新参数',.65,1.62,6)
    for j,(label,flag) in enumerate([('仅训练头',False),('微调末段',True)]):
        y=2.34+1.01*j
        txt(s,label,.65,y,1.4,.63,16,INK,True)
        for k,(l,w,x) in enumerate([('前 3 组残差层',2.04,2.02),('第 4 组',1.32,4.18),('分类头',1.22,5.62)]):
            on=k==2 or (k==1 and flag)
            box(s,x,y,w,.66,SEA if on else GREY)
            txt(s,l,x,y,w,.65,14,WHITE if on else INK,True,'c')
    txt(s,'两组各用同一批图片训练，差别在于能否更新末段特征。',.66,4.41,6.5,.68,14.4,DIM)
    tag(s,'每类 5 张时的 BA（%）',7.38,1.62,5)
    grid(s,7.36,2.25,[2.44,1.42,1.42],.68,[['训练范围','组织','血液'],['仅分类头',val(P,5,DEEP[1]),val(B,5,DEEP[1])],['末段 + 头',val(P,5,DEEP[2]),val(B,5,DEEP[2])],['差值（点）',dv(P,5,DEEP[1],DEEP[2]),dv(B,5,DEEP[1],DEEP[2])]],(3,),15)
    tip(s,copy['res_tip'],16)
def encoders():
    s=add('冻结基础模型    /    FEATURES','相同分类器换用医学专科特征，提升超过 12 个点','每类 5 张，表中为 BA（%）。冻结模型不更新权重，特征取全图表示、局部图块均值和标准差。')
    for row,(d,k,n,desc) in enumerate([(P,6,'Phikon-v2','组织病理图像'),(B,5,'DinoBloom-S','血液与骨髓细胞图像')]):
        y=1.85+row*1.82
        pic(s,im(d,k),.7,y,1.42)
        txt(s,n,2.45,y+.05,3.86,.46,21,INK,True)
        txt(s,desc+'预训练',2.45,y+.57,4.24,.41,14.5,DIM)
        txt(s,'配合通用视觉模型 DINOv2-S',2.45,y+1.01,4,.38,14.3,SEA,True)
    tag(s,'相同标注  ·  相同岭分类器',6.84,1.57,5)
    grid(s,6.83,2.09,[2.71,1.54,1.54],.66,[['冻结特征','组织','血液']]+[[name,val(P,5,m),val(B,5,m)] for name,m in zip(['通用','专科','通用 + 专科'],EXPERTS[:3])],(3,),16)
    txt(s,'融合相似度由通用特征贡献 25%，专科特征贡献 75%。',6.84,4.96,5.91,.55,13.6,DIM)
    tip(s,copy['feat_tip'],16)
    s=add('自训分类器    /    FEW-SHOT HEADS','每批标注都重新训练六个候选分类器','每张图片输出 9 个组织分数或 8 个血液分数。模型只从当前标注集学习类别，不使用额外未标注样本。')
    tag(s,'三种图像表示',.68,1.65)
    for j,t in enumerate(['通用特征','专科特征','融合特征']):
        box(s,.68,2.23+j*.95,2.22,.69,FAINT)
        txt(s,t,.68,2.23+j*.95,2.22,.69,17,INK,True,'c')
    txt(s,'×',3.13,3.12,.53,.73,32,SEA,True,'c')
    tag(s,'两种分类方式',3.96,1.65)
    for j,(h,t) in enumerate([('岭分类器','学习从图像特征到类别的权重，\n用正则化限制过度拟合。'),('类别原型','计算每类标注图的平均特征，\n比较新图与各类别中心的相似度。')]):
        y=2.1+j*1.72
        txt(s,h,3.96,y,4.56,.5,18,INK,True)
        txt(s,t,3.96,y+.46,4.68,1.02,15.1,DIM)
    txt(s,'=',8.24,3.09,.5,.7,29,SEA,True,'c')
    tag(s,'六份分类意见',9.02,1.65,3.4)
    for k in range(3):
        for j in range(2):
            x=9.02+j*1.79;y=2.23+k*.95
            box(s,x,y,1.66,.69,MINT if j==0 else FAINT)
            txt(s,['通用','专科','融合'][k]+['岭','原型'][j],x,y,1.66,.69,14.5,SEA if j==0 else INK,True,'c')
    tip(s,'分类器负责给各类别打分。智能体决定这一次应该给哪几份意见更高的权重。',16.5)
def agent():
    s=add('智能体决策    /    AGENT','智能体用标注集内的预测错误调整权重','组织任务，每类 5 张。右侧为起点 0、1 的真实学习权重，按列求和约为 100%。权重在预测测试集前固定。')
    for j,(h,t) in enumerate([('观察  ·  轮流留出一张','每类用 4 张训练、1 张检验，轮换 5 次。\n每张图都由没见过它的分类器打分。'),('反馈  ·  检查对真实类别的把握','如果某个组合经常自信地分错，损失就会变大。\n智能体据此降低不可靠分类意见的权重。'),('执行  ·  按新权重合并六份分数','用全部标注重新训练六个分类器。\n同一批训练图对应一套权重。')]):
        marker(s,.67,1.63+1.46*j,str(j+1).zfill(2),h,t)
    t=[['候选模型','起点 0','起点 1']]+[[l,*[f'{100*small(P,seed)[i]:.1f}%' for seed in (0,1)]] for i,l in enumerate(['通用岭','专科岭','融合岭','通用原型','专科原型','融合原型'])]
    grid(s,7.08,1.77,[2.26,1.66,1.66],.54,t,(2,3),15)
    tip(s,'只换一批组织标注图，专科岭分类器的权重就从 26.0% 变为 93.1%。效果需要用测试集单独验证。',15.8)
    s=add('智能体消融    /    ABLATION','智能体调权在六档预算中均优于固定等权','BA 差值以百分点计。每次用相同的标注图和测试图配对，95% t 区间只反映更换抽样起点时的波动。')
    grid(s,.64,1.61,[2.04,1.63,1.72,1.55,2.68,2.41],.523,ft.ci_table(),(1,4),15.3)
    txt(s,'固定等权给每个候选 1/6 的权重。配对差为自适应减固定等权，胜平负按十个起点统计。',.66,5.45,12,.4,14,DIM)
    tip(s,copy['agent_tip'],16)
def results():
    s=add('综合结果    /    EVIDENCE','专科岭分类器单独使用时也有竞争力','各列为每类标注张数，表内是 10 次平均 BA（%）。完整 15 种配置、标准差、普通准确率与 Macro-F1 见配套结果表。')
    grid(s,.63,1.54,[3.68]+[1.395]*6,.417,matrix(),(6,9),14.1)
    tip(s,copy['all_tip'],16)
    s=add('论文对照    /    BENCHMARKS','少样本方法和常规训练结果分开比较','左表引用 SPARSE 附录的每类平均结果。右表用 ACC，文献训练协议不同。完整数字、表号和链接见备查 D、E、F。')
    tag(s,'少样本  ·  每类 5 张，按类平均（%）',.67,1.65,6.1)
    a=[['方法','组织','血液']]+[[n,f'{FEW[P,5][i]:.1f}',f'{FEW[B,5][i]:.1f}'] for i,n in [(6,'TripleGAN'),(0,'SPARSE'),(1,'SPARSE 集成')]]+[['本组智能体',val(P,5),val(B,5)]]
    grid(s,.67,2.2,[2.96,1.36,1.36],.55,a,(4,),15.1)
    txt(s,'SPARSE 还用剩余训练图和验证集。\n本组依赖外部预训练，只用当前标注拟合。',.68,5.11,5.87,.78,14.3,DIM)
    tag(s,'常规训练  ·  普通准确率 ACC（%）',6.94,1.65,5.97)
    t=ft.std_table()
    grid(s,6.94,2.2,[2.94,1.38,1.38],.55,[t[0],t[2],t[5],t[-1]],(3,),14.6)
    txt(s,'参照论文按常规训练方案报告成绩。\n本组每类 20 张，共 180 / 160 张。\n训练资源不同，不能据此认定达到 SOTA。',6.96,4.63,5.75,1.16,14.2,DIM)
    tip(s,copy['paper_tip'],16)
def conclusion():
    s=add('结论    /    TAKEAWAYS','专科特征提升最大，智能体改善了等权集成','模式识别课程项目     /     计算机视觉',True)
    for i,(q,a) in enumerate(zip(['预训练特征','自训分类器','智能体决策'],copy['conclude'])):
        y=1.72+1.11*i
        num(s,f'0{i+1}',.68,y,.64,.57,19,CYAN)
        txt(s,q,1.43,y,2.21,.57,19,WHITE,True)
        txt(s,a,3.78,y-.12,8.97,.89,16.4,SOFT)
        rule(s,.67,y+.83,11.93,'34546A')
    txt(s,'问答备查    /    5 分钟',.67,5.19,7,.46,15,CYAN,True)
    for j,h in enumerate(['数据与预算','训练参数','模型消融','少样本论文','常规论文','可比性边界']):
        x=.67+2.016*j
        box(s,x,5.88,1.85,.69,'1B4155')
        LINK.append(txt(s,chr(65+j)+'  '+h,x,5.88,1.85,.69,13.3,WHITE,True,'c'))

def extra():
    s=add('备查 A    /    DATA','同一个起点的标注图在不同方法间完全一致','官方测试集 7,180 张组织图、3,421 张血液图。图示为各类样例。每类 5 张从本次抽取的 20 张中取前 5 张。')
    for row,(d,n,ex) in enumerate([(P,9,'训练标签共 45 / 90 / 180 张'),(B,8,'训练标签共 40 / 80 / 160 张')]):
        y=1.55+row*2.25
        tag(s,('PathMNIST    ·    '+ex) if row==0 else ('BloodMNIST    ·    '+ex),.66,y,9)
        for j in range(n):
            labelimg(s,d,j,.73+1.33*j,y+.51,1.035,11.6)
    tip(s,'已知完整训练标签仅用于模拟按类抽样。分类器和智能体只接收抽中的图片及其标签。',16.2)
    s=add('备查 B    /    TRAINING','从零训练、迁移学习与少样本决策的训练范围','CPU 版 PyTorch 2.7.1。训练轮数预先固定。CNN 的测试曲线不用于早停。手工特征为灰度输入，网络保留彩色信息。')
    rows=[['模型','训练内容','主要设定'],['手工特征 + SVM','标准化和支持向量机','64 × 64 灰度，RBF 核，C = 10'],['从零训练 CNN','全部卷积层与分类头','24 / 48 / 96 通道，AdamW，60 轮'],['ResNet18 仅训练头','新建线性分类层','ImageNet 初始化，学习率 0.003，15 轮'],['ResNet18 微调','第 4 组残差层与分类头','末段学习率 0.0001，分类头 0.003'],['两类少样本分类器','带正则的线性读出与类别中心','岭系数 0.3，原型采用余弦相似度'],['自适应智能体','六个非负且总和为 1 的权重','五折预测，交叉熵 + L2，投影梯度 120 步']]
    grid(s,.64,1.73,[3.03,4.08,4.92],.565,rows,(6,),14.5)
    tip(s,'智能体优化的是当前任务的组合权重。整批测试期间保持固定，无需在测试图上继续学习。',15.8)
    s=add('备查 C    /    EXPERTS','固定分类器，换用其他批次的权重','最后两行是追加诊断。分别试用同一任务和预算下其余 9 批的权重，再对 BA 求平均。借用权重有额外信息成本。')
    grid(s,.66,1.59,[3.76]+[1.37]*6,.392,matrix(HEADS)+ft.swaps(),(8,10),13.9)
    tip(s,copy['best_tip'],16)
    s=add('备查 D    /    FEW-SHOT','同一篇少样本论文报告的八行结果','SPARSE 附录第 14 页。前两行是论文方法，其余六行由论文作者复测。本组为独立抽样，预训练和未标注数据使用不同。')
    grid(s,.65,1.57,[3.16]+[1.477]*6,.423,ft.few_table(),(2,9),14.1)
    url(s,'查看 SPARSE 附录 ↗',SP,.67,6.14,3.06)
    txt(s,'每列为一个任务和每类标注数，分数以百分数表示。',3.86,6.13,8.5,.46,15,DIM)
    s=add('备查 E    /    STANDARD PROTOCOLS','五篇常规训练论文仅作为性能参照','图像分辨率、训练标签量与预训练不同。MO-MAE 未给出相同的少样本上限，单独标注为“未报告相同配额”。')
    rows=[['系统','论文训练条件','组织 ACC','血液 ACC','出处']]+[[m,a,f'{p:.2f}',f'{b:.2f}',t+' ↗'] for (m,t,p,b,*_),a in zip(LARGE,['常规训练划分','常规训练划分','训练集微调，验证集选模','未报告相同配额','官方划分，输入 224 像素'])]+[['本组智能体','每类 20 张',val(P,20,'agent','acc'),val(B,20,'agent','acc'),'本地实测']]
    tb=grid(s,.65,1.67,[2.63,3.92,1.91,1.91,1.65],.566,rows,(6,),14.4)
    for i,r in enumerate(LARGE,1):tb.cell(i,4).text_frame.paragraphs[0].runs[0].hyperlink.address=r[4]
    tip(s,'MedMamba 与 MedViTV2 列出的训练集分别有 89,996 张组织图和 11,959 张血细胞图。',16)
    s=add('备查 F    /    LIMITATIONS','同为 5-shot，类别数量与辅助数据也要对齐','其他研究会从未见类别中抽取少数类别做任务。每类张数相同，预测空间和任务难度也可能不同。')
    rows=[['研究','血液分类范围','训练与评价差异'],['SPARSE','8 类','剩余训练图作为未标注数据，验证集选模'],['特征图筛选原型法','3 类任务','按类别划分元训练和元测试，按任务评估'],['KAML','3 类新类别','从未见类别构造任务，评价少样本适应'],['本组','8 类','固定官方测试集，预训练模型冻结，标注内五折']]
    grid(s,.64,1.62,[3.15,2.47,6.42],.625,rows,(4,),14.5)
    for i,(t,u) in enumerate([('SPARSE ↗',SP),('原型方法图 5 ↗',PROTO),('KAML 表 1 ↗',KAN)]):url(s,t,u,.67+3.14*i,4.92,2.94)
    tip(s,'只有十次起点，而且沿用了前期见过的测试集。类别极少或成像环境改变时，调权可能失效。',15.4)
    for i,a in enumerate(LINK):a.click_action.target_slide=deck.slides[13+i]
def tm(n):return f'{n//60:02d}:{n%60:02d}'
def main():
    global copy
    copy=build_copy()
    cover();problems();hand();deep();encoders();agent();results();conclusion();extra()
    assert len(deck.slides)==len(title)==len(copy['talk'])==19 and sum(TIMES)==600
    out=['# 少样本医学图像分类与智能体决策 · 逐页讲稿','正文 13 页共 10 分钟，第 13 页底部可以跳转到 6 张备查页。每人至少回答一问，留出 1 分钟追问。']
    for i,(s,t,h) in enumerate(zip(deck.slides,copy['talk'],title,strict=True)):
        if i==13:out.extend(['## 5 分钟问答分工',copy['questions']])
        window=f'{tm(sum(TIMES[:i]))}–{tm(sum(TIMES[:i+1]))}' if i<13 else '备查'
        s.notes_slide.notes_text_frame.text=window+'\n'+t
        out.extend([f'## {i+1:02d}　{h}　{window}',t])
    deck.core_properties.title=title[0]
    deck.core_properties.author='模式识别课程项目'
    (OUT/'talk.md').write_text('\n\n'.join(out)+'\n',encoding='utf8')
    deck.save(OUT/'slides.pptx')
    print('slides',len(title),'seconds',sum(TIMES),'spoken length',sum(map(len,copy['talk'][:13])))
if __name__=='__main__':main()

