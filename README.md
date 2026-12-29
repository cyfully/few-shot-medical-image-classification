# 少样本医学图像分类与智能体决策

在 PathMNIST 和 BloodMNIST 上对比五组方法，覆盖手工特征与 SVM、从零训练 CNN、ResNet18 迁移与微调、冻结基础模型与自训分类器、智能体自适应分类。每类 5、10、20 张标注各做 10 次配对抽样，共完成 900 组评估。

系统用冻结的视觉编码器提取特征，按当前标签训练六个分类器，再让一个任务级智能体根据五折预测拟合组合权重。每个任务只使用当次标注，不需要额外一批训练策略的标签。旧版的主动选图、正常黏膜补选与跨任务 Q 网络是另外的实验，不计入本版任何一行。

## 项目材料

[课堂汇报 PDF](docs/five/slides.pdf) · [逐页讲稿与问答](docs/five/talk.md) · [中文实验报告](docs/five/report.pdf) · [英文论文](paper/five.pdf) · [LaTeX 源文件](paper/five.tex)

汇报共 19 页，前 13 页主讲 10 分钟，后 6 页用于 5 分钟问答。公开版省略成员真实姓名，提供 [PPT 生成脚本](five_slides.py) 和 [中文报告生成脚本](five_guide.py)。

## 主结果与边界

以下为每类 5 张时的平均平衡准确率 BA。每个类别的召回率权重相同，表中模型共享同一批标注。差值采用未取整数据计算。普通准确率 ACC 与 BA 分列。

| 对照 | 组织 9 类 | 血液 8 类 |
|---|---:|---:|
| HOG、LBP、GLCM 拼接 + SVM | 47.09% | 45.51% |
| 从零训练 CNN | 47.23% | 63.71% |
| ResNet18 只训练分类头 | 71.59% | 59.46% |
| ResNet18 微调第 4 组残差层和分类头 | 69.03% | 58.54% |
| 通用模型 + 岭分类器 | 81.41% | 79.99% |
| 专科模型 + 岭分类器 | 93.89% | 92.58% |
| 融合特征 + 岭分类器 | 93.82% | 92.33% |
| 固定六个分类器等权 | 93.29% | 90.97% |
| 智能体自动调权 | 93.95% | 92.05% |

**特征贡献。** 只换特征，专科比通用分别提高 12.48 和 12.59 个百分点。单用专科特征已经具有竞争力。

**决策贡献。** 每类 5 张时，自动调权相比相同六个分类器等权平均提高 0.66 和 1.08 个点。与固定融合岭相比为 +0.12 和 −0.28 个点，区间都包含零。和单用专科岭相比为 +0.06 和 −0.53 个点。追加诊断固定本批分类器、换用同预算的其他九批权重，分别计算表现后求平均。本批权重相对借用权重仅相差 +0.02 和 −0.14 个点。尚未证明每批重新决策有稳定优势。

**方法定位。** 智能体在任务级别接收内部验证反馈，优化非负且总和为 1 的六个权重，再执行最终分类。它使用受约束的堆叠集成，未使用大语言模型或强化学习。与按张选图的旧版相比，任务假设改变为已具备按类标注的小样本集合。五折时每折只用当折训练部分计算特征均值和拟合分类器。测试图片不参与权重更新。

**论文比较。** [少样本论文数据](results/five/few_shot_references.csv)来自同一篇 [SPARSE 附录](https://arxiv.org/pdf/2508.06429#page=14)，含作者复测的其他六个方法。对方还使用未标注图和验证集，本组使用外部预训练。另列[五篇常规协议论文](results/five/standard_references.csv)的 ACC，均不作为相同少样本预算的排名。每类 20 张时本组 ACC 为 96.70% 和 96.93%，距表内最高值约 1.00 和 1.92 个点。此前项目已使用相同测试集，尚未完成独立外部验证，不能宣称达到当前 SOTA。

## 结果与复核

- [实验设计](results/five/design.json) · [15 种配置完整汇总](results/five/summary.csv) · [900 组逐次结果](results/five/trials.csv) · [配对差和区间](results/five/paired.csv) · [每类召回与混淆计数](results/five/recall.csv)
- [CNN 训练和测试曲线](results/five/cnn_curve.csv) · [权重均值](results/five/mean_weights.csv) · [组织决策](results/five/pathmnist_decisions.csv) · [血液决策](results/five/bloodmnist_decisions.csv) · [交换权重诊断](results/five/swap_summary.csv) · [复核记录](results/five/verification.json)
公开仓库提供逐次评分、支持集索引、权重和统计表，保留原始审计记录。仓库不包含原始数据、预训练权重、特征缓存、逐图预测矩阵或内部验证分数矩阵。训练和评分脚本会在本地重新生成这些矩阵。[封存记录](results/five/sealed.json)同时列出公开文件和原实验生成文件的校验值。

在仓库根目录使用 Python 3.10 或更高版本即可运行离线检查，不需要安装第三方库。脚本从 900 行逐次记录复算汇总表、108 个配对区间和交换权重结果。重新核验逐图预测需要完整复现实验。

~~~powershell
python check_five_public.py
~~~

复核时将组织 CNN 的种子 4、每类 5 张这一组的重复运行结果统一到 6 个 CPU 线程。更正后该行 BA 为 47.23%，其余 89 个配置汇总均未改变。

## 重新训练

复现环境为 Windows x64 和 Python 3.12。两套原图来自 [MedMNIST+](https://zenodo.org/records/10519652)。特征缓存保留了公共预训练模型提取的向量。完整运行会更新原有文件，建议用单独克隆的工作目录复现。不同数值库或硬件可能产生小幅差异。先按以下命令准备项目环境。

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup-experiments.ps1 -Path128
$py = '.\.runtime\python\python.exe'
& $py -m pip install scikit-image==0.25.2 filelock fsspec jinja2 networkx
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
curl.exe --fail --location --retry 2 https://download.pytorch.org/models/resnet18-f37072fd.pth --output .runtime/resnet18-f37072fd.pth
& $py -X utf8 sota_features.py --dataset pathmnist --native-size 128 --encoder dinov2 --batch-size 32 --pool-size 4096
& $py -X utf8 sota_features.py --dataset pathmnist --native-size 128 --encoder phikon --batch-size 24 --pool-size 4096
& $py -X utf8 sota_features.py --dataset bloodmnist --native-size 128 --encoder dinov2 --batch-size 32 --pool-size -1
& $py -X utf8 sota_features.py --dataset bloodmnist --native-size 128 --encoder dinobloom --batch-size 32 --pool-size -1
~~~

以下步骤重新生成 60 批标注及 900 组预测。CNN 和 ResNet18 的训练中间文件位于 .runtime/five，已有文件将用于断点续跑。若改变了训练设定，应在新的副本中重新运行。封存后才在本轮评分步骤中读取官方测试标签。原实验的 ResNet18 使用 8 个 CPU 线程，CNN 使用 6 个线程。

~~~powershell
$py = '.\.runtime\python\python.exe'
& $py -X utf8 five_protocol.py
& $py -X utf8 five_hand.py
& $py -X utf8 five_agent.py
$env:FIVE_THREADS = '8'
& $py -X utf8 five_deep.py resnet
$env:FIVE_THREADS = '6'
& $py -X utf8 five_deep.py cnn
& $py -X utf8 five_score.py
& $py -X utf8 five_literature.py
& $py -X utf8 five_swap.py
& $py -X utf8 five_verify.py --raw
~~~

重建汇报时，依次运行 five_visual.py、five_slides.py、five_guide.py、five_paper.py。在 paper 目录用 Tectonic 编译 five.tex，在 docs/five 目录用 PowerPoint 和 Word 分别将 slides.pptx、report.docx 导出为同名 PDF。生成器中的解读对应本次封存版本，若重新训练得到不同数值，应同步复核正文和讲稿。

## 历史研究

- [跨任务主动选图](ACTIVE.md)包含原来的强化学习策略、漏类补救和决策回放，按标签总量限制标注预算。
- [分类头选择与伪标签](BASELINE.md)保留最早版本的实验设计与复现步骤。

各版标注条件不同，应在同一实验协议内比较成绩。
