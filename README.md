# 少样本医学图像分类与智能体决策

## 通用模型与智能体选取特征的增益

[最新汇报 PPT](presentation/课堂汇报-DINO与智能体增益.pptx) · [放映 PDF](presentation/课堂汇报-DINO与智能体增益.pdf) · [讲稿与答疑](presentation/讲稿与问答-DINO与智能体增益.md) · [原图表版 slides_charts](presentation/slides_charts%283%29.pptx)

最新汇报共 24 页。前 13 页主讲 10 分钟，其余 11 页用于 5 分钟答疑。公开版以成员编号标识分工。

对每类只有五张标注的两个分类任务，比较冻结的 DINOv2-S 与补充像素特征后的表现。每个任务使用 15 组训练样本，三种视觉语言模型看相同的训练拼图，各选三项工具。程序计算特征，核岭分类器使用当前标注拟合。表中为平均平衡准确率 BA，差值先逐组计算再四舍五入。

| 方案 | 组织 BA | 较基线变化 | 血细胞 BA | 较基线变化 |
| --- | ---: | ---: | ---: | ---: |
| DINOv2-S | 81.49% | — | 80.46% | — |
| 加入千问 2B 选择的特征 | 85.26% | +3.78 | 87.83% | +7.38 |
| 加入千问 35B 选择的特征 | 85.23% | +3.75 | 88.01% | +7.55 |
| 加入 GPT-6.3 Astra 选择的特征 | 85.13% | +3.65 | 89.05% | +8.60 |

每一种融合方案在两个任务的 15 组中都超过单用 DINOv2-S。增益主要来自补充像素信息。血细胞上仅提供类别名也能复现 GPT 的选择，尚无充分证据表明每组都需要重新看样图。低分差图片选择实验基于离线回放，没有测量实际加速。

[增益分析](results/agent_gain/DINO与智能体增益分析.md) · [三种模型的实验报告](results/scale/GPT6.3与千问特征决策对照.md) · [逐组记录](results/agent_gain/trials.csv) · [类别变化](results/agent_gain/classes.csv) · [工具贡献](results/agent_gain/attribution.csv) · [选择性融合](results/agent_gain/gating.csv) · [实验设计](results/scale/design.json)

### 在本地核对结果

用 Python 3.10 或更高版本执行下列命令。只读取已公开的文件，不下载数据、不调用模型。

~~~powershell
python check_gain_public.py
~~~

检查包含 90 份模型决策、同组增益与置信区间、各类别及各工具分摊值、按分差选图的统计。原图、权重、逐图预测和特征缓存均未上传。核对逐图预测需要从原始数据重新计算。

### 使用保存的决策重算分类结果

在独立工作副本中操作，重跑会更新本地结果。沿用下方五组实验中的 Windows Python 环境、两套 MedMNIST+ 128 数据集和 DINOv2-S 预训练权重。完成其中两条带有 --encoder dinov2 的特征提取命令后，执行以下步骤。旧版额外视图供原始预测对照检查使用。

~~~powershell
$py = '.\.runtime\python\python.exe'
& $py -B -X utf8 scale_plan.py prepare
& $py -B -X utf8 glimpse_views.py
& $py -B -X utf8 glimpse_agent.py
& $py -B -X utf8 scale_eval.py --build --sizes 2b 35b
& $py -B -X utf8 scale_eval.py --sizes 2b 35b astra_cli
& $py -B -X utf8 scale_direct.py --sizes 2b 35b --check
& $py -B -X utf8 scale_direct.py --sizes astra_cli --check
& $py -B -X utf8 astra_report.py
& $py -B -X utf8 agent_gain.py
& $py -B -X utf8 agent_gain_report.py
~~~

上述步骤复用已保存的选择，不发起在线推理。重新调用在线模型时，scale_codex.py 会通过已登录的 Codex 提交缺少决策记录的训练拼图，消耗账号额度。在线输出可能有波动。不同硬件与软件版本也可能导致逐图检查出现差异。公开版保留实验与评分代码，课程汇报直接提供可编辑文件。

## 历史版本 · 五组分类方法对照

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
