# 少样本医学图像分类与主动选图

[英文论文](paper/policy.pdf) · [中文实验报告](docs/report.md) · [课堂汇报 PDF](docs/slides.pdf) · [逐页讲稿](docs/talk.md) · [下载决策回放](https://raw.githubusercontent.com/cyfully/few-shot-medical-image-classification/main/docs/replay.html) · [六档实验结果](results/learned_policy/combined_80.csv)

当标注预算只够给 40 张血细胞图或 45 张组织图标类别时，选哪些图片会影响分类器学到的内容。本项目在 PathMNIST 和 BloodMNIST 上分别评估专科视觉特征、选图规则与学习型智能体的贡献。

## 系统设计

1. **提取图像特征。** 冻结 [DINOv2-S](https://huggingface.co/Xenova/dinov2-small) 与专科模型。组织使用 [Phikon-v2](https://huggingface.co/owkin/phikon-v2)，血细胞使用 [DinoBloom-S](https://huggingface.co/1aurent/vit_small_patch14_224.dinobloom)。通用和专科特征对相似度的权重分别为 25% 和 75%。
2. **学习选图策略。** 每个目标任务部署一个 228 参数的 Q 网络。输入包括剩余轮次、类别覆盖、分类不确定性和图像距离。网络在综合规则、外观覆盖、分类难例和梯度多样性四个动作之间选择。训练使用另一个任务的 200 张历史训练标签，共 300 次模拟、7,200 条训练转移。官方验证和测试标签不参与奖励。
3. **完成分类。** 提交一批图片后再揭示对应标签，更新临时分类器。达到预算后，统一用类别原型与近邻图分类，分别预测 9 类组织或 8 类血细胞。

## 实验结果

四组使用相同的 80 个抽样起点、目标预算、图像特征和最终分类流程。表中为官方测试集平均准确率，最后一列为学习策略相对固定规则的配对差，按未取整数据计算，单位为百分点。

| 目标任务 | 目标标注 | 随机抽图 | 固定规则 | 随机切换 | 学习策略 | 配对差 |
|---|---:|---:|---:|---:|---:|---:|
| 组织 | 45 | 95.73% | 96.66% | 96.65% | 96.47% | −0.20 |
| 血液 | 40 | 94.92% | 97.35% | 97.18% | 97.31% | −0.03 |
| 组织 | 90 | 96.67% | 96.57% | 96.53% | 96.55% | −0.03 |
| 组织 | 180 | 96.71% | 96.64% | 96.62% | 96.61% | −0.03 |
| 血液 | 80 | 97.05% | 97.96% | 98.03% | 97.87% | −0.09 |
| 血液 | 160 | 97.69% | 98.21% | 98.31% | 98.41% | +0.20 |

**前两行是预定主比较。** 学习策略在最低预算下相对随机抽图提高 0.74 和 2.39 个百分点，未超过固定规则。组织任务随机抽图在 80 次中有 8 次漏类，固定规则与学习策略均为 0 次。[特征消融](results/feature_study/summary.csv)使用早期 20 个起点，最低预算下融合相对仅用通用特征提高 8.89 和 8.96 个百分点。大部分增益来自专科模型。

**其余四行是追加分析。** 血液 160 张时，学习策略比固定规则高 0.20 个百分点，95% 配对区间为 +0.153 至 +0.251。由另外 20 次历史决策归纳的[固定切换顺序](results/learned_policy/scheduled_contrasts.csv)达到 98.44%，尚无充分证据表明动态决策更好。

学习策略额外使用 200 张源任务标注，因此四组仅对齐了目标任务的标签成本。抽样区间限定于同一对测试集与已训练的网络。早期项目已查看过测试结果。五篇论文比较和按类固定配额的 SPARSE 对照见[报告第 6 节](docs/report.md)，各研究的预训练与资源条件不同，当前结果未证明达到 SOTA。

## 快速核对

将 [回放文件](docs/replay.html) 下载到本地后用浏览器打开，可切换两个任务、每个任务 80 个起点和每次 6 轮决策。页面内含本项目训练的小型策略网络权重。可直接用 Python 3.10 及以上版本运行以下检查，无需安装第三方库或下载图像。

~~~powershell
python verify_release.py
~~~

该脚本从 1,920 个逐次测试准确率复算均值与差值，重算回放内的 960 次网络决策。要从原图、标签和模型重新计算预测与准确率，请执行完整复现流程。

## 从头复现

原环境为 Windows x64 和 Python 3.12。原始影像来自 [MedMNIST+](https://zenodo.org/records/10519652)。仓库包含方法代码、记录、统计表和展示用样例，完整数据、视觉模型权重、训练池缓存及逐图预测矩阵在运行时生成。重跑将更新结果文件，建议在单独克隆的目录操作。

在仓库根目录执行以下 PowerShell 命令准备环境和图像特征。较大的 128 像素原图下载需数 GB 存储空间。

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup-experiments.ps1 -Path128
$python = '.\.runtime\python\python.exe'
& $python -X utf8 sota_features.py --dataset pathmnist --native-size 128 --encoder dinov2 --batch-size 32 --pool-size 4096
& $python -X utf8 sota_features.py --dataset pathmnist --native-size 128 --encoder phikon --batch-size 24 --pool-size 4096
& $python -X utf8 sota_features.py --dataset bloodmnist --native-size 128 --encoder dinov2 --batch-size 32 --pool-size -1
& $python -X utf8 sota_features.py --dataset bloodmnist --native-size 128 --encoder dinobloom --batch-size 32 --pool-size -1
& $python -X utf8 cache_confirmation.py
~~~

先运行固定规则与历史标注实验，再训练、冻结和验证两套 Q 网络。网络文件按源任务命名，pathmnist_q.npz 用于血液任务，bloodmnist_q.npz 用于组织任务。

~~~powershell
$python = '.\.runtime\python\python.exe'
foreach ($script in @('active_pool.py','active_evaluate.py','audit_active.py',
    'policy_train.py','policy_acquire.py','policy_evaluate.py','audit_policy.py',
    'policy_extend.py','audit_extension.py','policy_schedule.py','policy_results.py','policy_demo.py',
    'verify_release.py')) {
    & $python -X utf8 $script
    if ($LASTEXITCODE -ne 0) { throw "Failed to run $script" }
}
~~~

复现独立的漏类补救和特征消融时，完成上述准备后运行下列脚本。

~~~powershell
$python = '.\.runtime\python\python.exe'
foreach ($script in @('coverage_guard.py','evaluate_guard.py','audit_guard.py',
    'feature_study.py','feature_examples.py','feature_results.py','verify_features.py')) {
    & $python -X utf8 $script
    if ($LASTEXITCODE -ne 0) { throw "Failed to run $script" }
}
~~~

论文源码位于 [paper/policy.tex](paper/policy.tex)。运行环境准备脚本后，在 paper 目录用 Tectonic 编译 policy.tex。公开版隐去小组成员姓名。

## 结果索引

- [主比较设计](results/learned_policy/design.json) · [逐次得分](results/learned_policy/trials.csv) · [配对区间](results/learned_policy/paired.csv) · [训练与评估核查](results/learned_policy/verification.json)
- [追加实验设计](results/learned_policy/extension_design.json) · [逐轮动作](results/learned_policy/extension_actions.csv) · [追加实验核查](results/learned_policy/extension_verification.json)
- [组织漏类补救](results/coverage_guard/coverage_summary.csv) · [按类固定配额的少样本比较](results/feature_study/few_shot_ba.csv)
- [早期分类头选择与伪标签实验](BASELINE.md)保留此前的论文、复现命令和结果，采用独立的评估协议。
