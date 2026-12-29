# 少样本医学图像分类

每类只有 5、10 或 20 张带标注图像时，能把结直肠组织或外周血细胞分得多准？本项目比较通用 DINOv2 和医学专用表征，并用少量标注图像选择分类器，判断是否要加入模型为未标注训练图像生成的伪标签。

[英文论文 PDF](paper/main.pdf) · [实验协议](results/sota/实验协议.md) · [完整结果表](results/sota/comparison.csv)

## 主结果

表中为原生 128 × 128 图像在完整官方测试集上的平衡准确率。智能体结果取十次支持集抽样的均值。平衡准确率先计算每一类被正确识别的比例，再对各类取平均。

| 数据集与方法 | 每类 5 张 | 每类 10 张 | 每类 20 张 |
| --- | ---: | ---: | ---: |
| PathMNIST · 本项目智能体 | 93.56% | 94.44% | 94.39% |
| PathMNIST · SPARSE 公开值 | 77.8% | 87.3% | 90.9% |
| BloodMNIST · 本项目智能体 | 91.25% | 95.08% | 96.73% |
| BloodMNIST · SPARSE 公开值 | 88.7% | 90.7% | 93.9% |

六个均值高于 SPARSE 的公开分数。对照实验显示，提升主要来自更清晰的原生图像和医学专用编码器。伪标签筛选的收益随任务和标注量变化。两项研究的预训练、未标注候选和验证选模方式有差异，表中的差值用于对照公开成绩。[SPARSE 论文](https://doi.org/10.1016/j.compmedimag.2026.102705)

## 数据下载

从 [MedMNIST+ 官方 Zenodo 页面](https://zenodo.org/records/10519652) 下载 `.npz`，保留文件名并放在项目根目录下的 `data/`。下表链接直接对应官方文件。

| 用途 | PathMNIST | BloodMNIST |
| --- | --- | --- |
| 128 像素主实验 | [pathmnist_128.npz](https://zenodo.org/records/10519652/files/pathmnist_128.npz?download=1) | [bloodmnist_128.npz](https://zenodo.org/records/10519652/files/bloodmnist_128.npz?download=1) |
| 28 像素标签及划分核验 | [pathmnist.npz](https://zenodo.org/records/10519652/files/pathmnist.npz?download=1) | [bloodmnist.npz](https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1) |
| 64 像素分辨率对照 | [pathmnist_64.npz](https://zenodo.org/records/10519652/files/pathmnist_64.npz?download=1) | [bloodmnist_64.npz](https://zenodo.org/records/10519652/files/bloodmnist_64.npz?download=1) |

复现命令也可以自动下载数据和冻结权重。模型来源为 [DINOv2-S](https://huggingface.co/Xenova/dinov2-small)、[Phikon-v2](https://huggingface.co/owkin/phikon-v2) 和 [DinoBloom-S](https://huggingface.co/1aurent/vit_small_patch14_224.dinobloom)。

## 复现

在 Windows x64 的 PowerShell 中进入仓库根目录。脚本会在项目目录安装 Python 3.12 环境。`-Provider directml` 使用兼容的 GPU，也可改为 `-Provider cpu`。PathMNIST 的 128 像素包约 4.26 GB，下载脚本支持分段续传和 MD5 校验。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
& '.\.runtime\python\python.exe' download_experiment_data.py bloodmnist_128 pathmnist_128 --workers 6
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup-experiments.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run-experiments.ps1 -Dataset bloodmnist -NativeSize 128 -PoolSize -1 -Provider directml
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run-experiments.ps1 -Dataset pathmnist -NativeSize 128 -PoolSize 4096 -Provider directml
& '.\.runtime\python\python.exe' strong_head_baselines.py --dataset bloodmnist --native-size 128 --pool-size -1
& '.\.runtime\python\python.exe' strong_head_baselines.py --dataset pathmnist --native-size 128 --pool-size 4096
```

复现分辨率对照时，保持两项任务各自的 `PoolSize`，将 `NativeSize` 改为 PathMNIST 的 28、64 以及 BloodMNIST 的 64。BloodMNIST 的 64 像素包可从上表下载。若需重新生成论文全部图表，对上述三个分辨率对照也运行 `strong_head_baselines.py`，使用相同的 `--native-size` 和 `--pool-size` 参数。五个配置运行完毕后，依次运行下列命令。

```powershell
& '.\.runtime\python\python.exe' audit_experiments.py
& '.\.runtime\python\python.exe' report_results.py
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build-paper.ps1
```

## 代码与结果

| 路径 | 用途 |
| --- | --- |
| `sota_features.py`、`vit_export.py` | 提取和缓存两个方向的冻结特征 |
| `sota_benchmark.py`、`agent.py` | 在支持集上选择监督分类头和伪标签动作，评估对照方法 |
| `strong_head_baselines.py` | 比较相同特征下的八种经典分类头 |
| `audit_experiments.py`、`report_results.py` | 核验样本来源，汇总指标，生成论文表和图 |
| [`results/sota/`](results/sota/) | 主结果、配对差值、分辨率对照、经典分类头汇总 |
| [`paper/`](paper/) | 论文 PDF、LaTeX 源文件和对应图表 |
