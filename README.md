# GRACE 图数据增强策略实验研究

2026 秋季深度学习课程设计：研究不同图增强策略及特征掩码强度对 GRACE 节点分类性能的影响。

## 来源与贡献

本项目基于 [CRIPAC-DIG/GRACE](https://github.com/CRIPAC-DIG/GRACE)（Apache-2.0）及其论文 [Deep Graph Contrastive Representation Learning](https://arxiv.org/abs/2006.04131)。原始模型、损失函数与主要训练评估流程来自原项目，不宣称提出新算法。本课程工作包括数据加载兼容性调整、控制变量实验设计、实际训练、结果统计与可视化；使用 AI 辅助编写批量脚本、分析和整理材料。

## 实验设计

- 消融：Cora、CiteSeer、PubMed、DBLP；删边/特征掩码概率分别为 (0,0)、(0.3,0)、(0,0.3)、(0.3,0.3)，两个视图独立采样，使用相同概率；每种配置种子 42、43、44，共 48 次训练。
- 敏感性：Cora、PubMed；固定删边 0.3，特征掩码概率 0、0.1、0.3、0.5、0.7、0.9。复用消融中 0 与 0.3 的结果，新增 24 次训练，总计 72 次。
- 评估：传导式节点分类，编码器不使用标签训练；在未增强原图提取表示，下游逻辑回归使用 10% 节点训练、90% 测试，每次训练重复 3 次划分，训练部分内部 5 折交叉验证选择 C。汇总误差棒为三个训练种子均值之间的样本标准差。

## 复现实验

### 实验环境

以下版本来自实际实验环境导出的 `pip freeze`（见 `environment.txt`）。

| 依赖 | 版本 |
|---|---|
| 操作系统 | Windows 11 (10.0.26300-SP0) |
| Python | 3.13.14 |
| GPU | NVIDIA GeForce RTX 4080 |
| CUDA 可用性 | True |
| PyTorch | 2.11.0+cu128 |
| PyTorch Geometric | 2.8.1 |
| CUDA（PyTorch 构建版本） | 12.8 |
| NumPy | 2.5.5 |
| scikit-learn | 1.9.1 |
| SciPy | 1.18.1 |
| TorchVision | 0.26.0+cu128 |
| PyYAML | 6.0.4 |

操作系统、Python、GPU 和 CUDA 可用性均来自实验虚拟环境的实际控制台输出。`+cu128` 表示 PyTorch 的 CUDA 12.8 构建，不等同于系统 CUDA Toolkit 或驱动版本。原 `eval.py` 保留 `np.bool` 写法，其他 NumPy 版本可能存在兼容性问题。

### 安装与运行

建议创建独立 Python 虚拟环境，根据 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 安装匹配 CUDA 12.8 的 PyTorch 和 TorchVision 构建，然后在该环境中运行 `python -m pip install -r requirements.txt`。`requirements.txt` 固定主要依赖版本，`environment.txt` 保存完整依赖快照；软件包可用性及新环境安装尚未验证。

从项目根目录运行：

```bash
python train.py --dataset Cora
python -u run_full_experiments.py
python -u run_sensitivity.py
```

批量脚本依据实际控制台记录及正式实验配置重建，已检查 Python 语法，但未在打包环境重新执行 GPU 训练。脚本将输出各次 YAML、实时日志和 summary.csv 至 `experiments/`。数据集由 PyG 加载，不随仓库分发。

## 结果

`results/` 包含两轮原始汇总、72 次核验记录、24 种配置统计、55,200 条逐轮 Loss 和正式配置快照。`figures/` 包含 F1 对比图、敏感性曲线与 Loss 曲线。

![Micro-F1 ablation](figures/ablation_micro_f1.png)

![Micro-F1 sensitivity](figures/sensitivity_micro_f1.png)

组合增强在四个数据集上均优于无增强（Micro-F1 均值），但并非每个数据集的最优策略。在固定删边概率 0.3 的敏感性实验中，Cora 在所测 0.3 掩码概率处取得最高均值，而 PubMed 随掩码概率增加呈下降趋势。结果未做显著性检验，不代表普遍的因果结论。

## 许可证

原始 GRACE 使用 Apache License 2.0，见 `LICENSE`。请保留原项目引用与归属说明。
