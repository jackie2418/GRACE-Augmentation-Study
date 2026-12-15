# GRACE 图数据增强策略实验研究

**An Empirical Study of Graph Augmentation Strategies in GRACE**

## 1. 项目简介（Overview）

本项目围绕图对比学习（Graph Contrastive Learning）中的数据增强策略展开研究，基于 GRACE 模型，系统分析不同图增强方式及增强强度对节点表示学习和下游节点分类性能的影响。

本研究选取 Cora、CiteSeer、PubMed 和 DBLP 四个经典图数据集，通过消融实验、参数敏感性分析和训练收敛性分析，探究图结构增强与节点特征增强的有效性及其数据集依赖性。

项目共完成：

- 4 个图学习数据集
- 48 次消融实验训练
- 24 次新增参数敏感性实验训练
- 72 次独立模型训练
- 216 次下游节点分类评估
- 55,200 条逐轮训练记录

## 2. 研究问题（Research Questions）

- 不同图数据增强策略如何影响节点分类性能？
- 图结构增强与节点特征增强是否具有互补性？
- 不同数据集对图增强策略的响应是否存在差异？
- 特征掩码概率如何影响节点表示学习的质量？
- 对比学习损失与下游分类性能之间存在怎样的关系？

## 3. 技术方法（Methodology）

本项目采用 GRACE 图对比学习框架，通过随机删边（Removing Edges）和特征掩码（Masking Features）构建两个图视图，利用共享的 GCN 编码器学习节点表示，并通过对比学习目标优化模型参数。

主要技术包括：

- Graph Convolutional Network（GCN）
- Graph Contrastive Learning
- Self-supervised Learning
- Graph Data Augmentation
- Contrastive Loss
- Logistic Regression

模型训练完成后，使用原始图提取节点嵌入，通过逻辑回归分类器评价节点表示的有效性。

## 4. 实验设计（Experimental Design）

### 4.1 消融实验（Ablation Study）

| 实验组 | 增强策略 | 删边概率 | 特征掩码概率 |
|---|---|---:|---:|
| A | No Augmentation | 0.0 | 0.0 |
| B | Edge Removing | 0.3 | 0.0 |
| C | Feature Masking | 0.0 | 0.3 |
| D | Combined Augmentation | 0.3 | 0.3 |

在 Cora、CiteSeer、PubMed 和 DBLP 四个数据集上分别开展实验，每种配置使用三个随机种子（42、43、44），共完成48次独立训练。

### 4.2 参数敏感性分析（Sensitivity Analysis）

选取 Cora 和 PubMed 数据集，固定删边概率为 0.3，分别测试以下特征掩码概率：

0.0、0.1、0.3、0.5、0.7、0.9

复用消融实验中已有的12次训练结果，新增24次独立训练，分析不同增强强度对模型性能的影响。

### 4.3 评价方法（Evaluation Protocol）

采用传导式节点分类评估方式：

- 节点表示学习采用自监督训练。
- 10% 的节点用于训练逻辑回归分类器。
- 90% 的节点用于测试。
- 使用5折交叉验证选择分类器超参数。
- 每次模型训练后进行3次分类评估。
- 采用 Micro-F1 和 Macro-F1 作为评价指标。
- 使用三个训练随机种子的评估均值计算最终均值与样本标准差。

## 5. 实验结果（Experimental Results）

### 5.1 消融实验结果

Micro-F1（Mean ± SD，%）

| Dataset | No Aug. | Edge Only | Feature Only | Combined |
|---|---:|---:|---:|---:|
| Cora | 78.55±0.17 | 81.41±0.60 | 82.49±0.98 | **83.15±0.39** |
| CiteSeer | 69.44±0.79 | 69.06±1.32 | **71.78±0.69** | 71.60±0.51 |
| PubMed | 84.87±0.11 | **86.69±0.16** | 84.04±0.05 | 86.14±0.01 |
| DBLP | 81.56±0.15 | 83.82±0.11 | 84.54±0.04 | **84.68±0.07** |

![Micro-F1 Ablation Study](figures/ablation_micro_f1.png)

### 5.2 参数敏感性分析结果

| Feature Masking Rate | Cora | PubMed |
|---:|---:|---:|
| 0.0 | 81.41 | **86.69** |
| 0.1 | 82.49 | 86.54 |
| 0.3 | **83.15** | 86.14 |
| 0.5 | 82.64 | 85.08 |
| 0.7 | 78.54 | 83.51 |
| 0.9 | 71.68 | 79.68 |

![Feature Masking Sensitivity](figures/sensitivity_micro_f1.png)

### 5.3 主要研究发现（Key Findings）

1. 在四个数据集上，组合增强均取得了优于无增强配置的平均 Micro-F1。

2. 图增强策略具有数据集依赖性。Cora 和 DBLP 更适合当前实验中的组合增强策略，而 PubMed 在仅使用结构增强时取得最高分类性能。

3. 图增强强度对节点分类性能具有重要影响。Cora 在特征掩码概率为 0.3 时取得所测试配置中的最高性能，而 PubMed 的分类性能随特征掩码概率增加而下降。

4. 过度图增强可能损害有效的节点特征信息，降低节点表示质量和分类性能。

5. 对比学习损失与下游分类性能并不完全一致。较低的训练损失不一定对应更高的节点分类性能。

上述实验现象为数据集驱动的图增强策略选择和自适应图增强方法提供了进一步的研究方向。

## 6. 实验环境（Experimental Environment）

| Component | Specification |
|---|---|
| Operating System | Windows 11 |
| GPU | NVIDIA GeForce RTX 4080 |
| Python | 3.13.14 |
| PyTorch | 2.11.0+cu128 |
| PyTorch Geometric | 2.8.1 |
| CUDA（PyTorch Build） | 12.8 |
| NumPy | 2.5.5 |
| Scikit-learn | 1.9.1 |
| SciPy | 1.18.1 |
| TorchVision | 0.26.0+cu128 |
| PyYAML | 6.0.4 |

主要依赖版本见 `requirements.txt`，完整实验环境见 `environment.txt`。

## 7. 项目结构（Project Structure）

| 文件或目录 | 功能 |
|---|---|
| `train.py` | GRACE 模型训练 |
| `model.py` | GCN 编码器、投影头及对比损失 |
| `eval.py` | 下游节点分类与性能评估 |
| `config.yaml` | 模型超参数配置 |
| `run_full_experiments.py` | 消融实验批量运行脚本 |
| `run_sensitivity.py` | 参数敏感性实验批量运行脚本 |
| `requirements.txt` | 主要软件依赖 |
| `environment.txt` | 完整实验环境 |
| `results/` | 实验数据、统计结果及参数配置 |
| `figures/` | 实验可视化图表 |
| `LICENSE` | 开源许可证 |

## 8. 安装与运行（Installation & Usage）

根据 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 配置 CUDA 12.8 对应的 PyTorch 环境，并安装项目依赖。

```bash
python -m pip install -r requirements.txt
```

运行 GRACE 基准实验：

```bash
python train.py --dataset Cora
```

运行完整消融实验：

```bash
python -u run_full_experiments.py
```

运行参数敏感性实验：

```bash
python -u run_sensitivity.py
```

实验配置、训练日志和汇总结果保存在 `experiments/` 目录，数据集通过 PyTorch Geometric 加载。批量脚本根据正式实验配置整理。

## 9. 未来研究方向（Future Work）

- 自适应图数据增强（Adaptive Graph Augmentation）
- 基于节点重要性的特征掩码策略
- 基于图拓扑结构的边增强策略
- 图增强参数的自动化搜索
- 图神经网络表达能力与图对比学习的结合

## 10. 参考文献与项目来源（References & Acknowledgements）

本项目基于 GRACE 开源框架开展实验研究。

**Deep Graph Contrastive Representation Learning**

Y. Zhu, Y. Xu, F. Yu, Q. Liu, S. Wu, and L. Wang, 2020.

- Paper: https://arxiv.org/abs/2006.04131
- Original Repository: https://github.com/CRIPAC-DIG/GRACE

**Graph Contrastive Learning with Adaptive Augmentation**

Y. Zhu et al., The Web Conference, 2021.

- Paper: https://arxiv.org/abs/2010.14945

本项目使用 AI 工具辅助实验脚本编写、数据分析及文档整理。

## 11. 许可证（License）

Apache License 2.0，详见 [LICENSE](LICENSE)。
