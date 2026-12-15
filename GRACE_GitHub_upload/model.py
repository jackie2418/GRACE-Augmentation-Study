# Based on CRIPAC-DIG/GRACE (Apache-2.0). Adapted for a course study; local comments and/or configuration compatibility changes retained.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

#logreg 是 逻辑回归分类器。在 GRACE 里，它负责把节点向量变成类别预测，用来检验 GRACE 学出来的向量有没有用。
#GRACE 先给每篇论文生成一个向量，比如 128 个数字。此时你拿到的是这篇论文的表示，还没有类别预测。
#logreg 用训练节点的向量和标签学怎么分类。 Cora 有 7 类，外面的 OneVsRestClassifier 会训练 7 个逻辑回归分类器。
#每个只回答一个问题，比如「这篇论文是不是神经网络这一类？」
#它学的是：向量里的哪些维度有用，各自应该给多大的权重。
#预测时，7 个分类器分别给出分数，取最高的那一类。 再把预测和真实类别对照，算出日志里的 Micro-F1 和 Macro-F1。
class LogReg(nn.Module):
    def __init__(self, ft_in, nb_classes):
        super(LogReg, self).__init__()
        self.fc = nn.Linear(ft_in, nb_classes)

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, seq):
        ret = self.fc(seq)
        return ret

#	搭建 GNN 的层。 默认用 GCNConv。两层时，维度从「原始特征维度」变成「2 × 输出维度」，再变成「输出维度」。
#	这里是在建层，还没开始算节点表示。
class Encoder(torch.nn.Module):
#搭建 GNN 的层。 默认用 GCNConv。两层时，维度从「原始特征维度」变成「2 × 输出维度」，再变成「输出维度」。
#这里是在建层，还没开始算节点表示。
    def __init__(self, in_channels: int, out_channels: int, activation,
                 base_model=GCNConv, k: int = 2):
        super(Encoder, self).__init__()
        self.base_model = base_model

        assert k >= 2
        self.k = k
        self.conv = [base_model(in_channels, 2 * out_channels)]
        for _ in range(1, k-1):
            self.conv.append(base_model(2 * out_channels, 2 * out_channels))
        self.conv.append(base_model(2 * out_channels, out_channels))
        self.conv = nn.ModuleList(self.conv)

        self.activation = activation
#	真正算出每个节点的表示。 用 edge_index 告诉图卷积哪些节点相连，每层图卷积后接激活函数，最后返回节点向量矩阵 z。一行对应一个节点。
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        for i in range(self.k):
            x = self.activation(self.conv[i](x, edge_index))
        return x


class Model(torch.nn.Module):
#	把编码器、投影头和温度参数 τ 放到一起。 投影头有两个线性层；τ 控制相似度进入指数运算后，分数的差别有多明显。
    def __init__(self, encoder: Encoder, num_hidden: int, num_proj_hidden: int,
                 tau: float = 0.5):
        super(Model, self).__init__()
        self.encoder: Encoder = encoder
        self.tau: float = tau

        self.fc1 = torch.nn.Linear(num_hidden, num_proj_hidden)
        self.fc2 = torch.nn.Linear(num_proj_hidden, num_hidden)
#	把输入交给 Encoder，拿回 z。 它不做投影、不算损失，也不预测类别。两份增强图用的是同一套编码器参数。
    def forward(self, x: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)
#	把编码器向量 z 变成训练时用来比较的向量 h。
#	流程是线性层 → ELU → 线性层。注意：算对比损失用 h，后面的分类评估用编码器输出的 z。
    def projection(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc1(z))
        return self.fc2(z)
#	算两组向量之间的两两余弦相似度。 先把每个向量归一化，再做矩阵乘法。
#	结果第 i 行、第 j 列，就是第一组的第 i 个节点和第二组的第 j 个节点有多像。
    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())
#算一个方向的损失。 拿视图 1 的节点当参照，看看它在视图 2 里能不能认出自己。输出是每个节点一个损失值，不是一个总数。
# 这里参数虽然叫 z1、z2，但从 loss() 传进来的是已经投影好的 h1、h2。
    def semi_loss(self, z1: torch.Tensor, z2: torch.Tensor):
        f = lambda x: torch.exp(x / self.tau)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))

        return -torch.log(
            between_sim.diag()
            / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))
#还是算同一个损失，只是分批算矩阵的行。 每批只选一部
#分节点当参照，但仍和全部节点比较，因此没有减少负样本。你运行的原仓库 train.py 默认传 batch_size=0，走的是上面不分批的版本。
    def batched_semi_loss(self, z1: torch.Tensor, z2: torch.Tensor,
                          batch_size: int):
        # Space complexity: O(BN) (semi_loss: O(N^2))
        device = z1.device
        num_nodes = z1.size(0)
        num_batches = (num_nodes - 1) // batch_size + 1
        f = lambda x: torch.exp(x / self.tau)
        indices = torch.arange(0, num_nodes).to(device)
        losses = []

        for i in range(num_batches):
            mask = indices[i * batch_size:(i + 1) * batch_size]
            refl_sim = f(self.sim(z1[mask], z1))  # [B, N]
            between_sim = f(self.sim(z1[mask], z2))  # [B, N]

            losses.append(-torch.log(
                between_sim[:, i * batch_size:(i + 1) * batch_size].diag()
                / (refl_sim.sum(1) + between_sim.sum(1)
                   - refl_sim[:, i * batch_size:(i + 1) * batch_size].diag())))

        return torch.cat(losses)
#	把整个计算串起来。 先把两组 z 投影成 h，再分别算「视图 1 找视图 2」和「视图 2 找视图 1」
#	取两个方向的平均，最后默认对所有节点再取平均。这个数就是你日志里的 loss。
    def loss(self, z1: torch.Tensor, z2: torch.Tensor,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)

        if batch_size == 0:
            l1 = self.semi_loss(h1, h2)
            l2 = self.semi_loss(h2, h1)
        else:
            l1 = self.batched_semi_loss(h1, h2, batch_size)
            l2 = self.batched_semi_loss(h2, h1, batch_size)

        ret = (l1 + l2) * 0.5
        ret = ret.mean() if mean else ret.sum()

        return ret

#	随机遮掉特征列。 如果 x 有 3 列，恰好选中第 2 列，就把所有节点的第 2 列都置零。
#	它先复制 x，不改原数据。注意这里不是每个节点独立遮一列；随机删边则是在 train.py 里做的。
def drop_feature(x, drop_prob):
    drop_mask = torch.empty(
        (x.size(1), ),
        dtype=torch.float32,
        device=x.device).uniform_(0, 1) < drop_prob
    x = x.clone()
    x[:, drop_mask] = 0

    return x
