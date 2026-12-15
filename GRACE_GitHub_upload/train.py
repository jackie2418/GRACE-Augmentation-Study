# Based on CRIPAC-DIG/GRACE (Apache-2.0). Adapted for a course study; local comments and/or configuration compatibility changes retained.
import argparse
import os.path as osp
import random
from time import perf_counter as t
import yaml
from yaml import SafeLoader

import torch
import torch_geometric.transforms as T
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.datasets import Planetoid, CitationFull
from torch_geometric.utils import dropout_adj
from torch_geometric.nn import GCNConv

from model import Encoder, Model, drop_feature
from eval import label_classification

#2. train(model, x, edge_index)：训练一轮，返回一个 loss
#这个函数被调用一次，就是 一个 epoch。按执行顺序看：
#1. 准备更新参数。 model.train() 切到训练模式；optimizer.zero_grad() 清掉上一轮留下的梯度。
#2. 生成两份图视图。 对同一张图分别随机删边，得到 edge_index_1 和 edge_index_2；再分别遮蔽特征列，得到 x_1 和 x_2。比如同一篇论文在第一份图里少了一条引用边，在第二份图里可能保留那条边，但少了几列特征。
#3. 用同一个编码器算两套节点向量。 第一份图得到 z1，第二份得到 z2。两套向量的第 i 行仍然对应同一个节点，所以不用知道论文类别，也知道哪两个向量应该配成正样本。
#4. 算损失、更新参数。 model.loss() 会调用你刚看的投影头和对比损失；loss.backward() 算梯度，optimizer.step() 才真正更新模型参数。最后 loss.item() 把损失转成一个数，供主程序打印。
#所以你看到的 Epoch=200, loss=6.8215，意思是：主程序第 200 次调用 train()，这轮算出了 6.8215 的对比损失。
def train(model: Model, x, edge_index):
    model.train()
    optimizer.zero_grad()
    edge_index_1 = dropout_adj(edge_index, p=drop_edge_rate_1)[0]
    edge_index_2 = dropout_adj(edge_index, p=drop_edge_rate_2)[0]
    x_1 = drop_feature(x, drop_feature_rate_1)
    x_2 = drop_feature(x, drop_feature_rate_2)
    z1 = model(x_1, edge_index_1)
    z2 = model(x_2, edge_index_2)

    loss = model.loss(z1, z2, batch_size=0)
    loss.backward()
    optimizer.step()

    return loss.item()


def test(model: Model, x, edge_index, y, final=False):
    model.eval()
    z = model(x, edge_index)

    label_classification(z, y, ratio=0.1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='DBLP')
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--config', type=str, default='config.yaml')
    args = parser.parse_args()

    assert args.gpu_id in range(0, 8)
    torch.cuda.set_device(args.gpu_id)

    config = yaml.load(open(args.config), Loader=SafeLoader)[args.dataset]

    torch.manual_seed(config['seed'])
    random.seed(12345)

    learning_rate = config['learning_rate']
    num_hidden = config['num_hidden']
    num_proj_hidden = config['num_proj_hidden']
    activation = ({'relu': F.relu, 'prelu': nn.PReLU()})[config['activation']]
    base_model = ({'GCNConv': GCNConv})[config['base_model']]
    num_layers = config['num_layers']

    drop_edge_rate_1 = config['drop_edge_rate_1']
    drop_edge_rate_2 = config['drop_edge_rate_2']
    drop_feature_rate_1 = config['drop_feature_rate_1']
    drop_feature_rate_2 = config['drop_feature_rate_2']
    tau = config['tau']
    num_epochs = config['num_epochs']
    weight_decay = config['weight_decay']
#1. get_dataset(path, name)：把图读进来
#它根据你命令里的 --dataset 选加载器：Cora、CiteSeer、PubMed 用 Planetoid，DBLP 用 CitationFull。
#拿到数据后，主程序用 dataset[0] 取出整张图。接下来最重要的三个变量是：
#- data.x：节点特征矩阵。一行对应一篇论文。
#- data.edge_index：哪些节点之间有边。
#- data.y：节点的真实类别。编码器训练不传它，分类评估才用它。
#你之前改的 transform=T.NormalizeFeatures() 就在这个函数里。那次修的是数据加载器的参数传法，没有改 GRACE 的训练算法。
    def get_dataset(path, name):
        assert name in ['Cora', 'CiteSeer', 'PubMed', 'DBLP']
        name = 'dblp' if name == 'DBLP' else name

        return (CitationFull if name == 'dblp' else Planetoid)(
            path,
            name,
            transform=T.NormalizeFeatures(),
        )

    path = osp.join(osp.expanduser('~'), 'datasets', args.dataset)
    dataset = get_dataset(path, args.dataset)
    data = dataset[0]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)

    encoder = Encoder(dataset.num_features, num_hidden, activation,
                      base_model=base_model, k=num_layers).to(device)
    model = Model(encoder, num_hidden, num_proj_hidden, tau).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    start = t()
    prev = start
    for epoch in range(1, num_epochs + 1):
        loss = train(model, data.x, data.edge_index)

        now = t()
        print(f'(T) | Epoch={epoch:03d}, loss={loss:.4f}, '
              f'this epoch {now - prev:.4f}, total {now - start:.4f}')
        prev = now

    print("=== Final ===")
    test(model, data.x, data.edge_index, data.y, final=True)
