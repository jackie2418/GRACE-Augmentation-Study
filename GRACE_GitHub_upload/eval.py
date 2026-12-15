# Based on CRIPAC-DIG/GRACE (Apache-2.0). Adapted for a course study; local comments and/or configuration compatibility changes retained.
import numpy as np
import functools

from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import normalize, OneHotEncoder

#让一次评估重复多次。 @repeat(3) 表示你调用一次，里面会运行 3 次 label_classification()。
# 每次重新随机划分、重新训练逻辑回归，但都用同一套节点向量。最后分别计算两种 F1 的平均值和标准差。
def repeat(n_times):
    def decorator(f):
        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            results = [f(*args, **kwargs) for _ in range(n_times)]
            statistics = {}
            for key in results[0].keys():
                values = [r[key] for r in results]
                statistics[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values)}
            print_statistics(statistics, f.__name__)
            return statistics
        return wrapper
    return decorator

#	把分数变成最终类别。 比如分数是 [0.10, 0.75, 0.15]，argmax 找到第 2 项，最后输出 [0, 1, 0]。这样就能和真实标签直接比较。
def prob_to_one_hot(y_pred):
    ret = np.zeros(y_pred.shape, np.bool)
    indices = np.argmax(y_pred, axis=1)
    for i in range(y_pred.shape[0]):
        ret[i][indices[i]] = True
    return ret

#只负责打印。 把平均值和标准差显示成你日志里那样，例如 F1Mi=0.8422+-0.0049。它不训练模型，也不重新算 F1。
def print_statistics(statistics, function_name):
    print(f'(E) | {function_name}:', end=' ')
    for i, key in enumerate(statistics.keys()):
        mean = statistics[key]['mean']
        std = statistics[key]['std']
        print(f'{key}={mean:.4f}+-{std:.4f}', end='')
        if i != len(statistics.keys()) - 1:
            print(',', end=' ')
        else:
            print()


@repeat(3)
#1. label_classification()：做一次分类评估

#这是文件里的主函数，按顺序做五件事：
#1. 准备数据。 X 是节点向量，每行对应一个节点；Y 是节点的真实类别。把张量转成 GPU 上的 NumPy 数组，再把向量做 L2 归一化，把标签转成 one-hot。比如三类里某节点属于第 2 类，它的标签就写成 [0, 1, 0]。
#2. 随机划分节点。 这条原仓库代码传的是 ratio=0.1，所以 10% 的节点用来训练分类器，90% 用来测试。这里划分的是分类评估，不是重新划分图、再训练一遍 GRACE。
#3. 训练分类器。 OneVsRestClassifier 给每个类别训练一个「是不是这一类」的逻辑回归分类器。比如有 7 类，就分别训练 7 个二分类器。外层的 GridSearchCV 只在那 10% 的训练数据里做 5 折交叉验证，挑选逻辑回归的参数 C，不拿测试集调参。
#4. 预测测试节点。 predict_proba() 给出各类的分数，再由 prob_to_one_hot() 选出分数最高的一类。
#5. 计算两个 F1。 把预测和真实标签对比，返回这一轮的 F1Mi 和 F1Ma。前者看整体，后者先算各类再等权平均。
def label_classification(embeddings, y, ratio):
    X = embeddings.detach().cpu().numpy()
    Y = y.detach().cpu().numpy()
    Y = Y.reshape(-1, 1)
    onehot_encoder = OneHotEncoder(categories='auto').fit(Y)
    Y = onehot_encoder.transform(Y).toarray().astype(np.bool)

    X = normalize(X, norm='l2')

    X_train, X_test, y_train, y_test = train_test_split(X, Y,
                                                        test_size=1 - ratio)

    logreg = LogisticRegression(solver='liblinear')
    c = 2.0 ** np.arange(-10, 10)

    clf = GridSearchCV(estimator=OneVsRestClassifier(logreg),
                       param_grid=dict(estimator__C=c), n_jobs=8, cv=5,
                       verbose=0)
    clf.fit(X_train, y_train)

    y_pred = clf.predict_proba(X_test)
    y_pred = prob_to_one_hot(y_pred)

    micro = f1_score(y_test, y_pred, average="micro")
    macro = f1_score(y_test, y_pred, average="macro")

    return {
        'F1Mi': micro,
        'F1Ma': macro
    }
