import time
import warnings
import copy
import random

import numpy as np
import pandas as pd
from tqdm import tqdm

# 分类器部分
from catboost import CatBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from lightgbm import LGBMClassifier
from sklearn import tree as sktree
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

warnings.filterwarnings("ignore")


def get_classifier(model_name):
    """
    根据模型名称返回相应的分类器实例。
    支持：'catboost', 'gbdt', 'lgbm', 'tree', 'xgb'
    """
    if model_name == 'catboost':
        return CatBoostClassifier(iterations=21,
                                  learning_rate=0.123,
                                  random_state=1,
                                  verbose=False)
    elif model_name == 'gbdt':
        return GradientBoostingClassifier(learning_rate=0.123,
                                          n_estimators=21,
                                          min_samples_leaf=60,
                                          subsample=0.7,
                                          random_state=1)
    elif model_name == 'lgbm':
        return LGBMClassifier(n_estimators=21,
                              max_depth=7,
                              learning_rate=0.01,
                              num_leaves=50,
                              random_state=1)
    elif model_name == 'tree':
        return sktree.DecisionTreeClassifier(random_state=1)
    elif model_name == 'xgb':
        return XGBClassifier(n_estimators=21,
                             learning_rate=0.1,
                             random_state=1,
                             use_label_encoder=False,
                             eval_metric="error")
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")


def PSfit_func(x_train, x_test, y_train, y_test, model_name):
    """
    给定已经选中某些特征的 x_train、x_test、y_train、y_test，以及 model_name，
    用对应分类器训练并测试，返回 (accuracy, precision, recall, f1, FP_rate, FN_rate)。
    """
    # 如果训练集或测试集没有任何特征，直接返回全零
    if x_train.shape[1] == 0 or x_test.shape[1] == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    clf = get_classifier(model_name)
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)

    # 1. Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # 2. 构建混淆矩阵，计算 FP_rate 和 FN_rate （相对于全部样本数）
    cm = confusion_matrix(y_test, y_pred)
    total = cm.sum()  # TN + FP + FN + TP
    if total > 0:
        FP_rate = cm[0, 1] / total
        FN_rate = cm[1, 0] / total
    else:
        FP_rate = 0.0
        FN_rate = 0.0

    # 3. Precision, Recall, F1（这里一律用 'binary' 模式，假设二分类；若多分类请改成 average='macro'）
    #    注意：precision_score、recall_score 要传参顺序为 (y_true, y_pred)
    pre = precision_score(y_test, y_pred, average='binary', zero_division=0)
    rec = recall_score(y_test, y_pred, average='binary', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='binary', zero_division=0)

    return accuracy, pre, rec, f1, FP_rate, FN_rate


def PSfitness_func(X_vec, wd, x_train_df, x_test_df, y_train_series, y_test_series, model_name):
    """
    给定一个连续向量 X_vec（长度 wd），通过阈值 0.5 来决定哪些特征被选中，
    然后基于选中列子集构造新的 DataFrame，调用 PSfit_func 计算各项指标。
    返回 [accuracy, precision, recall, f1, FP_rate, FN_rate] 列表。
    """
    # 所有列名
    columns = x_train_df.columns.tolist()

    # 收集被选中的特征列名
    selected_cols = [columns[i] for i in range(wd) if X_vec[i] >= 0.5]
    if len(selected_cols) == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # 根据选中列构造新的 DataFrame（保持原索引顺序）
    x_tr_sel = x_train_df[selected_cols].copy()
    x_te_sel = x_test_df[selected_cols].copy()

    # 调用分类器计算指标
    accuracy, pre, rec, f1, FP_rate, FN_rate = PSfit_func(
        x_tr_sel, x_te_sel, y_train_series, y_test_series, model_name
    )
    return [accuracy, pre, rec, f1, FP_rate, FN_rate]


def variate(size, X, wd):
    """
    DE 变异操作：对每个个体 X[j] 随机选取区间内两种子染色体，产生新染色体。
    F 是缩放因子，这里固定为 0.5。返回 shape=(size, wd) 的新矩阵 new_a。
    """
    F = 0.5
    new_a = np.zeros((size, wd))

    for j in range(size):
        # 从 [0, size) 中随机抽取 2 个不同索引
        idxs = random.sample(range(0, size), 2)
        # 生成新向量
        new = X[j] + F * (X[idxs[0]] - X[idxs[1]])
        # 如果直接把 float 向量 new 赋值回去，可能会超出 [0,1] 范围，我们可以对 new 做一个 clip
        new = np.clip(new, 0.0, 1.0)
        new_a[j] = new.copy()
    return new_a


def jiaocha(size, X, new_X, wd):
    """
    DE 交叉操作：以 cr=0.5 的概率，从原 X 或变异 new_X 中选择对应维度基因。
    返回一个 shape=(size,wd) 的矩阵 new_a。
    """
    cr = 0.5
    new_a = np.zeros((size, wd))

    for i in range(size):
        r = random.random()
        for j in range(wd):
            if r <= cr:
                new_a[i, j] = X[i, j]
            else:
                new_a[i, j] = new_X[i, j]
    return new_a


def selection(X, new_X, size, wd, x_train_df, x_test_df, y_train_series, y_test_series, model_name, goal, fitness_list):
    """
    DE 的“选择”环节：对每个索引 i，如果原染色体 X[i] 在目标值（fitness_list[i]）上
    强于 new_X[i] 对应的 fitness，则保留 X[i]，否则保留 new_X[i]。
    同时返回新的种群 pop_new，以及更新后的 fitness_list。
    """
    pop_new = np.zeros((size, wd))
    for i in range(size):
        # 计算原个体和新个体的 fitness
        fit1_vals = PSfitness_func(X[i], wd, x_train_df, x_test_df, y_train_series, y_test_series, model_name)
        fit2_vals = PSfitness_func(new_X[i], wd, x_train_df, x_test_df, y_train_series, y_test_series, model_name)

        # 根据 goal（0 表示 accuracy，1 表示 precision，2 表示 recall，3 表示 f1，……）来比较
        if fit1_vals[goal] >= fit2_vals[goal]:
            pop_new[i] = X[i].copy()
            # 更新 fitness_list 中的值
            if fitness_list[i] < fit1_vals[goal]:
                fitness_list[i] = fit1_vals[goal]
        else:
            pop_new[i] = new_X[i].copy()
            if fitness_list[i] < fit2_vals[goal]:
                fitness_list[i] = fit2_vals[goal]

    # 打印当前种群最佳的 goal 值，方便观测
    print(f"本轮种群最大目标值（goal={goal}）：{max(fitness_list):.4f}")
    return pop_new, fitness_list


def DE_run_one(x_train_df, x_test_df, y_train_series, y_test_series, model_name,
               tmax=50, size=20, goal=0, seed=None):
    """
    对单个模型 model_name 运行一次 DE 特征选择，并返回：
      - best_vector: 最终找到的连续向量（长度 wd），可用于二值化判断选中特征
      - best_metrics: 最终最优子集在 (accuracy, precision, recall, f1, FP, FN) 上的指标
    参数说明：
      - tmax: 最大迭代次数
      - size: 种群大小
      - goal: 目标指标在 PSfitness 返回列表中的下标（0→accuracy，1→precision，2→recall，3→f1，4→FP，5→FN）
      - seed: 随机种子（用于 np.random 和 random），保证可复现性
    """
    # 固定随机种子
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    wd = x_train_df.shape[1]  # 特征总数
    # 初始化种群 X（size x wd），每个元素取值 [0,1) 的随机数
    X = np.random.rand(size, wd)

    # 初始化 fitness_list（population 中每个个体的当前最佳目标值，用于与新个体比较）
    fitness_list = [0.0] * size

    # 全局最优值记录
    best_global_value = 0.0
    best_global_vector = X[0].copy()

    # 迭代主循环
    for it in range(tmax):
        # 1. 变异
        new_X = variate(size, X, wd)

        # 2. 交叉
        X_cross = jiaocha(size, X, new_X, wd)

        # 3. 选择：比较 X 和 X_cross，得到新种群 X_new 和更新后的 fitness_list
        X, fitness_list = selection(X, X_cross, size, wd,
                                     x_train_df, x_test_df, y_train_series, y_test_series,
                                     model_name, goal, fitness_list)

        # 4. 更新全局最优
        #    找出当前种群的最优索引
        idx_best = int(np.argmax(fitness_list))
        #    计算该向量的所有指标
        cur_vals = PSfitness_func(X[idx_best], wd,
                                  x_train_df, x_test_df,
                                  y_train_series, y_test_series,
                                  model_name)
        #    如果自己跑出来的当前 best 值 > 全局 best，则更新
        if cur_vals[goal] > best_global_value:
            best_global_value = cur_vals[goal]
            best_global_vector = X[idx_best].copy()

        # （可选）打印每次迭代的情况，可以注释掉以加快速度
        # metrics_str = f"Iter {it+1}/{tmax} | Acc:{cur_vals[0]:.4f} Pre:{cur_vals[1]:.4f} Rec:{cur_vals[2]:.4f} F1:{cur_vals[3]:.4f}"
        # print(f"[{model_name.upper()}] {metrics_str}")

    # 最终全局最优子集对应的所有指标
    best_metrics = PSfitness_func(best_global_vector, wd,
                                  x_train_df, x_test_df,
                                  y_train_series, y_test_series,
                                  model_name)
    return best_global_vector, best_metrics


def main():
    # ===== 1. 数据加载 =====
    # 请根据实际路径修改：
    x_train = pd.read_csv(r'D:\数据集\OnlyF\china4\x_train.csv')
    x_test  = pd.read_csv(r'D:\数据集\OnlyF\china4\x_test.csv')
    y_train = pd.read_csv(r'D:\数据集\OnlyF\china4\y_train.csv').squeeze()
    y_test  = pd.read_csv(r'D:\数据集\OnlyF\china4\y_test.csv').squeeze()

    # ===== 2. 模型列表 & 结果容器 =====
    model_list = ['catboost', 'gbdt', 'lgbm', 'tree', 'xgb']
    all_records = []

    # 对每个分类器，做 10 次独立重复实验
    for model_name in model_list:
        print(f"\n========== 开始模型：{model_name.upper()} ==========")
        for run_idx in range(1, 11):
            # 只以 Accuracy（goal=0）作为目标；如要改用 F1，请改成 goal=3
            best_vec, best_metrics = DE_run_one(
                x_train, x_test, y_train, y_test,
                model_name=model_name,
                tmax=50, size=20, goal=0
            )

            # best_metrics = [accuracy, precision, recall, f1, FP_rate, FN_rate]
            acc, pre, rec, f1_v, _, _ = best_metrics
            print(f"[{model_name.upper()}] Run {run_idx} 最优 → "
                  f"Acc: {acc:.4f}, Pre: {pre:.4f}, Rec: {rec:.4f}, F1: {f1_v:.4f}")

            # 将本次实验结果存入列表
            all_records.append({
                'Model': model_name,
                'Run': run_idx,
                'Accuracy': acc,
                'Precision': pre,
                'Recall': rec,
                'F1': f1_v
            })

    # ===== 3. 将结果写入 CSV =====
    df_all = pd.DataFrame(all_records, columns=['Model', 'Run', 'Accuracy', 'Precision', 'Recall', 'F1'])
    output_path = r'D:\result\china4\DE.csv'
    df_all.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n已将所有模型的 10 次 DE 运行指标写入：{output_path}")


if __name__ == "__main__":
    main()
