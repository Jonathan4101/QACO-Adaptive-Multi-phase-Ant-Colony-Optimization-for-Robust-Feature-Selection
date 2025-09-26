import time
import copy
import random

import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from catboost import CatBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from lightgbm import LGBMClassifier
from sklearn import tree as sktree
from xgboost import XGBClassifier

# ----------------------------
# 1. 通用分类器构造函数
# ----------------------------
def get_classifier(model_name):
    """
    根据 model_name 返回对应的分类器实例。
    支持：'catboost', 'gbdt', 'lgbm', 'tree', 'xgb'
    """
    if model_name == 'catboost':
        return CatBoostClassifier(
            iterations=21,
            learning_rate=0.123,
            random_state=1,
            verbose=False
        )
    elif model_name == 'gbdt':
        return GradientBoostingClassifier(
            learning_rate=0.123,
            n_estimators=21,
            min_samples_leaf=60,
            subsample=0.7,
            random_state=1
        )
    elif model_name == 'lgbm':
        return LGBMClassifier(
            n_estimators=21,
            max_depth=7,
            learning_rate=0.01,
            num_leaves=50,
            random_state=1
        )
    elif model_name == 'tree':
        return sktree.DecisionTreeClassifier(random_state=1)
    elif model_name == 'xgb':
        return XGBClassifier(
            n_estimators=21,
            learning_rate=0.1,
            random_state=1,
            use_label_encoder=False,
            eval_metric="error"
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")


# ----------------------------
# 2. 计算单个特征子集指标函数
# ----------------------------
def PSfit_general(x_train_sel, x_test_sel, y_train, y_test, model_name):
    """
    给定选中特征后的训练/测试集，以及 classifier 名称，训练并评估模型。
    返回六项指标：[accuracy, precision, recall, f1, FP_rate, FN_rate]
    """
    # 如果没有任何特征被选中
    if x_train_sel.shape[1] == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    clf = get_classifier(model_name)
    clf.fit(x_train_sel, y_train)
    y_pred = clf.predict(x_test_sel)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)

    # 混淆矩阵，二分类场景
    cm = confusion_matrix(y_test, y_pred)
    total = cm.sum() if cm.size > 0 else 0
    if total > 0:
        # 假设标签集中只有 0/1 两类
        tn = cm[0, 0] if cm.shape == (2, 2) else 0
        fp = cm[0, 1] if cm.shape == (2, 2) else 0
        fn = cm[1, 0] if cm.shape == (2, 2) else 0
        tp = cm[1, 1] if cm.shape == (2, 2) else 0
        FP_rate = fp / total
        FN_rate = fn / total
    else:
        FP_rate = 0.0
        FN_rate = 0.0

    # Macro-average Precision / Recall / F1
    pre = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

    return [acc, pre, rec, f1, FP_rate, FN_rate]


def PSfitness_general(X_vec, wd, x_train, x_test, y_train, y_test, model_name, threshold=0.5):
    """
    根据二值向量 X_vec（长度 wd），选取对应列重新构造 pandas DataFrame
    并调用 PSfit_general 计算指标，返回 [acc, pre, rec, f1, FP, FN]
    """
    columns = x_train.columns.tolist()
    # 构建选中特征列表
    selected_cols = [columns[i] for i in range(wd) if X_vec[i] >= threshold]
    if not selected_cols:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    x_tr_sel = x_train[selected_cols].copy()
    x_te_sel = x_test[selected_cols].copy()

    return PSfit_general(x_tr_sel, x_te_sel, y_train, y_test, model_name)


# ----------------------------
# 3. 遗传算子：交叉与变异
# ----------------------------
def jiaohuan(father, mother, cross_point, wd):
    """
    单点交叉：对 indices <= cross_point 来自 father，其余来自 mother
    father, mother: 长度为 wd 的二值 numpy.ndarray
    cross_point: int
    返回新的 child（numpy.ndarray）
    """
    child = np.zeros(wd, dtype=int)
    for i in range(wd):
        if i <= cross_point:
            child[i] = father[i]
        else:
            child[i] = mother[i]
    return child


def mutate(child, mutation_rate=0.05):
    """
    以 mutation_rate 的概率随机翻转 child 中 6 个基因的位置
    child: 长度为 wd 的二值 numpy.ndarray
    """
    wd = len(child)
    if np.random.rand() < mutation_rate:
        # 随机选 6 个位置进行翻转
        mutate_indices = np.random.choice(wd, size=6, replace=False)
        for idx in mutate_indices:
            child[idx] = 1 - child[idx]
    return child


# ----------------------------
# 4. 单次 GA 运行函数
# ----------------------------
def run_ga(
    x_train, x_test, y_train, y_test,
    model_name,
    pop_size=20,
    max_iter=50,
    crossover_rate=0.8,
    mutation_rate=0.05,
    threshold=0.5,
    seed=None
):
    """
    使用遗传算法进行特征选择：对给定模型 model_name
    - x_train, x_test: pandas.DataFrame（完整特征）
    - y_train, y_test: pandas.Series
    - seed: 随机种子，用于可复现
    返回：best_vector（二值 numpy.ndarray）和对应 best_metrics ([acc, pre, rec, f1, FP, FN])
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    wd = x_train.shape[1]

    # 1) 初始化种群：pop_size 个个体，每个个体长度为 wd 的二值向量
    pop = np.random.randint(0, 2, size=(pop_size, wd), dtype=int)

    # 2) 计算初代适应度
    fitness_vals = []
    for i in range(pop_size):
        metrics = PSfitness_general(pop[i], wd, x_train, x_test, y_train, y_test, model_name, threshold)
        # 以 Accuracy (索引 0) 作为适应度值
        fitness_vals.append(metrics[0])

    best_idx = int(np.argmax(fitness_vals))
    best_vector = pop[best_idx].copy()
    best_metrics = PSfitness_general(best_vector, wd, x_train, x_test, y_train, y_test, model_name, threshold)

    # 3) 迭代过程
    for gen in range(max_iter):
        # 3.1) 产生子代
        children = []
        while len(children) < pop_size:
            # 随机选择两个父本
            p1_idx = np.random.randint(0, pop_size)
            p2_idx = np.random.randint(0, pop_size)
            father = pop[p1_idx]
            mother = pop[p2_idx]

            # 交叉
            if np.random.rand() < crossover_rate:
                cross_pt = np.random.randint(0, wd)
                child = jiaohuan(father, mother, cross_pt, wd)
            else:
                child = father.copy()

            # 变异
            child = mutate(child, mutation_rate)

            children.append(child)

        children = np.array(children, dtype=int)

        # 3.2) 合并父代与子代，共 2*pop_size 个个体，计算其适应度，并选出前 pop_size 个
        combined = np.vstack((pop, children))  # 形状 (2*pop_size, wd)
        combined_fitness = []
        for i in range(2 * pop_size):
            metrics_i = PSfitness_general(
                combined[i],
                wd, x_train, x_test, y_train, y_test, model_name, threshold
            )
            combined_fitness.append(metrics_i[0])  # 只看 Accuracy

        # 按照适应度从大到小排序，保留前 pop_size 个
        sorted_indices = np.argsort(combined_fitness)[::-1]
        top_indices = sorted_indices[:pop_size]
        pop = combined[top_indices]

        # 更新 best_vector 与 best_metrics
        current_best_idx = top_indices[0]
        current_best_vector = combined[current_best_idx]
        current_best_metrics = PSfitness_general(
            current_best_vector,
            wd, x_train, x_test, y_train, y_test, model_name, threshold
        )
        if current_best_metrics[0] > best_metrics[0]:
            best_metrics = current_best_metrics.copy()
            best_vector = current_best_vector.copy()

        # （可选）打印每代最优情况
        # print(f"[{model_name.upper()}][Gen {gen+1}/{max_iter}] "
        #       f"Acc: {best_metrics[0]:.4f}, Pre: {best_metrics[1]:.4f}, "
        #       f"Rec: {best_metrics[2]:.4f}, F1: {best_metrics[3]:.4f}, "
        #       f"FP: {best_metrics[4]:.4f}, FN: {best_metrics[5]:.4f}")

    return best_vector, best_metrics


# ----------------------------
# 5. 主函数：对多个分类器做 10 次独立运行
# ----------------------------
def main():
    # ------- 1. 配置 -------
    model_list = ['catboost', 'gbdt', 'lgbm', 'tree', 'xgb']

    # 读取训练/测试数据（按需修改文件路径）
    x_train = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\x_train.csv')
    x_test  = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\x_test.csv')
    y_train = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\y_train.csv').squeeze()
    y_test  = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\y_test.csv').squeeze()
    wd = x_train.shape[1]

    # 用于汇总所有实验记录
    all_records = []

    # ------- 2. 对每个分类器做 10 次独立 GA 实验 -------
    for model_name in model_list:
        print(f"\n========== 开始模型：{model_name.upper()} ==========")
        for run_idx in range(1, 11):
          # 运行遗传算法，得到最佳特征向量和对应的六项指标
            best_vector, best_metrics = run_ga(
                x_train, x_test, y_train, y_test,
                model_name=model_name,
                pop_size=20,
                max_iter=50,
                crossover_rate=0.8,
                mutation_rate=0.05,
                threshold=0.5,
            )
            # best_metrics = [acc, pre, rec, f1, FP, FN]
            acc, pre, rec, f1_v, fp_v, fn_v = best_metrics

            # 打印本次运行最优结果
            print(f"[{model_name.upper()}] Run {run_idx} 最优 → "
                  f"Acc: {acc:.4f}, Pre: {pre:.4f}, Rec: {rec:.4f}, F1: {f1_v:.4f}")

            # 将二值化 best_vector 转为 "选中特征列名" 列表
            selected_feats = [col for idx, col in enumerate(x_train.columns) if best_vector[idx] >= 0.5]

            # 记录本次运行的信息
            all_records.append({
                'Model': model_name,
                'Run': run_idx,
                'Accuracy': acc,
                'Precision': pre,
                'Recall': rec,
                'F1': f1_v,

            })

    # ------- 3. 保存所有模型的 10 次运行结果到 CSV -------
    df_all = pd.DataFrame(
        all_records,
        columns=[
            'Model', 'Run',
            'Accuracy', 'Precision', 'Recall', 'F1',
        ]
    )
    output_path = r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\GA.csv'
    df_all.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n已将所有模型的 10 次运行结果写入：{output_path}")


if __name__ == "__main__":
    main()
