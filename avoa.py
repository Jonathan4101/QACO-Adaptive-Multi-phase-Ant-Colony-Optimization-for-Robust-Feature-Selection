import time
import numpy as np
import pandas as pd
import random
from tqdm import tqdm
import warnings

# 分类器相关
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn import tree as dtree
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import catboost as cb

warnings.filterwarnings("ignore")


def get_classifier(model_name):
    """
    根据模型名称返回对应分类器实例。
    """
    if model_name == "catboost":
        return cb.CatBoostClassifier(
            iterations=21,
            learning_rate=0.123,
            random_state=1,
            verbose=False
        )
    elif model_name == "gbdt":
        return GradientBoostingClassifier(
            learning_rate=0.123,
            n_estimators=21,
            min_samples_leaf=60,
            subsample=0.7,
            random_state=1
        )
    elif model_name == "lgb":
        return LGBMClassifier(
            n_estimators=21,
            max_depth=7,
            learning_rate=0.1,
            num_leaves=50,
            random_state=1
        )
    elif model_name == "tree":
        return dtree.DecisionTreeClassifier()
    elif model_name == "xgb":
        return XGBClassifier(
            n_estimators=21,
            learning_rate=0.1,
            random_state=1,
            eval_metric='error'
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")


def PSfit_func(x_train, x_test, y_train, y_test, model_name):
    """
    训练并评估分类器，同时剔除常量特征，避免 CatBoost 报错。
    """
    # 先剔除常量特征
    non_const = [c for c in x_train.columns if x_train[c].nunique() > 1]
    x_train = x_train[non_const]
    x_test = x_test[non_const]

    # 如果没有剩余特征，直接返回 0
    if x_train.shape[1] == 0:
        return 0, 0, 0, 0, 0, 0

    clf = get_classifier(model_name)
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    total = cm.sum()
    FP = cm[0, 1] / total
    FN = cm[1, 0] / total
    pre = precision_score(y_test, y_pred, average='macro')
    rec = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')
    return acc, FP, FN, pre, rec, f1


def PSfitness_func(X_vec, wd, x_train, x_test, y_train, y_test, model_name):
    """
    将连续向量映射为二进制特征子集，调用 PSfit_func。
    """
    cols = x_train.columns.tolist()
    selected = [cols[i] for i in range(wd) if X_vec[i] >= 0.5]
    if not selected:
        return [0, 0, 0, 0, 0, 0]

    sub_xtr = x_train[selected]
    sub_xte = x_test[selected]
    acc, FP, FN, pre, rec, f1 = PSfit_func(sub_xtr, sub_xte, y_train, y_test, model_name)
    # 返回顺序：[accuracy, precision, recall, f1, FP, FN]
    return [acc, pre, rec, f1, FP, FN]




def fitness(pop, wd, x_train, x_test, y_train, y_test, goal_index, model_name):
    """
    对种群 pop（形状 [size, wd]）逐个体调用 PSfitness_func，返回一个列表，
    其中每个元素是该个体在 goal_index 位置的指标值。例如 goal_index=0 表示 accuracy。
    """
    fitn = []
    for i in range(len(pop)):
        metrics = PSfitness_func(
            pop[i], wd, x_train, x_test, y_train, y_test, model_name
        )
        fitn.append(metrics[goal_index])
    return fitn


def avoa_single_run(x_train, x_test, y_train, y_test, seed=None, model_name="catboost"):
    """
    单次 AVOA 运行，针对一个 model_name（如 "catboost"），
    随机初始化种群，跑 tmax 代，返回最优向量 bestX 和对应指标 final_metrics。
    final_metrics = [accuracy, precision, recall, f1, FP, FN]
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    size = 20                # 种群规模
    tmax = 50                # 最大迭代次数
    wd = x_train.shape[1]    # 特征维度
    goal = 0                 # 目标：0 表示 accuracy

    # 1. 初始化种群（每个个体是 [0,1]^wd）
    X = np.random.rand(size, wd)
    # 2. 计算初代适应度
    fitn = fitness(X, wd, x_train, x_test, y_train, y_test, goal, model_name)
    bestf = max(fitn)
    best_idx = fitn.index(bestf)
    bestX = X[best_idx].copy()

    # 找第二优（用于食鹰算法中的比较）
    sorted_indices = sorted(range(size), key=lambda i: fitn[i], reverse=True)
    second_idx = sorted_indices[1] if len(sorted_indices) >= 2 else best_idx
    secondX = X[second_idx].copy()

    # 3. 迭代更新
    for _ in range(tmax):
        for i in range(size):
            z = random.random()
            K = random.random()
            t_i = random.random()  # “觅食时间”

            # 饥饿因子 F
            F = (2 * K + 1) * z * (1 - (t_i / tmax)) + t_i

            # 随机选参考向量 R（bestX 或 secondX）
            R = bestX.copy() if random.random() < 0.5 else secondX.copy()
            P = X[i].copy()

            if F > 1:
                # 探索阶段
                if random.random() < 0.5:
                    D = np.abs(np.random.rand(wd) * R - P)
                    X_new = R - D * F
                else:
                    K2 = random.random()
                    K3 = random.random()
                    # u=1.0, l=0.0
                    X_new = R - F + K2 * ((1.0 - 0.0) * K3 + 0.0)
            else:
                # 开发阶段
                P1 = random.random()
                P2 = random.random()
                D = np.abs(np.random.rand(wd) * R - P)
                if P1 >= P2:
                    X_new = R - D * F
                else:
                    d_t = R - P
                    X_new = D * (F + K) - d_t

            # 截断到 [0,1]
            X[i] = np.clip(X_new, 0.0, 1.0)

        # 更新适应度
        fitn = fitness(X, wd, x_train, x_test, y_train, y_test, goal, model_name)
        current_bestf = max(fitn)
        current_best_idx = fitn.index(current_bestf)

        if current_bestf > bestf:
            bestf = current_bestf
            bestX = X[current_best_idx].copy()

        sorted_indices = sorted(range(size), key=lambda i: fitn[i], reverse=True)
        second_idx = sorted_indices[1] if len(sorted_indices) >= 2 else current_best_idx
        secondX = X[second_idx].copy()

    # 4. 迭代结束后，用最优 bestX 计算最终指标
    final_metrics = PSfitness_func(bestX, wd, x_train, x_test, y_train, y_test, model_name)
    return bestX, final_metrics  # [accuracy, precision, recall, f1, FP, FN]


def avoa_all_models(x_train, x_test, y_train, y_test,
                    runs=10, model_list=None, output_csv="AVOA_all_models_results.csv"):
    """
    针对 model_list 中每个 model_name，都做 runs 次 avoa_single_run。
    最后将所有模型 + 所有 run 的结果，写到一个 CSV 里。
    output_csv：比如 "AVOA_all_models_results.csv"。
    """
    if model_list is None:
        model_list = ["catboost", "gbdt", "lgb", "tree", "xgb"]

    all_records = []
    for model_name in model_list:
        for run_idx in range(1, runs + 1):
            start_time = time.time()
            _, metrics = avoa_single_run(
                x_train, x_test, y_train, y_test, model_name=model_name
            )
            elapsed = time.time() - start_time

            acc, pre, rec, f1, FP, FN = metrics
            print(f"[{model_name}] Run {run_idx}/{runs} — "
                  f"Accuracy: {acc:.4f}, Precision: {pre:.4f}, Recall: {rec:.4f}, F1: {f1:.4f} "
                  f"(Elapsed: {elapsed:.2f}s)")

            all_records.append({
                "Model": model_name,
                "Run": run_idx,
                "Accuracy": acc,
                "Precision": pre,
                "Recall": rec,
                "F1": f1
            })

    # 将所有实验结果写到同一个 DataFrame
    df_all = pd.DataFrame(all_records, columns=[
        "Model", "Run", "Accuracy", "Precision", "Recall", "F1"
    ])
    df_all.to_csv(output_csv, index=False)
    print(f"\n所有模型的 {runs} 次实验结果已汇总并保存至：{output_csv}")


if __name__ == "__main__":
    # —— 1. 统一读取数据 —— #
    x_train = pd.read_csv(r'D:\数据集\OnlyF\china4\x_train.csv')
    x_test  = pd.read_csv(r'D:\数据集\OnlyF\china4\x_test.csv')
    y_train = pd.read_csv(r'D:\数据集\OnlyF\china4\y_train.csv').squeeze()
    y_test  = pd.read_csv(r'D:\数据集\OnlyF\china4\y_test.csv').squeeze()

    # —— 2. 指定要跑的模型列表，以及最终单一输出文件名 —— #
    models_to_run = ["catboost", "gbdt", "lgb", "tree", "xgb"]
    output_filename = R"D:\result\china4\AVOA.csv"

    avoa_all_models(
        x_train, x_test, y_train, y_test,
        runs=10,
        model_list=models_to_run,
        output_csv=output_filename
    )
