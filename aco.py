import numpy as np
import pandas as pd
import warnings
import math
import copy
from tqdm import tqdm

# Classifiers
import catboost as cb
from sklearn.ensemble import GradientBoostingClassifier
from lightgbm import LGBMClassifier
from sklearn import tree
from xgboost import XGBClassifier

# Metrics
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

warnings.filterwarnings("ignore")


def PSfit_func(x_train, x_test, y_train, y_test, classifier_name):
    """
    给定已筛选的特征子集，用指定的分类器训练并返回：
    (accuracy, FP_rate, FN_rate, precision, recall, f1)
    """
    if x_train.shape[1] == 0:
        return 0, 0, 0, 0, 0, 0

    # 选择分类器
    if classifier_name == 'catboost':
        model = cb.CatBoostClassifier(iterations=21, learning_rate=0.123,
                                      random_state=1, verbose=False)
    elif classifier_name == 'gbdt':
        model = GradientBoostingClassifier(learning_rate=0.123, n_estimators=21,
                                           min_samples_leaf=60, subsample=0.7,
                                           random_state=1)
    elif classifier_name == 'lgb':
        model = LGBMClassifier(n_estimators=21, max_depth=7,
                               learning_rate=0.1, num_leaves=50,
                               random_state=1)
    elif classifier_name == 'tree':
        model = tree.DecisionTreeClassifier(random_state=1)
    elif classifier_name == 'xgb':
        model = XGBClassifier(n_estimators=21, learning_rate=0.1,
                              random_state=1, eval_metric='error',
                              use_label_encoder=False)
    else:
        raise ValueError(f"未知分类器: {classifier_name}")

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    total = cm.sum()
    FP = cm[0, 1] / total if total > 0 else 0
    FN = cm[1, 0] / total if total > 0 else 0

    pre = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    return acc, FP, FN, pre, rec, f1


def PSfitness_func(sol_vec, wd, x_train, x_test, y_train, y_test, classifier_name):
    """
    将 sol_vec 作为特征掩码，计算该子集的性能指标。
    返回 [accuracy, precision, recall, f1, FP_rate, FN_rate]。
    """
    cols = x_train.columns.tolist()
    selected = [cols[i] for i in range(wd) if sol_vec[i] == 1]
    if not selected:
        return [0, 0, 0, 0, 0, 0]

    x_tr = x_train[selected]
    x_te = x_test[selected]
    acc, FP, FN, pre, rec, f1 = PSfit_func(
        x_tr, x_te, y_train, y_test, classifier_name
    )
    return [acc, pre, rec, f1, FP, FN]


def xxsupdate(pheromone, size, colony, fitness_list, rho=0.1):
    """
    信息素蒸发与增强
    """
    new_ph = pheromone.copy().astype(float)
    wd = new_ph.shape[1]

    for i in range(wd):
        contrib = sum(fitness_list[j] * colony[j, i] for j in range(size))
        new_ph[0, i] = (1 - rho) * new_ph[0, i] + rho * contrib

    total = new_ph.sum()
    if total > 0:
        new_ph /= total
    return new_ph


def pjisuan(pheromone, rebellious, alpha=2, beta=3, eps=1e-8):
    """
    乘积融合 + 对数-归一化以防溢出：
      score_i = β·log(pheromone_i) + α·log(rebellious_i)
      p_i = exp(score_i - max_score) / Σ exp(score_j - max_score)
    """
    pher = np.clip(pheromone.flatten(), eps, None)
    reb  = np.clip(rebellious.flatten(), eps, None)

    log_score = beta * np.log(pher) + alpha * np.log(reb)
    max_log   = np.max(log_score)
    exp_score = np.exp(log_score - max_log)

    if exp_score.sum() > 0:
        return exp_score / exp_score.sum()
    else:
        return np.ones_like(exp_score) / len(exp_score)


def Xshengc(pheromone, rebellious, size, wd):
    """
    按概率一次性为每只蚂蚁生成一个特征子集（伯努利试验）。
    """
    p = pjisuan(pheromone, rebellious)
    # 对每个特征做独立伯努利试验
    return (np.random.rand(size, wd) < p).astype(int)


def perturb_solution(sol_vec, prob, keep_ratio=0.9):
    """
    对 sol_vec 做“掩码固定+翻转”扰动：
     - 有放回地按 prob 抽取 keep_ratio*wd 个特征索引固定不动
     - 对其余索引执行二值翻转
    """
    wd = len(sol_vec)
    keep_num = max(1, int(keep_ratio * wd))
    keep_idx = np.random.choice(wd, size=keep_num, replace=False, p=prob)
    new_sol = sol_vec.copy()
    flip_idx = [i for i in range(wd) if i not in keep_idx]
    new_sol[flip_idx] = 1 - new_sol[flip_idx]
    return new_sol


def nuodate(rebellious, colony, best_solution, t, mode='all'):
    """
    叛逆矩阵更新：
     - mode='all': 使用所有蚂蚁平均行为
     - mode='best': 仅用迭代最优解行为（0/1 向量）
    """
    new_reb = rebellious.copy().astype(float)
    wd = new_reb.shape[1]

    if mode == 'all':
        sum_col = colony.sum(axis=0)
        new_reb[0, :] = (sum_col + t * rebellious[0, :]) / (t + 1)
    elif mode == 'best':
        new_reb[0, :] = (best_solution.flatten() + t * rebellious[0, :]) / (t + 1)
    else:
        raise ValueError("mode must be 'all' or 'best'")

    return new_reb


def ACO_single_run(x_train, x_test, y_train, y_test,
                   classifier_name,
                   iter_max=50, size=20,
                   keep_ratio=0.5,
                   rebel_mode='all'):
    """
    单次 ACO 特征选择：
      - 乘积融合概率
      - 伯努利试验子集生成
      - 可选“掩码固定+翻转”扰动
      - 叛逆矩阵更新可选全量或精英
    返回：best_solution_vec (1×wd), best_metrics_all
    """
    wd = x_train.shape[1]
    pheromone = np.ones((1, wd)) / wd
    rebellious = np.zeros((1, wd))
    best_metrics = [0]*6
    best_solution = np.zeros((1, wd), dtype=int)

    # 初代随机种群
    colony = np.random.randint(0, 2, size=(size, wd))
    fitness = []
    for j in range(size):
        m = PSfitness_func(colony[j], wd, x_train, x_test,
                           y_train, y_test, classifier_name)
        fitness.append(m[0])
        if m[0] > best_metrics[0]:
            best_metrics = m.copy()
            best_solution = colony[j].reshape(1, wd).copy()

    # 迭代主循环
    for t in range(1, iter_max+1):
        # 更新叛逆矩阵
        rebellious = nuodate(rebellious, colony, best_solution, t, mode=rebel_mode)
        # 更新信息素
        pheromone = xxsupdate(pheromone, size, colony, fitness)
        # 生成新种群
        colony = Xshengc(pheromone, rebellious, size, wd)
        # 可选扰动
        prob = pjisuan(pheromone, rebellious)
        for j in range(size):
            colony[j] = perturb_solution(colony[j], prob, keep_ratio)

        # 评估并更新精英
        fitness = []
        for j in range(size):
            m = PSfitness_func(colony[j], wd, x_train, x_test,
                               y_train, y_test, classifier_name)
            fitness.append(m[0])
            if m[0] > best_metrics[0]:
                best_metrics = m.copy()
                best_solution = colony[j].reshape(1, wd).copy()

        print(f"[{classifier_name}] 迭代 {t}/{iter_max} — "
              f"Acc: {best_metrics[0]:.4f}, Prec: {best_metrics[1]:.4f}, "
              f"Rec: {best_metrics[2]:.4f}, F1: {best_metrics[3]:.4f}")

    return best_solution, best_metrics


if __name__ == "__main__":
    # ===== 数据加载 =====
    x_train = pd.read_csv(r'D:\数据集\OnlyF\china4\x_train.csv')
    x_test  = pd.read_csv(r'D:\数据集\OnlyF\china4\x_test.csv')
    y_train = pd.read_csv(
        r'D:\数据集\OnlyF\china4\y_train.csv'
    ).squeeze()
    y_test  = pd.read_csv(
        r'D:\数据集\OnlyF\china4\y_test.csv')

    classifiers = ['catboost', 'gbdt', 'lgb', 'tree', 'xgb']
    all_results = []

    for clf in classifiers:
        print(f"\n=== 分类器：{clf} ===")
        for run in range(1, 11):
            print(f"--- 运行 {run} ---")
            _, best_m = ACO_single_run(
                x_train, x_test, y_train, y_test,
                clf,
                iter_max=50, size=20,
                keep_ratio=0.5,
                rebel_mode='all'  # 或 'best'
            )
            all_results.append({
                'Classifier': clf,
                'Run': run,
                'Accuracy': best_m[0],
                'Precision': best_m[1],
                'Recall': best_m[2],
                'F1': best_m[3]
            })

    # 保存结果
    df = pd.DataFrame(all_results)
    df.to_csv(r'D:\result\china4\ACO.csv', index=False, encoding='utf-8-sig')
    print("所有结果已保存至 ACO.csv")
