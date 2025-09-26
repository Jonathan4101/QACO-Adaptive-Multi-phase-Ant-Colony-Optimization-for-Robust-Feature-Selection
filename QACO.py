import pdb

import numpy as np
import pandas as pd
import warnings
import math
import random
from tqdm import tqdm

# 分类器
import catboost as cb
from sklearn.ensemble import GradientBoostingClassifier
from lightgbm import LGBMClassifier
from sklearn import tree
from xgboost import XGBClassifier

# 评估指标
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

warnings.filterwarnings("ignore")


def get_classifier(model_name):
    """
    根据模型名称返回对应分类器实例，并初始化超参数
    支持：'catboost','gbdt','lgb','tree','xgb'
    """
    if model_name == 'catboost':
        return cb.CatBoostClassifier(
            iterations=21, learning_rate=0.123,
            random_state=1, verbose=False
        )
    elif model_name == 'gbdt':
        return GradientBoostingClassifier(
            learning_rate=0.123, n_estimators=21,
            min_samples_leaf=60, subsample=0.7,
            random_state=1
        )
    elif model_name == 'lgb':
        return LGBMClassifier(
            n_estimators=21, max_depth=7,
            learning_rate=0.1, num_leaves=50,
            random_state=1
        )
    elif model_name == 'tree':
        return tree.DecisionTreeClassifier(random_state=1)
    elif model_name == 'xgb':
        return XGBClassifier(
            n_estimators=21, learning_rate=0.1,
            random_state=1, eval_metric='error',
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")


def PSfit_func(x_train, x_test, y_train, y_test, model_name):
    if x_train.shape[1] == 0:
        return 0, 0, 0, 0, 0, 0
    clf = get_classifier(model_name)
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    total = cm.sum()
    FP = cm[0,1] / total if total > 0 else 0
    FN = cm[1,0] / total if total > 0 else 0
    pre = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    return acc, FP, FN, pre, rec, f1


def PSfitness_func(sol_vec, wd, x_train, x_test, y_train, y_test, model_name):
    cols = x_train.columns.tolist()
    selected = [cols[i] for i in range(wd) if sol_vec[i] == 1]
    if not selected:
        return [0, 0, 0, 0, 0, 0]
    x_tr = x_train[selected].copy()
    x_te = x_test[selected].copy()
    return list(PSfit_func(x_tr, x_te, y_train, y_test, model_name))


def size_update(old_size, t, T):
    if t <= 0.3 * T:
        return old_size
    elif t <= 0.8 * T:
        growth = math.ceil(math.log(T, 4) - math.log(max(t,1), 4)-0.5)
        return old_size + growth
    else:
        return max(old_size - 1, 1)


def xxsupdate(pheromone, size, colony, fitness_list, rho=0.1):
    new_ph = pheromone.copy().astype(float)
    wd = new_ph.shape[1]
    for i in range(wd):
        contrib = sum(fitness_list[j] * colony[j, i] for j in range(size))
        new_ph[0, i] = (1 - rho) * new_ph[0, i] + rho * contrib
    total = new_ph.sum()
    return (new_ph / total) if total > 0 else np.ones_like(new_ph) / wd


def pjisuan(pheromone, rebellious, alpha=2, beta=3, eps=1e-8):
    # 信息素和叛逆度融合概率
    pher = np.clip(pheromone.flatten(), eps, None)
    reb  = np.clip(rebellious.flatten(), eps, None)
    log_score = beta * np.log(pher) + alpha * np.log(reb)
    max_log = np.max(log_score)
    exp_score = np.exp(log_score - max_log)
    return (exp_score / exp_score.sum()) if exp_score.sum() > 0 else np.ones_like(exp_score) / len(exp_score)


def perturb_solution(sol_vec, prob):
    wd = len(sol_vec)
    flip = np.random.rand(wd) < prob
    new_sol = sol_vec.copy()
    new_sol[flip] = 1 - new_sol[flip]
    return new_sol


def nuodate(rebellious, colony, best_solution, t, mode='all'):
    new_reb = rebellious.copy().astype(float)
    wd = new_reb.shape[1]
    if mode == 'all':
        sum_col = colony.sum(axis=0)
        new_reb[0, :] = (sum_col + t * rebellious[0, :]) / (t + 1)
    else:
        new_reb[0, :] = (best_solution.flatten() + t * rebellious[0, :]) / (t + 1)
    return new_reb


def update_solution(sol_vec, pheromone, rebellious, t, T, wd, best_solution):
    """
    根据迭代阶段，对当前解的部分位进行扰动：
      - 阶段1 (t <= 0.3T)：最多扰动 20% 位
      - 阶段2 (0.3T < t <= 0.8T)：固定叛逆度最高 10%，其余最多扰动 10%
      - 阶段3 (t > 0.8T)：固定与最优解相同位，其余最多扰动 10%
    """
    # 保证一维
    pher = pheromone.flatten() if hasattr(pheromone, "flatten") else pheromone
    reb  = rebellious.flatten() if hasattr(rebellious, "flatten") else rebellious
    # 融合概率
    p = pjisuan(pher.reshape(1, wd), reb.reshape(1, wd))

    # --- 阶段 1：纯轮盘赌基础上扰动最多 20% ---
    if t <= 0.3 * T:
        max_flip = max(1, int(0.2 * wd))
        weights = (1 - p)
        weights = weights / weights.sum() if weights.sum() > 0 else np.ones_like(weights) / wd
        flips = np.random.choice(wd, size=max_flip, replace=False, p=weights)
        new_sol = sol_vec.copy()
        new_sol[flips] = 1 - new_sol[flips]
        return new_sol

    # --- 阶段 2：固定 top-10%，其余扰动最多 10% ---
    elif t <= 0.8 * T:
        new_sol = sol_vec.copy()
        # 固定叛逆度最高的10%
        top_k = min(5, int(0.1 * wd))
        top_idxs = np.argsort(reb)[::-1][:top_k]
        new_sol[top_idxs] = 1
        # 灵活特征
        flex = np.array([i for i in range(wd) if i not in top_idxs])
        m = len(flex)
        if m > 0:
            max_flip = max(1, int(0.2 * m))
            weights = (1 - p[flex])
            weights = weights / weights.sum() if weights.sum() > 0 else np.ones(m) / m
            flips_rel = np.random.choice(m, size=max_flip, replace=False, p=weights)
            flips = flex[flips_rel]
            new_sol[flips] = 1 - new_sol[flips]
        return new_sol

    # --- 阶段 3：固定与最优解相同位，其余扰动最多 10% ---
    else:
        new_sol = sol_vec.copy()
        diff = np.where(sol_vec != best_solution.flatten())[0]
        m = len(diff)
        if m > 0:
            max_flip = max(1, int(0.2 * m))
            weights = (1 - p[diff])
            weights = weights / weights.sum() if weights.sum() > 0 else np.ones(m) / m
            flips_rel = np.random.choice(m, size=max_flip, replace=False, p=weights)
            flips = diff[flips_rel]
            new_sol[flips] = 1 - new_sol[flips]
        return new_sol


def ACO_single_run(x_train, x_test, y_train, y_test,
                   model_name, iter_max=100, size=20,
                   rebel_mode='all'):
    wd = x_train.shape[1]
    pheromone = np.ones((1, wd)) / wd
    rebellious = np.zeros((1, wd))
    best_metrics = [0, 0, 0, 0, 0, 0]
    best_solution = np.zeros((1, wd), dtype=int)

    # 初始化种群
    colony = np.random.randint(0, 2, size=(size, wd))
    fitness = []
    for j in range(size):
        m = PSfitness_func(colony[j], wd, x_train, x_test, y_train, y_test, model_name)
        fitness.append(m[0])
        if m[0] > best_metrics[0]:
            best_metrics = m.copy()
            best_solution = colony[j].reshape(1, wd).copy()

    # 迭代
    for t in range(1, iter_max + 1):
        # 动态调整种群规模
        new_size = size_update(size, t, iter_max)
        if new_size > size:
            extra = np.tile(best_solution, (new_size - size, 1))
            colony = np.vstack([colony, extra])
            fitness += [best_metrics[0]] * (new_size - size)
        elif new_size < size:
            worst_idx = sorted(range(size), key=lambda i: fitness[i])[:size - new_size]
            colony = np.delete(colony, worst_idx, axis=0)
            fitness = [fit for idx, fit in enumerate(fitness) if idx not in worst_idx]
        size = new_size

        rebellious = nuodate(rebellious, colony, best_solution, t, mode=rebel_mode)
        pheromone = xxsupdate(pheromone, size, colony, fitness)

        # 更新每个个体
        for j in range(size):
            colony[j] = update_solution(colony[j], pheromone, rebellious, t, iter_max, wd, best_solution)

        # 评估并更新最优解
        fitness = []
        for j in range(size):
            m = PSfitness_func(colony[j], wd, x_train, x_test, y_train, y_test, model_name)
            fitness.append(m[0])
            if m[0] > best_metrics[0]:
                best_metrics = m.copy()
                best_solution = colony[j].reshape(1, wd).copy()

        print(f"[{model_name}] Iter {t}/{iter_max} — Accuracy: {best_metrics[0]:.4f}, "
              f"Precision: {best_metrics[3]:.4f}, Recall: {best_metrics[4]:.4f}, F1: {best_metrics[5]:.4f}")

    return best_solution, best_metrics


if __name__ == "__main__":
    # 读取数据
    x_train = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_2\x_train.csv')
    x_test  = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_2\x_test.csv')
    y_train = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_2\y_train.csv').squeeze()
    y_test  = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_2\y_test.csv').squeeze()

    classifiers = ['catboost', 'gbdt', 'lgb', 'tree', 'xgb']
    # classifiers =['lgb','xgb']
    all_results = []
    for clf in classifiers:
        print(f"\n=== Classifier: {clf} ===")
        for run in range(1, 11):
            print(f"--- Run {run} ---")
            _, best_m = ACO_single_run(
                x_train, x_test, y_train, y_test,
                clf, iter_max=100, size=20,
                rebel_mode='all'
            )
            all_results.append({
                'Classifier': clf,
                'Run': run,
                'Accuracy': best_m[0],
                'Precision': best_m[3],
                'Recall': best_m[4],
                'F1': best_m[5]
            })

    # 保存结果
    df = pd.DataFrame(all_results)
    df.to_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_2\qACO.csv', index=False, encoding='utf-8-sig')
    print("所有结果已保存至 qACO.csv")
