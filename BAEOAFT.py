import numpy as np
import pandas as pd
import random
import copy
from tqdm import tqdm

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
from sklearn.neighbors import KNeighborsClassifier
from catboost import CatBoostClassifier, CatBoostError
from sklearn.ensemble import GradientBoostingClassifier
from lightgbm import LGBMClassifier
from sklearn import tree as sktree
from xgboost import XGBClassifier

# =========================
# 1. 辅助函数：分类器与适应度评估
# =========================

def get_classifier(model_name):
    """
    根据模型名称返回对应的分类器实例。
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
            learning_rate=0.1,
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
            eval_metric="error",
            use_label_encoder=False
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

def evaluate_subset(X_vec, x_train, x_test, y_train, y_test, model_name):
    """
    将连续向量 X_vec 二值化为 {0,1}，选出特征子集，
    丢弃常量列，训练分类器并返回 (accuracy, precision, recall, f1)。
    若没有可用特征或训练失败，则返回全零。
    """
    # S 型传递函数映射
    prob = 1.0 / (1.0 + np.exp(-X_vec))
    mask = (np.random.rand(len(X_vec)) < prob).astype(int)
    if mask.sum() == 0:
        return 0.0, 0.0, 0.0, 0.0

    selected_cols = x_train.columns[mask == 1]
    x_tr_sel = x_train[selected_cols].copy()
    x_te_sel = x_test[selected_cols].copy()

    # 丢弃所有常量列（zero variance）
    nunique = x_tr_sel.nunique()
    non_const = nunique[nunique > 1].index
    x_tr_sel = x_tr_sel[non_const]
    x_te_sel = x_te_sel[non_const]

    if x_tr_sel.shape[1] == 0:
        return 0.0, 0.0, 0.0, 0.0

    clf = get_classifier(model_name)
    try:
        clf.fit(x_tr_sel, y_train)
        y_pred = clf.predict(x_te_sel)
    except CatBoostError:
        return 0.0, 0.0, 0.0, 0.0
    except Exception:
        return 0.0, 0.0, 0.0, 0.0

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1   = f1_score(y_test, y_pred, average='macro', zero_division=0)

    return acc, prec, rec, f1

# =========================
# 2. BAEOAFT 算法实现（与原版一致）
# =========================

def initialize_population(n, d, lb, ub):
    X = np.random.uniform(lb, ub, size=(n, d))
    return X

def compute_ATD_APP(f_vals, K, t, T, b0=2.0, b1=0.1, d_const=0.1):
    kd = t / T
    base_Td = b0 * (1 - np.exp(-b1 * kd))
    base_Pp = b1 * b0 * np.exp(-b1 * kd)

    T_d_list, P_p_list = [], []
    for f in f_vals:
        if f < K:
            T_d_list.append(base_Td + d_const)
            P_p_list.append(base_Pp + d_const)
        else:
            T_d_list.append(max(0.0, base_Td - d_const))
            P_p_list.append(max(0.0, base_Pp - d_const))
    return np.array(T_d_list), np.array(P_p_list)

def elite_dynamic_obl(g_best, lb, ub):
    d = len(g_best)
    g_opposite = lb + ub - g_best
    rand_vec = np.random.rand(d)
    x_r = rand_vec * g_opposite
    rand2 = np.random.rand(d)
    return g_best + rand2 * (x_r - g_best)

def dynamic_dimension_mutation(g_best, historical_counts, lb, ub, t, T):
    d, w = historical_counts.shape
    segment_edges = [np.linspace(lb[j], ub[j], w + 1) for j in range(d)]
    rank_matrix = np.zeros((d, w), dtype=int)

    # 排名
    for j in range(d):
        counts = historical_counts[j]
        sorted_idx = np.argsort(-counts)
        for rank, idx in enumerate(sorted_idx, start=1):
            rank_matrix[j, idx] = rank

    a0, a1 = 2.0, 0.5
    Pa = a0 * (a1 ** (t / T)) * np.exp(t / T - 1)
    g_new = g_best.copy()

    for j in range(d):
        val = g_best[j]
        # 确定所在段
        seg_idx = w - 1
        for k in range(w):
            if segment_edges[j][k] <= val < segment_edges[j][k + 1]:
                seg_idx = k
                break
        current_rank = rank_matrix[j, seg_idx]
        r = random.random()

        if r >= Pa:
            # 全局跳跃
            worse = np.where(rank_matrix[j] > current_rank)[0]
            choice = random.choice(worse) if len(worse) else random.choice([k for k in range(w) if k != seg_idx])
        else:
            # 局部开发
            better = np.where(rank_matrix[j] < current_rank)[0]
            choice = random.choice(better) if len(better) else random.choice([k for k in range(w) if k != seg_idx])

        lo, hi = segment_edges[j][choice], segment_edges[j][choice+1]
        g_new[j] = np.random.uniform(lo, hi)

    return g_new

def baeoaft_run(x_train, x_test, y_train, y_test, model_name,
                T=50, n=40, dev_ratio=0.5, w=5, lb=-6, ub=6, verbose=False):
    d = x_train.shape[1]
    lb_vec = np.full(d, lb) if np.isscalar(lb) else np.array(lb)
    ub_vec = np.full(d, ub) if np.isscalar(ub) else np.array(ub)

    X = initialize_population(n, d, lb_vec, ub_vec)
    best_continuous = None
    best_metrics = (0.0, 0.0, 0.0, 0.0)
    historical_counts = np.zeros((d, w), dtype=int)

    n1 = int(np.ceil(n * dev_ratio))
    n2 = n - n1

    # fitness 缓存
    fitness_cache = {}
    def fitness_eval(vec):
        key = tuple(np.round(vec, 6))
        if key in fitness_cache:
            return fitness_cache[key]
        acc, prec, rec, f1 = evaluate_subset(vec, x_train, x_test, y_train, y_test, model_name)
        fitness_cache[key] = (acc, prec, rec, f1)
        return fitness_cache[key]

    # 初始评估
    fit_list = []
    for i in range(n):
        acc, prec, rec, f1 = fitness_eval(X[i])
        fit_list.append(acc)
        if acc > best_metrics[0]:
            best_metrics = (acc, prec, rec, f1)
            best_continuous = X[i].copy()

    # 记录初始历史
    if best_continuous is not None:
        for j in range(d):
            val = best_continuous[j]
            edges = np.linspace(lb_vec[j], ub_vec[j], w+1)
            for k in range(w):
                if edges[k] <= val < edges[k+1]:
                    historical_counts[j,k] += 1
                    break
            else:
                historical_counts[j,-1] += 1

    # 迭代主循环
    for t in range(1, T+1):
        dev_idx = list(range(n1))
        exp_idx = list(range(n1, n))

        # 开发子种群自适应
        dev_vals = [fit_list[i] for i in dev_idx]
        K = np.mean(dev_vals)
        T_d_list, P_p_list = compute_ATD_APP(dev_vals, K, t, T)

        # 更新开发
        for idx_i, i in enumerate(dev_idx):
            vec = X[i].copy()
            T_d, P_p = T_d_list[idx_i], P_p_list[idx_i]
            new_vec = vec.copy()
            for j in range(d):
                r1, r2, r3, r4 = np.random.rand(4)
                y_best = best_continuous[j]
                marjaneh = X[random.choice(exp_idx), j] if exp_idx else vec[j]

                if r3 < P_p:
                    term1 = best_continuous[j] + r1 * T_d * (y_best - vec[j])
                    term2 = r2 * T_d * (vec[j] - marjaneh)
                    new_vec[j] = term1 + term2
                else:
                    new_vec[j] = vec[j] + T_d * (ub_vec[j] - lb_vec[j]) * r4 + lb_vec[j]

            new_vec = np.clip(new_vec, lb_vec, ub_vec)
            acc_n, prec_n, rec_n, f1_n = fitness_eval(new_vec)
            if acc_n > fit_list[i]:
                X[i], fit_list[i] = new_vec.copy(), acc_n
                if acc_n > best_metrics[0]:
                    best_metrics = (acc_n, prec_n, rec_n, f1_n)
                    best_continuous = new_vec.copy()

        # 更新探索
        for idx_e, i in enumerate(exp_idx):
            vec = X[i].copy()
            T_d = T_d_list[idx_e % n1]
            P_p = P_p_list[idx_e % n1]
            new_vec = vec.copy()
            for j in range(d):
                r1, r2, r3 = np.random.rand(3)
                y_best = best_continuous[j]
                marjaneh = X[random.choice(dev_idx), j]

                if r3 < P_p:
                    term1 = best_continuous[j] + r1 * T_d * (y_best - vec[j])
                    term2 = T_d * (ub_vec[j] - lb_vec[j]) * r2 + lb_vec[j]
                    new_vec[j] = term1 + term2
                else:
                    term1 = best_continuous[j] - r1 * T_d * (vec[j] - marjaneh)
                    term2 = T_d * (ub_vec[j] - lb_vec[j]) * r2 + lb_vec[j]
                    new_vec[j] = term1 + term2

            new_vec = np.clip(new_vec, lb_vec, ub_vec)
            acc_n, prec_n, rec_n, f1_n = fitness_eval(new_vec)
            if acc_n > fit_list[i]:
                X[i], fit_list[i] = new_vec.copy(), acc_n
                if acc_n > best_metrics[0]:
                    best_metrics = (acc_n, prec_n, rec_n, f1_n)
                    best_continuous = new_vec.copy()

        # EDL
        g_edl = np.clip(elite_dynamic_obl(best_continuous, lb_vec, ub_vec), lb_vec, ub_vec)
        acc_e, p_e, r_e, f1_e = fitness_eval(g_edl)
        if acc_e > best_metrics[0]:
            best_metrics = (acc_e, p_e, r_e, f1_e)
            best_continuous = g_edl.copy()

        # DDM
        g_ddm = np.clip(dynamic_dimension_mutation(best_continuous, historical_counts, lb_vec, ub_vec, t, T), lb_vec, ub_vec)
        acc_d, p_d, r_d, f1_d = fitness_eval(g_ddm)
        if acc_d > best_metrics[0]:
            best_metrics = (acc_d, p_d, r_d, f1_d)
            best_continuous = g_ddm.copy()

        # 更新历史计数
        for j in range(d):
            val = best_continuous[j]
            edges = np.linspace(lb_vec[j], ub_vec[j], w+1)
            for k in range(w):
                if edges[k] <= val < edges[k+1]:
                    historical_counts[j,k] += 1
                    break
            else:
                historical_counts[j,-1] += 1

        if verbose and (t % 10 == 0 or t == T):
            acc_, p_, r_, f1_ = best_metrics
            print(f"[{model_name.upper()}] Iter {t}/{T}  Best Acc={acc_:.4f}, P={p_:.4f}, R={r_:.4f}, F1={f1_:.4f}")

    return best_continuous, best_metrics

# =========================
# 3. 主函数：对每个分类器做 10 次独立实验
# =========================

def main():
    model_list = ['catboost', 'gbdt', 'lgbm', 'tree', 'xgb']
    x_train = pd.read_csv(r'D:\数据集\OnlyF\china4\x_train.csv')
    x_test  = pd.read_csv(r'D:\数据集\OnlyF\china4\x_test.csv')
    y_train = pd.read_csv(r'D:\数据集\OnlyF\china4\y_train.csv').squeeze()
    y_test  = pd.read_csv(r'D:\数据集\OnlyF\china4\y_test.csv').squeeze()

    all_records = []
    for model_name in model_list:
        print(f"\n========== 开始模型：{model_name.upper()} ==========")
        for run_idx in range(1, 11):
            print(f"\n--- [{model_name.upper()}] BAEOAFT Run {run_idx} ---")
            best_cont, best_metrics = baeoaft_run(
                x_train, x_test, y_train, y_test,
                model_name=model_name,
                T=50, n=40, dev_ratio=0.5, w=5,
                lb=-6, ub=6, verbose=False
            )
            acc, prec, rec, f1 = best_metrics
            print(f"[{model_name.upper()}] Run {run_idx} 最优 → "
                  f"Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}")

            all_records.append({
                'Model': model_name,
                'Run': run_idx,
                'Accuracy': acc,
                'Precision': prec,
                'Recall': rec,
                'F1': f1
            })

    df_all = pd.DataFrame(
        all_records,
        columns=['Model', 'Run', 'Accuracy', 'Precision', 'Recall', 'F1']
    )
    output_path = r'D:\result\china4\BAEOAFT.csv'
    df_all.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n已将所有模型的 10 次运行指标写入：{output_path}")

if __name__ == "__main__":
    main()
