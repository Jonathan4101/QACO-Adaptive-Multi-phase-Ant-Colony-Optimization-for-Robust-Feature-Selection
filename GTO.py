import time
import numpy as np
import warnings
import random
import pandas as pd
from tqdm import tqdm

from catboost import CatBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from lightgbm import LGBMClassifier
from sklearn import tree as sktree
from xgboost import XGBClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

warnings.filterwarnings("ignore")


# ──────────────── 1. 基础工具函数 ─────────────────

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
            learning_rate=0.1,
            num_leaves=50,
            random_state=1,
            verbose=-1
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


def PSfit_func(x_train, x_test, y_train, y_test, model_name):
    """
    给定已筛选的特征子集（DataFrame），用对应分类器训练并返回：
      (accuracy, FP_rate, FN_rate, precision_macro, recall_macro, f1_macro)
    - FP_rate = 假阳性数 / 总样本数
    - FN_rate = 假阴性数 / 总样本数
    """
    if x_train.shape[1] == 0:
        # 如果没有选特征，则所有指标置 0
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    clf = get_classifier(model_name)
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    total = cm.sum()
    FP_rate = cm[0, 1] / total if total > 0 else 0.0
    FN_rate = cm[1, 0] / total if total > 0 else 0.0

    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

    return accuracy, FP_rate, FN_rate, prec, rec, f1


def PSfitness_func(X_vec, wd, x_train, x_test, y_train, y_test, model_name):
    """
    根据连续向量 X_vec（长度 wd），
    以 0.5 为阈值将其二值化（>=0.5 选中该特征） => selected_cols，
    若空集，返回 6 项全 0；否则按选中的特征构造新的训练/测试子集，
    调用 PSfit_func 计算指标并按照 [accuracy, precision, recall, f1, FP, FN] 顺序返回。
    """
    # 连续向量 -> 二值掩码 -> 特征列名列表
    columns = x_train.columns.tolist()
    selected_cols = [columns[i] for i in range(wd) if X_vec[i] >= 0.5]

    if len(selected_cols) == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    x_tr_sel = x_train[selected_cols].copy()
    x_te_sel = x_test[selected_cols].copy()

    accuracy, FP, FN, prec, rec, f1 = PSfit_func(
        x_tr_sel, x_te_sel, y_train, y_test, model_name
    )
    # 返回顺序：accuracy, precision, recall, f1, FP, FN
    return [accuracy, prec, rec, f1, FP, FN]


# ──────────────── 2. GTO 算子与主循环 ─────────────────

def gto_run(
    x_train, x_test, y_train, y_test, model_name,
    MaxIt=50, N=20,
    p=0.5, W=0.5, beta=0.2,
    goal_index=0,
    verbose=True
):
    wd = x_train.shape[1]

    # —— 初始化种群 X 与适应度 fitn
    X = np.random.rand(N, wd)
    fitn = [PSfitness_func(X[i], wd, x_train, x_test, y_train, y_test, model_name)[goal_index]
            for i in range(N)]
    best_idx      = int(np.argmax(fitn))
    bestX         = X[best_idx].copy()
    best_fit_vals = PSfitness_func(bestX, wd, x_train, x_test, y_train, y_test, model_name)
    bestf         = fitn[best_idx]

    # NOTE: G_prev 用来保存“上一代”已经被接受的 GX
    G_prev = np.zeros((N, wd))

    if verbose:
        print(f"[{model_name.upper()}][Iter 0] "
              f"Acc: {best_fit_vals[0]:.4f}, Pre: {best_fit_vals[1]:.4f}, "
              f"Rec: {best_fit_vals[2]:.4f}, F1: {best_fit_vals[3]:.4f}")

    for t in range(1, MaxIt + 1):
        # 1. 动态参数：r4→F→C→ell→L
        r4  = np.random.rand()
        F   = np.cos(2 * np.pi * r4) + 1
        C   = F * (1 - t / MaxIt)
        ell = np.random.uniform(-1, 1)    # ← 一定要是标量！
        L   = C * ell                     # L 也是标量

        # 2. 计算当前种群均值 M
        M = np.mean(X, axis=0)

        # —— 3. 探索阶段 ——
        # 先「批量生成」本代的探索候选 GX_gen
        GX_gen = np.zeros((N, wd))
        for i in range(N):
            rand_val = np.random.rand()

            if rand_val < p:
                # (1) 迁移到未知位置：全域随机
                GX_gen[i] = np.random.rand(wd)

            elif rand_val >= 0.5:
                # (2) 向其他猩猩移动：用本代的 X_r(t)（而非 G_prev）
                r2 = np.random.rand()
                j  = random.randint(0, N - 1)
                GX_gen[i] = (X[i] - (1 + r2) * M) * r2 + X[j]

            else:
                # (3) 迁移到已知位置：一定要用本代的 GX_gen[j1], GX_gen[j2]
                r3 = np.random.rand()
                j1 = random.randint(0, N - 1)
                j2 = random.randint(0, N - 1)
                GX_gen[i] = (X[i]
                             - r3 * (X[i] - GX_gen[j1])
                             - r3 * (X[i] - GX_gen[j2]))

        # 3. 探索后更新：批量对比本代 GX_gen 与当前 X
        for i in range(N):
            cand_fit_vals = PSfitness_func(
                GX_gen[i], wd, x_train, x_test, y_train, y_test, model_name
            )
            if cand_fit_vals[goal_index] > fitn[i]:
                X[i]    = GX_gen[i].copy()
                fitn[i] = cand_fit_vals[goal_index]
                if cand_fit_vals[goal_index] > bestf:
                    bestf               = cand_fit_vals[goal_index]
                    bestX               = GX_gen[i].copy()
                    best_fit_vals       = cand_fit_vals.copy()

        # 4. 把本代探索得到的 GX_gen 存到 G_prev（供下代与利用阶段使用）
        G_prev = GX_gen.copy()

        # 更新银背
        best_idx      = int(np.argmax(fitn))
        bestX         = X[best_idx].copy()
        best_fit_vals = PSfitness_func(bestX, wd, x_train, x_test, y_train, y_test, model_name)
        bestf         = fitn[best_idx]

        if verbose:
            print(f"[{model_name.upper()}][Iter {t} Exploration] "
                  f"Acc: {best_fit_vals[0]:.4f}, Pre: {best_fit_vals[1]:.4f}, "
                  f"Rec: {best_fit_vals[2]:.4f}, F1: {best_fit_vals[3]:.4f}")

        # —— 5. 利用阶段 ——
        GX = np.zeros((N, wd))
        for i in range(N):
            if C >= W:
                # (1) 跟随银背：L 必须是标量
                GX[i] = L * M * (bestX - X[i]) + X[i]
            else:
                # (2) 争夺配偶
                r5 = np.random.rand()
                Q  = 2 * r5 - 1
                if np.random.rand() >= 0.5:
                    E = np.random.randn(wd)
                else:
                    tmp = np.random.randn()
                    E   = np.ones(wd) * tmp
                A = beta * E
                GX[i] = bestX - (bestX * Q - X[i] * Q) * A

        # 6. 利用后更新：批量对比、本代利用候选 GX 与 X
        for i in range(N):
            cand_fit_vals = PSfitness_func(
                GX[i], wd, x_train, x_test, y_train, y_test, model_name
            )
            if cand_fit_vals[goal_index] > fitn[i]:
                X[i]    = GX[i].copy()
                fitn[i] = cand_fit_vals[goal_index]
                if cand_fit_vals[goal_index] > bestf:
                    bestf          = cand_fit_vals[goal_index]
                    bestX          = GX[i].copy()
                    best_fit_vals  = cand_fit_vals.copy()

        # 更新银背（End of Iteration t）
        best_idx      = int(np.argmax(fitn))
        bestX         = X[best_idx].copy()
        best_fit_vals = PSfitness_func(bestX, wd, x_train, x_test, y_train, y_test, model_name)
        bestf         = fitn[best_idx]

        if verbose:
            print(f"[{model_name.upper()}][Iter {t} Exploitation] "
                  f"Acc: {best_fit_vals[0]:.4f}, Pre: {best_fit_vals[1]:.4f}, "
                  f"Rec: {best_fit_vals[2]:.4f}, F1: {best_fit_vals[3]:.4f}")

    # 最后一次迭代结束后，bestX 和 best_fit_vals 即为银背对应最优解
    return bestX, best_fit_vals



# ──────────────── 3. 实验设计与主函数 ─────────────────

def main():
    """
    实验思路：
    - 模型列表 model_list：可自行在 ['catboost','gbdt','lgbm','tree','xgb'] 中挑选。
    - 对每个模型，进行 10 次独立 GTO 运行，记录每次最优解对应的 Accuracy/Precision/Recall/F1。
    - 最终将所有结果合并到一个 DataFrame 并写入 CSV。
    """
    # ====== 3.1 配置：选择模型 & 算法参数 ======
    model_list = ['catboost','gbdt', 'lgbm', 'tree', 'xgb']  # 可按需增删
    # GTO 专用参数（可自行调优）
    MaxIt = 50        # 最大迭代次数
    N = 20            # 种群大小
    p = 0.5           # 探索阶段“迁移到未知”概率
    W = 0.5           # 利用阶段阈值
    beta = 0.2        # 争夺配偶算子中的扰动系数

    # ====== 3.2 数据读取 ======
    x_train = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\x_train.csv')
    x_test  = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\x_test.csv')
    y_train = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\y_train.csv').squeeze()
    y_test  = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\y_test.csv').squeeze()

    # ====== 3.3 对每个模型做 10 次独立 GTO 运行，并记录最优指标 ======
    all_records = []

    for model_name in model_list:
        print(f"\n========== 开始模型：{model_name.upper()} ==========")

        for run_idx in range(1, 11):
            print(f"\n--- [{model_name.upper()}] GTO Run {run_idx} ---")
            start_time = time.time()

            # 以 Accuracy (索引 0) 作为优化目标
            best_vec, best_metrics = gto_run(
                x_train, x_test, y_train, y_test,
                model_name=model_name,
                MaxIt=MaxIt, N=N,
                p=p, W=W, beta=beta,
                goal_index=0,   # 0 对应 PSfitness_func 返回列表的 accuracy
                verbose=True  # 关闭每代打印细节
            )

            elapsed = time.time() - start_time

            # best_metrics = [accuracy, precision, recall, f1, FP, FN]
            acc, pre, rec, f1_v = best_metrics[0], best_metrics[1], best_metrics[2], best_metrics[3]
            print(f"[{model_name.upper()}] Run {run_idx} 最优 → "
                  f"Acc: {acc:.4f}, Pre: {pre:.4f}, Rec: {rec:.4f}, F1: {f1_v:.4f}  "
                  f"（耗时 {elapsed:.1f}s）")

            all_records.append({
                'Model': model_name,
                'Run': run_idx,
                'Accuracy': acc,
                'Precision': pre,
                'Recall': rec,
                'F1': f1_v
            })

    # ====== 3.4 保存结果到 CSV ======
    df_all = pd.DataFrame(
        all_records,
        columns=['Model', 'Run', 'Accuracy', 'Precision', 'Recall', 'F1']
    )
    output_path = r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\GTO.csv'
    df_all.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n已将所有模型的 10 次运行指标写入：{output_path}")


if __name__ == "__main__":
    main()
