import time
import numpy as np
import warnings
import copy
import random
import pandas as pd
from tqdm import tqdm

# 下列包请确保已安装
from catboost import CatBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from lightgbm import LGBMClassifier
from sklearn import tree as sktree
from xgboost import XGBClassifier

from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score


warnings.filterwarnings("ignore")

def get_classifier(model_name):
    """
    根据模型名称返回对应的分类器实例。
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
                              learning_rate=0.1,
                              num_leaves=50,
                              random_state=1)
    elif model_name == 'tree':
        return sktree.DecisionTreeClassifier()
    elif model_name == 'xgb':
        return XGBClassifier(n_estimators=21,
                             learning_rate=0.1,
                             random_state=1,
                             eval_metric="error")
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

def PSfit_func(x_train, x_test, y_train, y_test, model_name):
    """
    给定已筛选的特征子集和 model_name，用对应分类器训练并返回：
    (accuracy, FP, FN, precision, recall, f1)
    """
    if x_train.shape[1] == 0:
        return 0, 0, 0, 0, 0, 0

    clf = get_classifier(model_name)
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    total = cm.sum()
    FP = cm[0, 1] / total if total > 0 else 0
    FN = cm[1, 0] / total if total > 0 else 0

    pre = precision_score(y_test, y_pred, average='macro')
    rec = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')
    return accuracy, FP, FN, pre, rec, f1

def PSfitness_func(X_vec, wd, x_train, x_test, y_train, y_test, model_name):
    """
    根据二进制向量 X_vec（长度 wd），选择对应列重新构造 DataFrame，
    调用 PSfit_func 返回 [accuracy, precision, recall, f1, FP, FN]
    """
    columns = x_train.columns.tolist()
    selected_cols = [columns[i] for i in range(wd) if X_vec[i] >= 0.5]
    if not selected_cols:
        return [0, 0, 0, 0, 0, 0]

    x_tr_sel = x_train[selected_cols].copy()
    x_te_sel = x_test[selected_cols].copy()

    accuracy, FP, FN, pre, rec, f1 = PSfit_func(x_tr_sel, x_te_sel, y_train, y_test, model_name)
    # 返回的顺序：[accuracy, precision, recall, f1, FP, FN]
    return [accuracy, pre, rec, f1, FP, FN]

def fitness(X, wd, x_train, x_test, y_train, y_test, model_name, goal):
    """
    计算种群中每个个体在目标指标 goal 上的适应度值，
    返回长度为 size 的列表 fitn，其中 fitn[i] = PSfitness_func(X[i])[goal]
    """
    fitn = []
    for i in range(X.shape[0]):
        fit_vals = PSfitness_func(X[i], wd, x_train, x_test, y_train, y_test, model_name)
        fitn.append(fit_vals[goal])
    return fitn

def pjz(X, wd):
    """
    计算当前种群 X（shape=(size, wd)）在每个维度上的平均值，
    返回长度为 wd 的 numpy 数组 M
    """
    return np.mean(X, axis=0)

def jiaoy(bestX_vec, X, M, size, wd, x_train, x_test, y_train, y_test, fitn, model_name, goal):
    """
    教师阶段：将 bestX_vec 对应的优秀解（最佳特征向量）传给每个个体，
    如果新的学习结果更优，则替换该个体。
    """
    for i in range(size):
        new_candidate = X[i] + random.random() * (bestX_vec - (1 + random.random()) * M)
        fit_vals = PSfitness_func(new_candidate, wd, x_train, x_test, y_train, y_test, model_name)
        if fit_vals[goal] > fitn[i]:
            X[i] = new_candidate.copy()
            fitn[i] = fit_vals[goal]
    return X, fitn

def xue(X, size, wd, x_train, x_test, y_train, y_test, fitn, model_name, goal):
    """
    学生阶段：每个学生与随机另一名学生互相“学习”，
    如果新学习结果更优，则更新该个体。
    """
    for i in range(size):
        wz = random.randint(0, size - 1)
        if fitn[i] >= fitn[wz]:
            new_X = X[i] + random.random() * (X[i] - X[wz])
        else:
            new_X = X[i] + random.random() * (X[wz] - X[i])
        fit_vals = PSfitness_func(new_X, wd, x_train, x_test, y_train, y_test, model_name)
        if fit_vals[goal] > fitn[i]:
            X[i] = new_X.copy()
            fitn[i] = fit_vals[goal]
    return X, fitn

def tlbo_run(x_train, x_test, y_train, y_test, model_name,
             tmax=50, size=20, goal=0, verbose=True):
    """
    对某个模型 model_name 进行一次独立的 TLBO 迭代，返回该次迭代得到的最优特征向量及其完整指标列表。
    - model_name: 'catboost','gbdt','lgbm','tree','xgb'
    - tmax: 最大迭代次数
    - size: 种群大小
    - goal: 目标函数在 PSfitness_func 返回值列表中的索引 (0: accuracy, 1: precision, 2: recall, 3: f1, 4: FP, 5: FN)
    - verbose: 是否在每次迭代时打印当前最优指标
    """
    wd = x_train.shape[1]
    # 初始化种群 X, 适应度 fitn
    X = np.random.rand(size, wd)
    fitn = fitness(X, wd, x_train, x_test, y_train, y_test, model_name, goal)
    bestf = max(fitn)
    bestX = X[fitn.index(bestf)].copy()

    for it in range(tmax):
        M = pjz(X, wd)
        X, fitn = jiaoy(bestX, X, M, size, wd, x_train, x_test, y_train, y_test, fitn, model_name, goal)
        X, fitn = xue(X, size, wd, x_train, x_test, y_train, y_test, fitn, model_name, goal)

        current_best = max(fitn)
        if current_best > bestf:
            bestf = current_best
            bestX = X[fitn.index(current_best)].copy()

        if verbose:
            fm = PSfitness_func(bestX, wd, x_train, x_test, y_train, y_test, model_name)
            print(f"[{model_name.upper()}] Iter {it+1}/{tmax} — "
                  f"Acc: {fm[0]:.4f}, Pre: {fm[1]:.4f}, Rec: {fm[2]:.4f}, F1: {fm[3]:.4f}, "
                  f"FP: {fm[4]:.4f}, FN: {fm[5]:.4f}")

    # 最终最佳解的完整指标
    final_metrics = PSfitness_func(bestX, wd, x_train, x_test, y_train, y_test, model_name)
    return bestX, final_metrics  # 返回最优特征向量及 [accuracy, precision, recall, f1, FP, FN]

def main():
    # ====== 1. 配置：修改数据路径 & 选择模型 ======
    model_list = ['catboost', 'gbdt', 'lgbm', 'tree', 'xgb']
    # 数据读取（请根据实际路径修改）
    x_train = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\x_train.csv')
    x_test  = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\x_test.csv')
    y_train = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\y_train.csv').squeeze()
    y_test  = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\y_test.csv').squeeze()

    # ====== 2. 对每个模型做 10 次独立 TLBO 运行，并记录最优指标 ======
    # 最终结果会保存到一个 DataFrame，然后一次性写到 CSV
    all_records = []
    for model_name in model_list:
        print(f"\n========== 开始模型：{model_name.upper()} ==========")
        for run_idx in range(1, 11):
            print(f"\n--- [{model_name.upper()}] TLBO Run {run_idx} ---")
            # 以 Accuracy（索引 0）为目标函数进行 TLBO
            _, best_metrics = tlbo_run(x_train, x_test, y_train, y_test,
                                       model_name=model_name,
                                       tmax=50, size=20, goal=0, verbose=False)
            # best_metrics = [accuracy, precision, recall, f1, FP, FN]
            acc, pre, rec, f1_v = best_metrics[0], best_metrics[1], best_metrics[2], best_metrics[3]
            print(f"[{model_name.upper()}] Run {run_idx} 最优 → "
                  f"Acc: {acc:.4f}, Pre: {pre:.4f}, Rec: {rec:.4f}, F1: {f1_v:.4f}")

            all_records.append({
                'Model': model_name,
                'Run': run_idx,
                'Accuracy': acc,
                'Precision': pre,
                'Recall': rec,
                'F1': f1_v
            })

    # ====== 3. 将所有模型的 10 次运行结果保存到同一个 CSV ======
    df_all = pd.DataFrame(all_records, columns=['Model', 'Run', 'Accuracy', 'Precision', 'Recall', 'F1'])
    output_path = r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\sTLBO.csv'
    df_all.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n已将所有模型的 10 次运行指标写入：{output_path}")

if __name__ == "__main__":
    main()
