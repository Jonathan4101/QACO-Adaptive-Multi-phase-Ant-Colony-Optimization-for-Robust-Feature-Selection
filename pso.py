import os
import numpy as np
import pandas as pd
import random

from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

from catboost import CatBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from lightgbm import LGBMClassifier
from sklearn import tree as sktree
from xgboost import XGBClassifier

# -----------------------------
# 1. 分类器统一接口
# -----------------------------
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
            use_label_encoder=False,
            eval_metric="error"
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

# -----------------------------
# 2. 计算指标的函数
# -----------------------------
def PSfit_func(x_train, x_test, y_train, y_test, model_name):
    """
    给定已筛选特征的训练集/测试集，训练 model_name 对应分类器，
    返回：(accuracy, precision, recall, f1, FP, FN)
    """
    # 如果没有选中特征，则直接返回零向量
    if x_train.shape[1] == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    clf = get_classifier(model_name)
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)

    # 1. 准确率
    accuracy = accuracy_score(y_test, y_pred)

    # 2. 计算混淆矩阵：（假设二分类标签为 {0,1}）
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()  # [ [tn, fp], [fn, tp] ]
    total = tn + fp + fn + tp
    FP = fp / total if total > 0 else 0.0
    FN = fn / total if total > 0 else 0.0

    # 3. 精度、召回和 F1（使用 macro 平均，以兼容多分类）
    pre = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

    return accuracy, pre, rec, f1, FP, FN

def PSfitness_func(X_vec, wd, x_train_df, x_test_df, y_train, y_test, model_name):
    """
    根据连续向量 X_vec（长度 wd），阈值 0.5 判定哪些特征被选中，
    构造新的训练集/测试集，然后调用 PSfit_func，返回 [accuracy, precision, recall, f1, FP, FN]。
    """
    columns = x_train_df.columns.tolist()
    selected_cols = [columns[i] for i in range(wd) if X_vec[i] >= 0.5]

    if len(selected_cols) == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    x_tr = x_train_df[selected_cols].copy()
    x_te = x_test_df[selected_cols].copy()

    accuracy, pre, rec, f1, FP, FN = PSfit_func(x_tr, x_te, y_train, y_test, model_name)
    return [accuracy, pre, rec, f1, FP, FN]

# -----------------------------
# 3. PSO 算法核心函数（修正 gbest 部分）
# -----------------------------
def PSvelocity_update(X, pbest, gbest, size, max_val, wd, V):
    """
    更新速度矩阵 V：
    - X: DataFrame，当前所有粒子的位置 (连续值)
    - pbest: DataFrame，每个粒子的历史最优位置 (连续值)
    - gbest: DataFrame，存储当前群体全局最优的 4 条连续向量 + fit 值
    - size: 种群大小
    - max_val: 速度上下界
    - wd: 特征数
    - V: DataFrame，当前速度矩阵
    """
    c1 = 1.0
    c2 = 1.0
    w = 0.05
    # 这里保持固定系数；如需每次迭代都随机，可用 r1=np.random.rand(wd), r2=np.random.rand(wd)
    r1 = 0.03
    r2 = 0.15

    # 提取全局最优的 4 条连续向量（只取第一条即可，但我们这里二值化后用作“引导”）
    best_cont = gbest.iloc[0, :-1].values.copy()
    best_bin = np.where(best_cont >= 0.5, 1, 0)

    for i in range(size):
        # 个人最优（二值化）
        M_cont = pbest.iloc[i, :wd].values.copy()
        M_bin = np.where(M_cont >= 0.5, 1, 0)

        # 当前粒子（二值化）
        N_cont = X.iloc[i, :wd].values.copy()
        N_bin = np.where(N_cont >= 0.5, 1, 0)

        # 速度更新：w*V + c1*r1*(M_bin - N_bin) + c2*r2*(best_bin - N_bin)
        new_v = w * V.iloc[i, :].values + c1 * r1 * (M_bin - N_bin) + c2 * r2 * (best_bin - N_bin)
        new_v = np.clip(new_v, -max_val, max_val)
        V.iloc[i, :] = new_v

    return V

def PSposition_update(X, V):
    """
    位置更新：X_new = X + V
    返回：新的连续位置 DataFrame，保持与 X 相同的列名
    """
    X_new_values = X.values + V.values
    return pd.DataFrame(data=X_new_values, columns=X.columns)

def PSselect_best_indices(X, wd, size, x_train_df, x_test_df, y_train, y_test, model_name):
    """
    在种群 X 中选出按 Accuracy 排序的前 4 个粒子的索引。
    """
    fitness_list = []
    for i in range(size):
        fit_vals = PSfitness_func(X.iloc[i, :].values, wd, x_train_df, x_test_df, y_train, y_test, model_name)
        fitness_list.append(fit_vals[0])  # 只取 Accuracy

    sorted_idx = np.argsort(fitness_list)[::-1].tolist()
    return sorted_idx[:4]

def PSpso_single_run(x_train_df, x_test_df, y_train, y_test,
                     model_name, iter_num=30, size=20, max_val=1.0, seed=None):
    """
    一次完整的 PSO 特征选择（只优化 Accuracy），返回：
    - 最优二值特征向量
    - 对应的 (Accuracy, Precision, Recall, F1)
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    wd = x_train_df.shape[1]

    # 1) 初始化 X 和 V（连续随机矩阵）
    X_init = np.random.rand(size, wd)
    V_init = np.random.rand(size, wd)

    X = pd.DataFrame(data=X_init, columns=x_train_df.columns.tolist())
    V = pd.DataFrame(data=V_init, columns=x_train_df.columns.tolist())

    # 2) pbest 初始化为 X
    pbest = X.copy()

    # 3) gbest：只保留 4 行（每行是 [wd 个连续值..., fit]）
    gbest = pd.DataFrame(data=np.zeros((4, wd + 1)),
                         columns=x_train_df.columns.tolist() + ['fit'])

    # 3.1) 首次迭代前，从 X 中选 4 个最优放入 gbest
    top4_idx = PSselect_best_indices(X, wd, size, x_train_df, x_test_df, y_train, y_test, model_name)
    for rank, idx in enumerate(top4_idx):
        cont_vec = X.iloc[idx, :].values.copy()
        fit_val = PSfitness_func(cont_vec, wd, x_train_df, x_test_df, y_train, y_test, model_name)[0]
        gbest.iloc[rank, :-1] = cont_vec
        gbest.iloc[rank, -1] = fit_val

    # 4) 主迭代循环
    for _ in range(iter_num):
        # 4.1) 速度更新
        V = PSvelocity_update(X, pbest, gbest, size, max_val, wd, V)

        # 4.2) 位置更新
        X = PSposition_update(X, V)

        # 4.3) 更新 pbest
        for i in range(size):
            cand_acc = PSfitness_func(X.iloc[i, :].values, wd, x_train_df, x_test_df, y_train, y_test, model_name)[0]
            pbest_acc = PSfitness_func(pbest.iloc[i, :].values, wd, x_train_df, x_test_df, y_train, y_test, model_name)[0]
            if cand_acc >= pbest_acc:
                pbest.iloc[i, :] = X.iloc[i, :].copy()

        # 4.4) 从 pbest 中再选 4 个最优，和现有 gbest 拼接 (2×4=8 条)
        top4_idx = PSselect_best_indices(pbest, wd, size, x_train_df, x_test_df, y_train, y_test, model_name)

        new_candidates = []
        for idx in top4_idx:
            cont_vec = pbest.iloc[idx, :].values.copy()
            fit_val = PSfitness_func(cont_vec, wd, x_train_df, x_test_df, y_train, y_test, model_name)[0]
            new_candidates.append(np.concatenate([cont_vec, [fit_val]]))

        # 拼接现有的 4 条 gbest + 4 条 new_candidates，共 8 条
        combined = pd.concat([
            gbest,
            pd.DataFrame(data=new_candidates, columns=gbest.columns)
        ], ignore_index=True)

        # 4.5) 去重并按 fit 排序，保留前 4 条
        combined = combined.drop_duplicates(subset=x_train_df.columns.tolist(), keep='first')
        combined = combined.sort_values(by='fit', ascending=False).reset_index(drop=True)
        gbest = combined.iloc[:4, :].reset_index(drop=True)

    # 5) 最终的全局最优：gbest.iloc[0]
    best_cont_vec = gbest.iloc[0, :-1].values.copy()
    best_binary_vec = np.where(best_cont_vec >= 0.5, 1, 0)

    best_metrics = PSfitness_func(best_cont_vec, wd, x_train_df, x_test_df, y_train, y_test, model_name)
    return best_binary_vec, best_metrics[:4]  # (Accuracy, Precision, Recall, F1)

# -----------------------------
# 4. 主入口：多分类器 & 10 次重复实验
# -----------------------------
def main_pso_feature_selection():
    # 1. 读取数据（请根据实际路径修改）
    x_train = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\x_train.csv')
    x_test  = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\x_test.csv')
    y_train = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\y_train.csv').squeeze()
    y_test  = pd.read_csv(r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\y_test.csv').squeeze()

    # 2. 配置：分类器列表 + 重复次数
    model_list = ['catboost', 'gbdt', 'lgbm', 'tree', 'xgb']
    num_repeats = 10

    all_records = []

    for model_name in model_list:
        print(f"\n========== 开始模型：{model_name.upper()} ==========")
        for run_idx in range(1, num_repeats + 1):
            best_vec, best_metrics = PSpso_single_run(
                x_train, x_test, y_train, y_test,
                model_name,
                iter_num=30,
                size=20,
                max_val=1.0,
            )
            acc, pre, rec, f1 = best_metrics
            print(f"完成。最优 Acc={acc:.4f}, Pre={pre:.4f}, Rec={rec:.4f}, F1={f1:.4f}")

            selected_features = [
                col for idx, col in enumerate(x_train.columns.tolist()) if best_vec[idx] == 1
            ]
            all_records.append({
                'Model': model_name,
                'Run': run_idx,
                'Accuracy': acc,
                'Precision': pre,
                'Recall': rec,
                'F1': f1,
                'Selected_Features': ";".join(selected_features)
            })

    df_all = pd.DataFrame(all_records, columns=[
        'Model', 'Run', 'Accuracy', 'Precision', 'Recall', 'F1', 'Selected_Features'
    ])

    output_dir = r'C:\Users\18386\Desktop\新建文件夹 (2)\only_4\pso'
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, 'PSO.csv')
    df_all.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n已将所有模型的 10 次 PSO 特征选择结果写入：{output_path}")


if __name__ == "__main__":
    main_pso_feature_selection()
