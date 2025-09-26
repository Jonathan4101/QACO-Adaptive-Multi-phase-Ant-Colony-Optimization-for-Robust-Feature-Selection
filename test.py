import os
import glob
import re

import pandas as pd

# --- Configuration ---
parent_folder   = r'D:\result\china3'       # 父目录，下面每个子文件夹对应一个 dataset
output_xlsx     = r'D:\result\china3.xlsx'  # 最终输出 Excel
metrics         = ['accuracy', 'precision', 'recall', 'f1']  # 全部小写
classifier_name = 'classifier'  # 规范后我们要用的列名

# 1. 找到所有子目录下的 CSV
csv_paths = glob.glob(os.path.join(parent_folder, '*.csv'))
if not csv_paths:
    raise FileNotFoundError(f"No CSV files found under {parent_folder!r}")

records = []
for path in csv_paths:
    dataset   = os.path.basename(os.path.dirname(path))
    algorithm = os.path.splitext(os.path.basename(path))[0]

    df = pd.read_csv(path)
    # 统一列名小写并去掉前后空白
    df.columns = [c.strip().lower() for c in df.columns]

    # 自动识别 classifier 列（优先 classifier，其次 model）
    for cand in ['classifier', 'model']:
        if cand in df.columns:
            df.rename(columns={cand: classifier_name}, inplace=True)
            break
    else:
        # 找不到的话，直接给你打印一下有哪些列，帮你排查
        print(f"❗ 在文件 {path!r} 中未检测到 classifier/model 列，实际列名列表：")
        print("    ", df.columns.tolist())
        raise KeyError(f"Column 'classifier' not found in {path!r}")

    # 检查 metric 列有没有都在
    missing = [m for m in metrics if m not in df.columns]
    if missing:
        raise KeyError(f"Missing metric columns {missing!r} in {path!r}")

    # 打标签
    df['algorithm'] = algorithm
    df['dataset']   = dataset
    records.append(df)

all_df = pd.concat(records, ignore_index=True)

# 2. groupby 计算 mean 和 std
grouped = (
    all_df
    .groupby(['dataset', classifier_name, 'algorithm'], as_index=False)[metrics]
    .agg(['mean', 'std'])
)

# 3. 写 Excel
def sanitize(name: str) -> str:
    name = re.sub(r'[\\/*?:\[\]]', '_', name)  # 去掉非法字符
    return name[:31]

with pd.ExcelWriter(output_xlsx, engine='openpyxl') as writer:
    # 按 (dataset, clf) 分组
    for (dataset, clf), sub in grouped.groupby(['dataset', classifier_name]):
        rows = []
        for algo in sub['algorithm']:
            rec = {'algorithm': algo}
            for m in metrics:
                mean = sub.loc[sub['algorithm'] == algo, (m, 'mean')].values[0] * 100
                std  = sub.loc[sub['algorithm'] == algo, (m, 'std')].values[0]  * 100
                rec[f'{m.capitalize()} (%)'] = f"{mean:.2f}±{std:.2f}"
            rows.append(rec)
        summary = pd.DataFrame(rows).set_index('algorithm').sort_index()
        sheet   = sanitize(f"{dataset}_{clf}")
        summary.to_excel(writer, sheet_name=sheet)

print(f"✅ All done! Output written to: {output_xlsx}")
