from pathlib import Path
import numpy as np
import pandas as pd

data_dir = Path("../data")

Fraw_df = pd.read_csv(data_dir / "F_raw_matrix.csv", index_col=0)
Fn_df   = pd.read_csv(data_dir / "F_norm_matrix.csv", index_col=0)

if list(Fraw_df.index) != list(Fn_df.index) or list(Fraw_df.columns) != list(Fn_df.columns):
    common = [r for r in Fraw_df.index if r in Fn_df.index]
    Fraw_df = Fraw_df.loc[common, common]
    Fn_df   = Fn_df.loc[common, common]

regions = list(Fraw_df.index)
F_raw = Fraw_df.values.astype(float)
F_norm = Fn_df.values.astype(float)
n = F_raw.shape[0]

print("F_raw shape:", F_raw.shape)
print("F_norm shape:", F_norm.shape)

F_raw[F_raw < 0] = 0.0
np.fill_diagonal(F_raw, 0.0)
np.fill_diagonal(F_norm, 0.0)

# target x source => out_strength
L0 = F_raw.sum(axis=0)
alpha = 0.3
C = (1.0 + alpha) * L0

EPS_C = 1e-6
C[C < EPS_C] = EPS_C

# Каскадная модель
def run_cascade(Froute, L0, C, k, max_iter=200):
    n = Froute.shape[0]
    failed = set([k])
    L = L0.copy()
    new_failed = {k}

    for _ in range(max_iter):
        if not new_failed:
            break

        next_failed = set()

        # перераспределение нагрузки от "новых" отказов
        for v in new_failed:
            out_w = Froute[:, v]
            total_w = out_w.sum()
            extra = L[v]
            L[v] = 0.0

            if total_w > 0 and extra > 0:
                L += extra * (out_w / total_w)

        # проверка перегрузки
        for i in range(n):
            if i not in failed and L[i] > C[i]:
                failed.add(i)
                next_failed.add(i)

        new_failed = next_failed

    return failed

cascade_sizes = np.zeros(n, dtype=int)

for k in range(n):
    failed = run_cascade(F_norm, L0, C, k)
    cascade_sizes[k] = len(failed)
    if (k + 1) % 50 == 0:
        print(f"[{k+1}/{n}]")

print("Минимальный размер каскада:", cascade_sizes.min())
print("Максимальный размер каскада:", cascade_sizes.max())

# Черные лебеди
mean = cascade_sizes.mean()
std = cascade_sizes.std(ddof=1)
threshold = mean + std

black_idx = np.where(cascade_sizes >= threshold)[0]

res_df = pd.DataFrame({"region": regions, "cascade_size": cascade_sizes})
res_df.to_csv(data_dir / "cascade_sizes.csv", index=False)

black_df = res_df.iloc[black_idx].sort_values("cascade_size", ascending=False)
black_df.to_csv(data_dir / "black_swans.csv", index=False)

print("threshold =", threshold)
print("Число 'чёрных лебедей':", len(black_df))
print("Топ-10:")
print(black_df.head(10).to_string(index=False))
