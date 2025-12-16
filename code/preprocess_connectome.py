from pathlib import Path
import numpy as np
import pandas as pd

data_dir = Path("../data")

F_df = pd.read_csv(data_dir / "F_raw_matrix.csv", index_col=0)
regions = list(F_df.index)
F = F_df.values.astype(float)
n = F.shape[0]

print("F_raw shape:", F.shape)

F[F < 0] = 0.0
np.fill_diagonal(F, 0.0)

# Нормировка
col_sums = F.sum(axis=0, keepdims=True)
col_sums[col_sums == 0] = 1.0
F_norm = F / col_sums

F_norm_df = pd.DataFrame(F_norm, index=regions, columns=regions)
F_norm_df.to_csv(data_dir / "F_norm_matrix.csv")

print("F_norm_matrix.csv сохранён, размер:", F_norm.shape)
