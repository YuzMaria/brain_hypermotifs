# ============================================================
# build_matrix.py — версия, согласованная с докой AllenSDK
# Использует MouseConnectivityCache.get_structure_unionizes
# ============================================================

from allensdk.core.mouse_connectivity_cache import MouseConnectivityCache
from pathlib import Path
import numpy as np
import pandas as pd

data_dir = Path("../data")
data_dir.mkdir(exist_ok=True, parents=True)
print("DATA DIRECTORY:", data_dir.resolve())


# Кэш и дерево структур
mcc = MouseConnectivityCache(
    manifest_file=data_dir / "mouse_connectivity_manifest.json"
)
tree = mcc.get_structure_tree()

summary_structs = tree.get_structures_by_set_id([167587189])

region_ids = [s["id"] for s in summary_structs]
region_acronyms = [s["acronym"] for s in summary_structs]

print("Структур в summary-наборе:", len(region_ids))

pd.DataFrame({"id": region_ids, "acronym": region_acronyms}).to_csv(
    data_dir / "regions_summary.csv", index=False
)

experiments = mcc.get_experiments(dataframe=True)
experiments = experiments[experiments["structure_id"].notnull()]
experiments = experiments.head(300).copy()

print("Экспериментов в выборке:", len(experiments))

exp_ids = experiments["id"].astype(int).tolist()


# https://alleninstitute.github.io/AllenSDK/allensdk.core.mouse_connectivity_cache.html
unionizes = mcc.get_structure_unionizes(
    experiment_ids=exp_ids,
    is_injection=False,           # только вне зоны инъекции
    structure_ids=region_ids,     # только наши summary-структуры
    include_descendants=False,    # только сами эти структуры
    hemisphere_ids=[3]            # "both hemispheres"
)

print("Всего записей unionizes:", len(unionizes))

# Матрица CS: структура × эксперимент

n_regions = len(region_ids)
n_exp = len(exp_ids)

CS = np.zeros((n_regions, n_exp))

region_index = {sid: i for i, sid in enumerate(region_ids)}
exp_index = {eid: j for j, eid in enumerate(exp_ids)}

for _, row in unionizes.iterrows():
    sid = int(row["structure_id"])
    eid = int(row["experiment_id"])
    if sid in region_index and eid in exp_index:
        i = region_index[sid]
        j = exp_index[eid]
        CS[i, j] = row["normalized_projection_volume"]

np.save(data_dir / "CS_matrix.npy", CS)
print("CS_matrix.npy сохранён, форма:", CS.shape)

inj_ids = experiments["structure_id"].astype(int).tolist()

F = np.zeros((n_regions, n_regions))
counts = np.zeros(n_regions)

for col, src_sid in enumerate(inj_ids):
    if src_sid not in region_index:
        continue
    src_idx = region_index[src_sid]
    F[:, src_idx] += CS[:, col]
    counts[src_idx] += 1

for i in range(n_regions):
    if counts[i] > 0:
        F[:, i] /= counts[i]

row_sums = F.sum(axis=1)
col_sums = F.sum(axis=0)
alive_mask = (row_sums + col_sums) > 0

F_alive = F[alive_mask][:, alive_mask]
regions_alive = [
    acr for acr, ok in zip(region_acronyms, alive_mask) if ok
]

F_df = pd.DataFrame(F_alive, index=regions_alive, columns=regions_alive)
F_df.to_csv(data_dir / "F_raw_matrix.csv")

print("F_raw_matrix.csv ГОТОВ!")
print("Размер матрицы:", F_alive.shape)

