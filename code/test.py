from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data_dir = Path("../data")

F = pd.read_csv(data_dir / "F_raw_matrix.csv", index_col=0)
cas = pd.read_csv(data_dir / "cascade_sizes.csv")  # columns: region, cascade_size

# сумма по столбцу (source)
out_strength = F.sum(axis=0).rename("out_strength")

df = (
    pd.DataFrame({"region": F.columns.astype(str)})
    .merge(out_strength.reset_index().rename(columns={"index": "region"}), on="region", how="left")
    .merge(cas, on="region", how="left")
)

if df["out_strength"].isna().any() or df["cascade_size"].isna().any():
    raise ValueError("Есть пропуски после merge: проверь, что region совпадают в F_raw_matrix и cascade_sizes.")

eps = 1e-12
df["log_out"] = np.log10(df["out_strength"] + eps)

df_fit = df[df["out_strength"] > 0].copy()
X = df_fit[["log_out"]].values
y = df_fit["cascade_size"].values

model = LinearRegression().fit(X, y)
df_fit["pred"] = model.predict(X)
df_fit["residual"] = df_fit["cascade_size"] - df_fit["pred"]

top_k = 15
top_res = df_fit.sort_values("residual", ascending=False).head(top_k)
print("\n=== Top not-just-hubs (residual-based) ===")
print(top_res[["region", "cascade_size", "out_strength", "pred", "residual"]].to_string(index=False))

# линия ожидания
x_line = np.linspace(df_fit["log_out"].min(), df_fit["log_out"].max(), 200).reshape(-1, 1)
y_line = model.predict(x_line)

plt.figure(figsize=(9, 6))

plt.scatter(df_fit["log_out"], df_fit["cascade_size"], alpha=0.25, label="остальные узлы")
plt.plot(x_line.flatten(), y_line, label="ожидаемый каскад")
plt.scatter(top_res["log_out"], top_res["cascade_size"], s=80, label="узлы, входящие в критические гипер-мотивы")

for _, r in top_res.head(7).iterrows():
    plt.annotate(
        r["region"],
        (r["log_out"], r["cascade_size"]),
        textcoords="offset points",
        xytext=(6, 6),
        fontsize=9,
    )
plt.xlabel("log10(out_strength + eps)")
plt.ylabel("Размер каскада")
plt.title("Критические гипер-мотивы")
plt.legend()
plt.tight_layout()
plt.show()


