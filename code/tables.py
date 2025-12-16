from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

data_dir = Path("../data")

cascade_df = pd.read_csv(data_dir / "cascade_sizes.csv")
sizes = cascade_df["cascade_size"].astype(int).values
regions_from_cascades = cascade_df["region"].astype(str).values

plt.figure(figsize=(6, 4))
plt.hist(cascade_df["cascade_size"], bins=30)
plt.xlabel("Размер каскада")
plt.ylabel("Число структур")
plt.title("Распределение размеров каскада в сети мозга")
plt.tight_layout()
plt.savefig(data_dir / "cascade_hist.png", dpi=300)
plt.show()


black_df = pd.read_csv(data_dir / "black_swans.csv")
black_top = black_df.sort_values("cascade_size", ascending=False).head(10)

print("\nТоп-10 узлов-чёрных лебедей:")
print(black_top.to_string(index=False))


