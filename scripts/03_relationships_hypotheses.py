from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

FIGURES_DIR = Path(__file__).resolve().parent.parent/"reports"/"figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 5))

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "superstore.csv"


def load_dataset(path: Path) -> pd.DataFrame:
  for enc in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
    try:
      return pd.read_csv(path, encoding=enc)
    except UnicodeDecodeError:
      continue
  raise ValueError(f"Не удалось прочитать файл {path}.")


df = load_dataset(DATA_PATH)

df["profit_margin_pct"] = np.where(
    df["Sales"] != 0, (df["Profit"] / df["Sales"]) * 100, np.nan
)
df["is_loss"] = df["Profit"] < 0

print(df.head())

# 1. Группировка по уровням скидки
discount_summary = df.groupby("Discount", as_index=False).agg(
    rows_cnt=("Sales", "count"),
    total_sales=("Sales", "sum"),
    total_profit=("Profit", "sum"),
    median_margin_pct=("profit_margin_pct", "median"),
    loss_share_pct=("is_loss", lambda s: s.mean() * 100),
)
discount_summary["margin_pct"] = (
    discount_summary["total_profit"] / discount_summary["total_sales"]
) * 100

print("=== ВЛИЯНИЕ УРОВНЯ СКИДКИ (DISCOUNT) ===")
print(discount_summary.round(2))

#2. Категории и регионы (сводная таблица по суммарной прибыли)
pivot_profit = pd.pivot_table(
    df,
    values="Profit",
    index="Category",
    columns="Region",
    aggfunc="sum",
    margins=True,
    margins_name="Total",
)
print("\n=== СУММАРНАЯ ПРИБЫЛЬ: КАТЕГОРИЯ × РЕГИОН ===")
print(pivot_profit.round(2))

# 3. Топ-5 самых прибыльных и топ-5 самых убыточных подкатегорий
subcat_summary = df.groupby("Sub-Category", as_index=False).agg(
    total_sales=("Sales", "sum"),
    total_quantity=("Quantity", "sum"),
    total_profit=("Profit", "sum"),
    loss_rows=("is_loss", "sum"),
)
subcat_summary["margin_pct"] = (
    subcat_summary["total_profit"] / subcat_summary["total_sales"]
) * 100
subcat_sorted = subcat_summary.sort_values(by="total_profit", ascending=False)

print("\n=== ТОП-5 САМЫХ ПРИБЫЛЬНЫХ ПОДКАТЕГОРИЙ ===")
print(subcat_sorted.head(5).round(2))

print("\n=== ТОП-5 САМЫХ УБЫТОЧНЫХ ПОДКАТЕГОРИЙ ===")
print(subcat_sorted.tail(5).sort_values(by="total_profit").round(2))

# Шаг 3. Формулируем и проверяем 3–4 бизнес-гипотезы + график
# График 1: Суммарная прибыль по уровням скидки
disc_plot = discount_summary.sort_values("Discount")
colors_disc = [
    "seagreen" if val >= 0 else "indianred"
    for val in disc_plot["total_profit"]
]
sns.barplot(
    x=disc_plot["Discount"].astype(str),
    y=disc_plot["total_profit"],
    palette=colors_disc,
    ax=axes[0],
)
axes[0].axhline(0, color="black", linewidth=1)
axes[0].set_title("Суммарная прибыль по уровню скидки")
axes[0].set_xlabel("Discount")
axes[0].set_ylabel("Total Profit ($)")
axes[0].tick_params(axis="x", rotation=45)

# График 2: Прибыль по подкатегориям (отсортировано)
sub_plot = subcat_summary.sort_values("total_profit")
colors_sub = [
    "indianred" if val < 0 else "steelblue" for val in sub_plot["total_profit"]
]
sns.barplot(
    x=sub_plot["total_profit"],
    y=sub_plot["Sub-Category"],
    palette=colors_sub,
    ax=axes[1],
)
axes[1].axvline(0, color="black", linewidth=1)
axes[1].set_title("Суммарная прибыль по подкатегориям")
axes[1].set_xlabel("Total Profit ($)")
axes[1].set_ylabel("")

plt.tight_layout()
out_path = FIGURES_DIR / "03_discounts_and_subcategories.png"
plt.savefig(out_path, dpi=150)
print(f"\nГрафик сохранён в: {out_path}")
plt.show()

