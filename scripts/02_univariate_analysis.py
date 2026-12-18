from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

FIGURES_DIR = Path(__file__).resolve().parent.parent/"reports"/"figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


pd.set_option("display.max_columns", None)  # выводить все столбцы без сокращений
pd.set_option("display.width", 1000)
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 8))

DATA_PATH = Path("C:/Users/Дмитрий/PycharmProjects/superstore_eda/data/superstore.csv")

def load_dataset(path:Path) -> pd.DataFrame:
    for enc in ('utf-8','utf-8-sig','latin1', 'cp1252'):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            print(f'Кодировка {enc} не подходит к файлу {path}')
            continue
    raise ValueError(
        f'Не удалось прочитать файл {path} ни в одной кодировке'
    )

def outliers_cnt (data_frame:pd.Series) -> int:
    q1 = data_frame.quantile(0.25)
    q3 = data_frame.quantile(0.75)
    iqr = q3-q1
    upper = q3 + 1.5 * iqr
    lower = q1 - 1.5 * iqr
    outliers_cnt = int(((data_frame<lower)|(data_frame>upper)).sum())
    print(outliers_cnt)
    return outliers_cnt

df = load_dataset(DATA_PATH)

#print(df.dtypes)

num_col = ['Sales', 'Quantity', 'Discount', 'Profit']

# 1. Расширенные квантили и асимметрия (skewness)
quantiles = df[num_col].quantile([0.01,0.05,0.25,0.5,0.75,0.95,0.99]).T
quantiles['mean'] = df[num_col].mean().round(2)
quantiles['median'] = df[num_col].median().round(2)
quantiles['skew'] = df[num_col].skew().round(2)
quantiles['variance'] = df[num_col].var().round(2)

print("=== РАСШИРЕННОЕ РАСПРЕДЕЛЕНИЕ ЧИСЛОВЫХ ПРИЗНАКОВ ===")
print(quantiles.round(2))

# 2. Подсчёт выбросов по правилу 1.5 * IQR
print("\n=== АНАЛИЗ ВЫБРОСОВ ПО ПРАВИЛУ IQR ===")
for col in num_col:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = df[(df[col] < lower_bound)|(df[col]>upper_bound)]
    pct = len(outliers) / len(df) * 100
    print(
        f"{col:10s} | Границы: [{lower_bound:8.2f}; {upper_bound:8.2f}] | "
        f"Выбросов: {len(outliers):4d} ({pct:5.2f}%)"
    )

#print(df.dtypes)

# 3. Распределение категориальных признаков
cat_cols = [
    "Ship Mode",
    "Segment",
    "Region",
    "Category",
    "Sub-Category",
]

print("\n=== РАСПРЕДЕЛЕНИЕ КАТЕГОРИАЛЬНЫХ ПРИЗНАКОВ ===")
for col in cat_cols:
  if col in df.columns:
    counts = df[col].value_counts(dropna=False)
    pcts = (df[col].value_counts(normalize=True, dropna=False) * 100).round(2)
    summary = pd.DataFrame({"count": counts, "pct (%)": pcts})
    print(f"\n--- {col} (уникальных: {df[col].nunique()}) ---")
    print(summary)

# 4. Распределение Sales (с обрезкой до 95-го перцентиля для читаемости)
sales_95 = df["Sales"].quantile(0.95)
sns.histplot(df[df["Sales"] <= sales_95]["Sales"], bins=40, kde=True, ax=axes[0, 0], color="steelblue")
axes[0, 0].set_title(f"Распределение Sales (до 95% перцентиля: <= {sales_95:.0f}$)")

# 5. Boxplot для Sales (вся выборка)
sns.boxplot(y=df["Sales"], ax=axes[0, 1], color="steelblue")
axes[0, 1].set_title(f"Boxplot Sales, количество выбросов: {outliers_cnt(df['Sales'])}]")

# 6. Распределение Profit (от 5% до 95% перцентиля)
p05, p95 = df["Profit"].quantile([0.05, 0.95])
sns.histplot(
    df[(df["Profit"] >= p05) & (df["Profit"] <= p95)]["Profit"],
    bins=40,
    kde=True,
    ax=axes[1, 0],
    color="seagreen",
)
axes[1, 0].axvline(0, color="red", linestyle="--", linewidth=1)
axes[1, 0].set_title("Распределение Profit (5%–95% перцентили)")

# 7. Распределение Discount
sns.countplot(x=df["Discount"], ax=axes[1, 1], color="coral")
axes[1, 1].set_title("Частота уровней скидки (Discount)")
axes[1, 1].tick_params(axis="x", rotation=45)

plt.tight_layout()
output_file = FIGURES_DIR / "02_univariate_distributions.png"
plt.savefig(output_file, dpi=150)
print(f"\nГрафик сохранён в: {output_file}")
plt.show()
