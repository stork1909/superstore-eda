from pathlib import Path
import pandas as pd
pd.set_option("display.max_columns", None)  # выводить все столбцы без сокращений
pd.set_option("display.width", 1000)  # увеличить ширину строки в консоли
pd.set_option("display.max_colwidth", None)

DATA_PATH = Path('C:/Users/Дмитрий/PycharmProjects/superstore_eda/data/superstore.csv')
def load_dataset(path:Path) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(
        f"Не удалось прочитать файл {path} ни в одной кодировке.")

df = load_dataset(DATA_PATH)

#Изучаем таблицу
print("Размер таблицы (строки, столбцы):", df.shape)
print('Название столбцов:')
print(list(df.columns))
print(df.head())

# Сводка по пропускам + паспорт столбцов
missed_and_duplicated = pd.DataFrame({
    'dtypes': df.dtypes,
    'missing_cnt': df.isnull().sum(),
    'missing_pct':df.isnull().mean().round(2),
    'nunique':df.nunique(dropna=True)
     })

print('Сводка по пропускам + паспорт столбцов')
print(missed_and_duplicated)

# Полные дубликаты строк
full_duplicates = df.duplicated().sum()
print(f'Полные дубликаты строк: {full_duplicates} шт')

# Проверка ключевых полей (если есть Row ID / Order ID)
for col in ('Row ID', 'Order ID'):
    if col in df.columns:
        print(f'Уникальных значений в {col}: {df[col].nunique()} из {len(df)}')

# проверка аномалий в числах и датах
print("\n=== БАЗОВАЯ СТАТИСТИКА ЧИСЕЛ ===")
num_cols = [
    c
    for c in ["Sales", "Quantity", "Discount", "Profit"]
    if c in df.columns
]
print(df[num_cols].describe())

# Проверка прибыли
if "Profit" in df.columns:
    neg_profit_cnt = (df['Profit']<0).sum()
    print(f'Позиций с отрицательной маржой: {neg_profit_cnt}')

# Проверка скидок
if "Discount" in df.columns:
    discount_mean = (df['Discount'].mean()).round(2)
    big_discount_cnt = (df['Discount']>0.5).sum().round(2)
    print(f'Средний размер скидки:{discount_mean}, продаж с дисконтом больше 0,5: '
          f'{big_discount_cnt} шт')

# Проверка логики дат (Ship Date не должна быть раньше Order Date)
if {"Order Date", "Ship Date"}.issubset(df.columns):
  order_dt = pd.to_datetime(df["Order Date"], errors="coerce")
  ship_dt = pd.to_datetime(df["Ship Date"], errors="coerce")
  bad_dates = (ship_dt < order_dt).sum()
  print(f"Строк, где дата отгрузки раньше даты заказа: {bad_dates}")
  print(f"Период заказов: с {order_dt.min().date()} по {order_dt.max().date()}")
  print(f'Строк с пустыми датами в поле Order Date: {order_dt.isna().sum()}')
  print(f'Строк с пустыми датами в поле Ship Date: {ship_dt.isna().sum()}')



