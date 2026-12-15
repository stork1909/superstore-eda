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

