#!/home/swastik/Downloads/SaSCa2/.venv/bin/python
import pandas as pd

df = pd.read_csv("IMDB Dataset.csv")

print("===== BRONZE LAYER =====")
print(df.head())
print(df.dtypes)

df.to_parquet("bronze_imdb.parquet", index=False)
print("Bronze Layer Saved Successfully!")