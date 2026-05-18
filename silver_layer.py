#!/home/swastik/Downloads/SaSCa2/.venv/bin/python
import pandas as pd
import re

df = pd.read_parquet("bronze_imdb.parquet")

df = df.drop_duplicates()
df = df.dropna()

df["sentiment"] = df["sentiment"].str.lower()
df["clean_review"] = df["review"].apply(lambda x: re.sub(r"[^a-zA-Z\s]", "", x).lower())

print("===== SILVER LAYER =====")
print(df[["clean_review", "sentiment"]].head())

df.to_parquet("silver_imdb.parquet", index=False)
print("Silver Layer Saved Successfully!")