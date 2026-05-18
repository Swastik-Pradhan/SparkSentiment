#!/home/swastik/Downloads/SaSCa2/.venv/bin/python
import pandas as pd

df = pd.read_parquet("silver_imdb.parquet")

df["review_length"] = df["clean_review"].apply(len)

summary = df.groupby("sentiment").size().reset_index(name="count")

print("===== GOLD LAYER =====")
print(summary)
print(df[["clean_review", "review_length", "sentiment"]].head())

df.to_parquet("gold_imdb.parquet", index=False)
print("Gold Layer Saved Successfully!")