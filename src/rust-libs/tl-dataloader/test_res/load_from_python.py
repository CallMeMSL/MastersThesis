import polars as pl
import numpy as np
from io import BytesIO

# quick example on how to load the features from python, if you want to analyze them in any way

df = pl.read_parquet("ut.parquet")
f = df["features"]
sample_array = np.load(BytesIO(f[0]))

print(list(sample_array.flatten()))
