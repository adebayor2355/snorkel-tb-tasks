from sklearn.datasets import load_breast_cancer
import pandas as pd
 
data = load_breast_cancer(as_frame=True)
df = data.frame
df["target"] = data.target
 
# Use a subset to keep things fast in Docker
df_small = df.sample(n=200, random_state=42)
df_small.to_csv("tests/data.csv", index=False)
print("Wrote tests/data.csv with shape:", df_small.shape)
