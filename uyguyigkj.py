import pandas as pd
X = pd.read_csv("dataset/slowcurl/Sudarshan/S01_sample_001.csv")
print(X[["ring"]].iloc[::6].round(0).T.to_string())