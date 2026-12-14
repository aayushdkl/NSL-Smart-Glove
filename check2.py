import pandas as pd, glob, os
rows = []
for p in glob.glob("dataset/*/*/*.csv"):
    X = pd.read_csv(p).iloc[:, :5].to_numpy()
    rows.append([p.split(os.sep)[-2], *((X > 5) & (X < 95)).mean(0)])
df = pd.DataFrame(rows, columns=["person", "pinky", "ring", "middle", "index", "thumb"])
print(df.groupby("person").mean().round(2))