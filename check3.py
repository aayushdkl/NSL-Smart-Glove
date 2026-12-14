import pandas as pd, glob, os
rows = []
for p in glob.glob("dataset/*/*/*.csv"):
    X = pd.read_csv(p).iloc[:, :5].to_numpy()
    rows.append([p.split(os.sep)[-2], *(X <= 0.5).mean(0), *(X >= 99.5).mean(0)])
cols = ["person"] + [f"{n}_at0" for n in ["pinky","ring","middle","index","thumb"]] \
                  + [f"{n}_at100" for n in ["pinky","ring","middle","index","thumb"]]
df = pd.DataFrame(rows, columns=cols).groupby("person").mean().round(2)
print(df.loc[["Biraj", "Nigah", "Yogesh", "Pujan", "Pratik"]].T)