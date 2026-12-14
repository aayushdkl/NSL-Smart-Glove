import pandas as pd
q = pd.read_csv("analysis_out/qc_per_file.csv")
bad = q[q.n_jumps > 10].sort_values("n_jumps", ascending=False)
print(bad[["path", "n_jumps", "max_jump", "hard_flags"]].head(10))
X = pd.read_csv(bad.iloc[0].path)
d = X[["pinky", "ring", "middle", "index", "thumb"]].diff().abs()
print(d[d.max(axis=1) > 30].round(0))