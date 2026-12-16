"""Stage 2: Fe pickup at MP Decomposer bottom (corrosion indicator).
Data: values read BY EYE from the trend chart (failure report p.12), so approximate."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, LeaveOneOut, cross_val_predict, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# date, urea load %, bottom temp C, passivation air NMC/h, Fe ppm
rows = """08-09,117.5,157.8,570,0.68
08-11,117.2,157.2,570,0.71
08-14,117.2,156.0,570,0.62
08-17,117.3,156.1,570,0.78
08-20,117.0,156.1,570,0.71
08-23,117.4,156.0,570,0.53
08-25,117.3,156.2,570,0.87
08-27,117.4,156.1,570,0.84
08-30,117.3,156.0,570,0.88
09-01,116.7,156.1,569,0.83
09-03,116.6,156.0,570,0.83
09-06,116.5,156.0,570,0.79
09-08,116.5,155.8,570,0.94
09-09,116.5,155.5,570,0.89
09-13,116.4,155.9,570,0.89
09-15,116.5,156.0,570,0.56
09-17,116.8,156.0,570,0.80
09-21,100.2,152.2,571,0.80
09-22,100.5,152.0,590,0.73
09-24,108,153.3,595,0.89
09-27,118,155.8,590,0.74
09-29,118.3,156.5,595,0.70
10-01,118.4,156.5,595,0.58
10-04,114,156.0,595,0.62
10-07,118.3,156.5,595,0.60
10-11,118.0,156.5,593,0.56
10-14,117.9,156.9,594,0.57
10-18,115.6,157.0,595,0.31
10-21,115.6,157.1,595,0.31
10-23,114.6,157.1,595,0.29"""
df = pd.DataFrame([r.split(",") for r in rows.split("\n")], columns=["date","load","temp","air","fe"])
df[["load","temp","air","fe"]] = df[["load","temp","air","fe"]].astype(float)
df["date"] = pd.to_datetime("2021-" + df.date)
df.to_csv("mpd_data.csv", index=False)

# Preprocessing. Low-load points are real process tests, not errors, so no outlier removal.
print("Missing values:", int(df.isna().sum().sum()))
df["days"] = (df.date - df.date.min()).dt.days   # exposure time since first Fe sample
X, y = df[["load","temp","air","days"]], df.fe
loo = LeaveOneOut()   # only 30 samples: a single train/test split would be unreliable

def report(name, model):
    p = cross_val_predict(model, X, y, cv=loo)
    print(f"{name}: R2={r2_score(y,p):.3f} RMSE={mean_squared_error(y,p)**0.5:.3f} ppm MAE={mean_absolute_error(y,p):.3f} ppm")
    return p

report("Baseline (linear)", make_pipeline(StandardScaler(), LinearRegression()))
grid = GridSearchCV(RandomForestRegressor(random_state=42),
        {"n_estimators":[50], "max_depth":[2,4], "min_samples_leaf":[1,3], "max_features":[1,3]},
        cv=KFold(5, shuffle=True, random_state=42), scoring="neg_root_mean_squared_error")
# nested: tuning is repeated inside every LOO fold, so the score is not biased
p = report("Optimized (random forest)", grid)
grid.fit(X, y); print("Best parameters:", grid.best_params_)
print("Importance:", dict(zip(X.columns, grid.best_estimator_.feature_importances_.round(2))))

plt.scatter(y, p); plt.plot([0.25,1],[0.25,1],"k--")
plt.xlabel("Measured Fe (ppm)"); plt.ylabel("Predicted Fe (ppm)"); plt.title("Parity plot (leave-one-out)")
plt.savefig("parity_plot.png", dpi=150)
