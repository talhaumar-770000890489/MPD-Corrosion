import streamlit as st, pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

st.set_page_config(page_title="MP Decomposer Corrosion Monitor", layout="wide")
COLS = ["load", "temp", "air", "days"]
NAMES = ["Urea load", "Bottom temperature", "Passivation air", "Exposure days"]

@st.cache_resource
def train():
    df = pd.read_csv("mpd_data.csv", parse_dates=["date"])
    df["days"] = (df.date - df.date.min()).dt.days
    X, y = df[COLS], df.fe
    rf = RandomForestRegressor(n_estimators=50, max_depth=4, max_features=1, min_samples_leaf=1, random_state=42)
    preds = {"Linear baseline": cross_val_predict(LinearRegression(), X, y, cv=LeaveOneOut()),
             "Optimized random forest": cross_val_predict(rf, X, y, cv=LeaveOneOut())}
    return df, rf.fit(X, y), preds

df, model, preds = train()

st.title("MP Decomposer corrosion monitor")
st.write("Predicts iron (Fe) in the Medium Pressure Decomposer bottom solution of a urea plant. "
         "Iron pickup is a sign that the SS 316L tubes are losing their protective oxide film.")
st.markdown("**System boundary:** decomposer exchanger and bottom holder, about 17 kg/cm²g.  \n"
            "**Features:** live Fe estimate, model comparison, diagnostic plots and engineering interpretation.")
st.warning("Student model trained on 30 approximate points read from a trend graph. Not for plant decisions.")

st.header("Operating conditions")
vals = []
for col, name, label, c in zip(COLS, NAMES, ["Urea load (%)", "Bottom temperature (°C)", "Passivation air (NMC/h)", "Days since first Fe sample"], st.columns(4)):
    lo, hi = float(df[col].min()), float(df[col].max())
    vals.append(c.slider(label, lo, hi, float(df[col].median())))
x = pd.DataFrame([vals], columns=COLS)
st.metric("Predicted Fe at decomposer bottom", f"{model.predict(x)[0]:.2f} ppm")
st.caption("Sliders are limited to the data range. Combinations not seen in the data are less reliable.")

st.header("Model performance (leave-one-out)")
st.table(pd.DataFrame([{"Model": k, "R²": round(r2_score(df.fe, p), 3),
    "RMSE (ppm)": round(mean_squared_error(df.fe, p) ** 0.5, 3),
    "MAE (ppm)": round(mean_absolute_error(df.fe, p), 3)} for k, p in preds.items()]).set_index("Model"))
st.write("**Preprocessing:** there are no missing values. Low-load points are real process tests, so they are kept. "
         "Trees need no feature scaling. Leave-one-out is used because one test split of 30 points would be unstable.  \n"
         "**Model choice:** linear regression is a simple, readable baseline. A random forest can follow nonlinear "
         "effects and interactions. Depth, leaf size and features per split were tuned in the Stage 2 script.")

p = preds["Optimized random forest"]
a, b = st.columns(2)
fig, ax = plt.subplots(); ax.scatter(df.fe, p); ax.plot([.25, 1], [.25, 1], "k--")
ax.set(xlabel="Measured Fe (ppm)", ylabel="Predicted Fe (ppm)", title="Parity plot"); a.pyplot(fig)
a.write("Points near the dashed line are good predictions. Scatter reflects graph-reading error and factors "
        "the model does not see, such as tube chemistry and local air distribution.")
fig, ax = plt.subplots(); ax.scatter(p, df.fe - p); ax.axhline(0, color="k", ls="--")
ax.set(xlabel="Predicted Fe (ppm)", ylabel="Residual (ppm)", title="Residual plot"); b.pyplot(fig)
b.write("Residual is measured minus predicted. Large residuals are sudden Fe swings that slow process "
        "variables cannot explain, for example sampling variation or loose corrosion product.")

a, b = st.columns(2)
fig, ax = plt.subplots(); ax.barh(NAMES, model.feature_importances_); ax.set_title("Feature importance"); fig.tight_layout(); a.pyplot(fig)
a.write("Exposure time carries much of the signal. Fe fell late in the run while several changes acted together "
        "(more air, lower temperature history). Importance shows association, not cause.")
feat = b.selectbox("Sensitivity of predicted Fe to", COLS, format_func=lambda c: NAMES[COLS.index(c)])
grid = np.linspace(df[feat].min(), df[feat].max(), 60)
G = pd.concat([x] * 60, ignore_index=True); G[feat] = grid
fig, ax = plt.subplots(); ax.plot(grid, model.predict(G)); ax.set(xlabel=NAMES[COLS.index(feat)], ylabel="Predicted Fe (ppm)"); b.pyplot(fig)
b.write("One input changes while the others stay at slider values. Compare the curve with the theory below.")

st.header("Chemical engineering interpretation")
st.markdown("""
- **Temperature:** corrosion kinetics speed up with temperature (rule of thumb: rate doubles per 10 °C). The damage was worst near the hot condensate inlet.
- **Passivation air:** oxygen keeps the chromium oxide film intact. Without it, the steel goes into fast active corrosion.
- **Load:** load changes flow, heat duty and residence time, so its effect is mixed with temperature and oxygen supply.
- **Metallurgy (not a model input):** the failure analysis linked the damage mainly to low Cr and Ni in the tubes. Operating variables alone cannot capture this.
- **Limits:** if a sensitivity curve disagrees with theory, trust the theory. Variables changed together in the data, so the model cannot separate their effects. Plugging of tubes and shutdowns are outside its range.
""")
