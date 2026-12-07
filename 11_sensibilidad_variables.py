import math
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from common import *

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None
    print("xgboost no esta instalado: se omite ese modelo")

N_SEMILLAS, BLOQUE, N_BOOT = 20, 7, 5000
d, train, test = cargar_dataset()
ytr, y = train["casos"], test["casos"].values
VAC, MUE = ["vacunacion"], ["muertes_lag1", "muertes_ma7"]
for v in VAC + MUE:
    assert v in FEATURES, f"{v} no esta en FEATURES; ajuste los nombres"
CONJUNTOS = {
    "todas": list(FEATURES),
    "sin_vacunacion": [f for f in FEATURES if f not in VAC],
    "sin_fallecimientos": [f for f in FEATURES if f not in MUE],
    "sin_ambas": [f for f in FEATURES if f not in VAC + MUE],
}

def buscar(modelo, malla):
    gs = GridSearchCV(modelo, malla, cv=TimeSeriesSplit(5),
                      scoring="neg_root_mean_squared_error", n_jobs=-1)
    return gs.fit(train[FEATURES], ytr).best_params_

hp_rf = buscar(RandomForestRegressor(random_state=SEMILLA),
               {"n_estimators": [200, 400], "max_depth": [None, 8, 16],
                "min_samples_leaf": [1, 3, 5], "max_features": [0.5, 1.0]})
print("Random Forest:", hp_rf)
MODELOS = {"regresion_lineal": (lambda s: LinearRegression(), 1),
           "random_forest": (lambda s: RandomForestRegressor(random_state=s, n_jobs=-1, **hp_rf), N_SEMILLAS)}
if XGBRegressor:
    hp_xgb = buscar(XGBRegressor(random_state=SEMILLA, n_jobs=1, objective="reg:squarederror"),
                    {"n_estimators": [200, 500], "max_depth": [3, 5],
                     "learning_rate": [0.03, 0.1], "subsample": [0.8, 1.0]})
    print("XGBoost:", hp_xgb)
    MODELOS["xgboost"] = (lambda s: XGBRegressor(random_state=s, n_jobs=-1,
                                                 objective="reg:squarederror", **hp_xgb), N_SEMILLAS)

def evaluar(preds):
    e = preds - y                                   # semillas x dias
    rmse = np.sqrt((e ** 2).mean(axis=1))
    r2 = 1 - (e ** 2).sum(axis=1) / ((y - y.mean()) ** 2).sum()
    return {"MAE": np.abs(e).mean(), "RMSE": rmse.mean(), "RMSE_min": rmse.min(),
            "RMSE_max": rmse.max(), "R2": r2.mean(), "sesgo": e.mean()}

def rmse_cv(crear, n, cols):
    r = []
    for s in range(min(n, 5)):
        for i, j in TimeSeriesSplit(5).split(train):
            m = crear(s).fit(train[cols].iloc[i], ytr.iloc[i])
            p = np.clip(m.predict(train[cols].iloc[j]), 0, None)
            r.append(np.sqrt(((ytr.values[j] - p) ** 2).mean()))
    return np.mean(r)

filas, perdida = [], {}
ref = test["casos_lag7"].values[None, :]
filas.append({"modelo": "referencia_lag7", "variables": "-", **evaluar(ref)})
perdida["referencia_lag7"] = ((ref - y) ** 2).mean(axis=0)
for nombre, (crear, n) in MODELOS.items():
    for conj, cols in CONJUNTOS.items():
        P = np.array([np.clip(crear(s).fit(train[cols], ytr).predict(test[cols]), 0, None) for s in range(n)])
        filas.append({"modelo": nombre, "variables": conj, **evaluar(P), "RMSE_cv": rmse_cv(crear, n, cols)})
        perdida[nombre, conj] = ((P - y) ** 2).mean(axis=0)     
tabla = pd.DataFrame(filas)
print(tabla.round(3).to_string(index=False))
tabla.to_csv(f"{RES_DIR}/sensibilidad_variables.csv", index=False)

rng = np.random.default_rng(SEMILLA)
L = len(y)
idx = np.array([np.concatenate([np.arange(a, a + BLOQUE) for a in
                rng.integers(0, L - BLOQUE + 1, math.ceil(L / BLOQUE))])[:L] for _ in range(N_BOOT)])
print("\nDiferencia de ECM (A - B); negativo favorece a A")
pares = [(("regresion_lineal", "todas"), "referencia_lag7")]
for m in MODELOS:
    pares += [((m, "sin_ambas"), (m, "todas")), ((m, "sin_ambas"), "referencia_lag7")]
    if m != "regresion_lineal":
        pares.append(((m, "sin_ambas"), ("regresion_lineal", "sin_ambas")))
for a, b in pares:
    v = perdida[a] - perdida[b]
    lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
    print(f"  {a} - {b}: {v.mean():,.0f}  IC95 [{lo:,.0f}, {hi:,.0f}]  incluye 0: {lo <= 0 <= hi}")

print("\nVacunacion: maximo entrenamiento %.2f, minimo prueba %.2f"
      % (train["vacunacion"].max(), test["vacunacion"].min()))
for nombre, (crear, _) in MODELOS.items():
    if nombre == "regresion_lineal":
        continue
    m = crear(SEMILLA).fit(train[FEATURES], ytr)
    tope = test[FEATURES].copy(); tope["vacunacion"] = train["vacunacion"].max()
    print(f"  {nombre}: cambio maximo al fijar la vacunacion en el maximo del entrenamiento = "
          f"{np.abs(m.predict(tope) - m.predict(test[FEATURES])).max():.4f} casos")
