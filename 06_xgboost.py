import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from common import *

d, train, test = cargar_dataset()
grid = {"n_estimators": [200, 500], "max_depth": [3, 5],
        "learning_rate": [0.03, 0.1], "subsample": [0.8, 1.0]}
gs = GridSearchCV(XGBRegressor(random_state=SEMILLA, n_jobs=-1, objective="reg:squarederror"),
                  grid, cv=TimeSeriesSplit(5), scoring="neg_root_mean_squared_error", n_jobs=1)
gs.fit(train[FEATURES], train["casos"])
print("Mejores hiperparametros:", gs.best_params_)
xgb = gs.best_estimator_
pred = np.clip(xgb.predict(test[FEATURES]), 0, None)

imp = sorted(zip(FEATURES, xgb.feature_importances_), key=lambda x: -x[1])
print("\nFeature importance (gain):")
for n, v in imp:
    print(f"  {n:14s}: {v:.4f}")
plt.figure(figsize=(7, 4.5))
plt.barh([n for n, _ in imp][::-1], [float(v) for _, v in imp][::-1])
plt.title("Importancia de variables - XGBoost"); plt.tight_layout()
plt.savefig(f"{RES_DIR}/importancia_xgboost.png", dpi=130); plt.close()

from sklearn.inspection import permutation_importance

perm = permutation_importance(xgb, test[FEATURES], test["casos"], n_repeats=10,
                              random_state=SEMILLA, n_jobs=-1)
print("\nImportancia por permutacion (prueba):")
for n, v in sorted(zip(FEATURES, perm.importances_mean), key=lambda x: -x[1]):
    print(f"  {n:14s}: {v:.4f}")

o = np.argsort(perm.importances_mean)
plt.figure(figsize=(7, 4.5))
plt.barh(np.array(FEATURES)[o], perm.importances_mean[o], xerr=perm.importances_std[o])
plt.title("Importancia por permutacion (prueba) - XGBoost"); plt.tight_layout()
plt.savefig(f"{RES_DIR}/importancia_permutacion_xgboost.png", dpi=130); plt.close()

guardar_resultados("xgboost", test["fecha"], test["casos"], pred,
                   {"hiperparametros": gs.best_params_,
                    "importancia": {n: float(v) for n, v in imp}})
grafica_prediccion("xgboost", test["fecha"], test["casos"], pred)
