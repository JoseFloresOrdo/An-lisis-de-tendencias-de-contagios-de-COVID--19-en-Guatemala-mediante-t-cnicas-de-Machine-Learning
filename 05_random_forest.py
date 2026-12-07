import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.inspection import permutation_importance
from common import *

d, train, test = cargar_dataset()
grid = {"n_estimators": [200, 400], "max_depth": [None, 8, 16],
        "min_samples_leaf": [1, 3, 5], "max_features": [0.5, 1.0]}
gs = GridSearchCV(RandomForestRegressor(random_state=SEMILLA, n_jobs=-1), grid,
                  cv=TimeSeriesSplit(5), scoring="neg_root_mean_squared_error", n_jobs=-1)
gs.fit(train[FEATURES], train["casos"])
print("Mejores hiperparametros:", gs.best_params_)
rf = gs.best_estimator_
pred = np.clip(rf.predict(test[FEATURES]), 0, None)

imp = sorted(zip(FEATURES, rf.feature_importances_), key=lambda x: -x[1])
perm = permutation_importance(rf, test[FEATURES], test["casos"], n_repeats=10,
                              random_state=SEMILLA, n_jobs=-1)
print("\nFeature importance (impureza):")
for n, v in imp:
    print(f"  {n:14s}: {v:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].barh([n for n, _ in imp][::-1], [v for _, v in imp][::-1]); ax[0].set_title("Importancia (impureza)")
o = np.argsort(perm.importances_mean)
ax[1].barh(np.array(FEATURES)[o], perm.importances_mean[o], xerr=perm.importances_std[o])
ax[1].set_title("Importancia por permutacion (prueba)")
plt.tight_layout(); plt.savefig(f"{RES_DIR}/importancia_random_forest.png", dpi=130); plt.close()

guardar_resultados("random_forest", test["fecha"], test["casos"], pred,
                   {"hiperparametros": gs.best_params_,
                    "importancia": {n: float(v) for n, v in imp}})
grafica_prediccion("random_forest", test["fecha"], test["casos"], pred)
