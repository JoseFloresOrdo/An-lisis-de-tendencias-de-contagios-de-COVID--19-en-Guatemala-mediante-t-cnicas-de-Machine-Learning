import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
from common import *

d, train, test = cargar_dataset()
modelo = LinearRegression().fit(train[FEATURES], train["casos"])
pred = np.clip(modelo.predict(test[FEATURES]), 0, None)

print("Coeficientes:")
print(f"  intercepto: {modelo.intercept_:.4f}")
for n, c in zip(FEATURES, modelo.coef_):
    print(f"  {n:14s}: {c:.4f}")

res = train["casos"] - modelo.predict(train[FEATURES])
Xc = sm.add_constant(train[FEATURES])
print("\nSupuestos del modelo (entrenamiento):")
print(f"  Independencia (Durbin-Watson, ~2 ideal): {durbin_watson(res):.3f}")
print(f"  Varianza constante (Breusch-Pagan) p-valor: {het_breuschpagan(res, Xc)[1]:.4g}")
print(f"  Normalidad (Jarque-Bera) p-valor: {stats.jarque_bera(res)[1]:.4g}")
vif = [variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])]
print("  Multicolinealidad (VIF, >10 problematico):")
for n, v in zip(FEATURES, vif):
    print(f"    {n:14s}: {v:.1f}")

guardar_resultados("regresion_lineal", test["fecha"], test["casos"], pred)
grafica_prediccion("regresion_lineal", test["fecha"], test["casos"], pred)
