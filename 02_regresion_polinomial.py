import numpy as np
from numpy.polynomial import polynomial as P
from common import *

d, train, test = cargar_dataset()
t0 = train["t"].mean(); s0 = train["t"].std()
z = lambda t: (t - t0) / s0     

sub = int(len(train) * 0.8)
tr, va = train.iloc[:sub], train.iloc[sub:]
print("Seleccion de grado (RMSE en validacion):")
mejor, mejor_rmse = 1, np.inf
for g in range(1, 11):
    c = P.polyfit(z(tr["t"]), tr["casos"], g)
    rmse = metricas(va["casos"], P.polyval(z(va["t"]), c))["RMSE"]
    print(f"  grado {g:2d}: RMSE={rmse:.1f}")
    if rmse < mejor_rmse:
        mejor, mejor_rmse = g, rmse
print(f"-> grado elegido: {mejor}  (riesgo de sobreajuste: ver seccion 6.4)")

c = P.polyfit(z(train["t"]), train["casos"], mejor)
pred = np.clip(P.polyval(z(test["t"]), c), 0, None)
guardar_resultados("regresion_polinomial", test["fecha"], test["casos"], pred, {"grado": mejor})
grafica_prediccion("regresion_polinomial", test["fecha"], test["casos"], pred)
