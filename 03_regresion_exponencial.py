import numpy as np
from scipy.optimize import curve_fit
from common import *

d, train, test = cargar_dataset()
tt = train["t"].values.astype(float); T0 = tt.min()
f = lambda t, a, b: a * np.exp(b * (t - T0))

b0, la0 = np.polyfit(tt - T0, np.log(train["casos"].clip(lower=1)), 1)
(a, b), _ = curve_fit(f, tt, train["casos"], p0=[np.exp(la0), b0], maxfev=20000)
print(f"Modelo: casos = {a:.3f} * exp({b:.5f} * (t - {T0:.0f}))")
if b > 0:
    print(f"Tiempo de duplicacion: {np.log(2)/b:.1f} dias")
pred = np.clip(f(test["t"].values.astype(float), a, b), 0, 1e9)
guardar_resultados("regresion_exponencial", test["fecha"], test["casos"], pred)
grafica_prediccion("regresion_exponencial", test["fecha"], test["casos"], pred)
