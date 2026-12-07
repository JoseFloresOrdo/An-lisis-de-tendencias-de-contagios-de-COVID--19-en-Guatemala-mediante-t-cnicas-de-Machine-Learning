import itertools, warnings
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from common import *

warnings.filterwarnings("ignore")
d, train, test = cargar_dataset()
y_tr, y_te = train["casos"].reset_index(drop=True), test["casos"].reset_index(drop=True)

print(f"ADF serie original: p-valor = {adfuller(y_tr)[1]:.4g}  (p<0.05 => estacionaria)")
mejor = (None, np.inf)
for p, dd, q in itertools.product(range(0, 4), range(0, 3), range(0, 3)):
    try:
        aic = ARIMA(y_tr, order=(p, dd, q)).fit().aic
    except Exception:
        continue
    if aic < mejor[1]:
        mejor = ((p, dd, q), aic)
print(f"Orden elegido (p,d,q) = {mejor[0]}  AIC={mejor[1]:.1f}")

ajuste = ARIMA(y_tr, order=mejor[0]).fit()
print(ajuste.summary().tables[1])

ext = ajuste.apply(y_te, refit=False)
pred = np.clip(ext.fittedvalues.values, 0, None)
guardar_resultados("arima", test["fecha"], y_te, pred, {"orden": list(mejor[0])})
grafica_prediccion("arima", test["fecha"], y_te, pred)
