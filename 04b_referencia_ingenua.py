from common import *

d, train, test = cargar_dataset()
for nombre, col in (("referencia_lag1", "casos_lag1"), ("referencia_lag7", "casos_lag7")):
    pred = test[col].values
    guardar_resultados(nombre, test["fecha"], test["casos"], pred)
