import glob, os, math
from itertools import permutations
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

M, TAU, VENTANA = 3, 1, 40

def entropia_permutacion(x, m=M, tau=TAU):
    x = np.asarray(x, float)
    n = len(x) - (m - 1) * tau
    if n <= 0:
        return np.nan
    conteo = {p: 0 for p in permutations(range(m))}
    for i in range(n):
        ventana = x[i:i + m * tau:tau]
        patron = tuple(np.argsort(ventana, kind="mergesort"))   # empates: orden de aparicion
        conteo[patron] += 1
    p = np.array([c for c in conteo.values() if c > 0]) / n
    return float(-(p * np.log(p)).sum() / np.log(math.factorial(m)))

def movil(serie, v=VENTANA):
    vals = serie.values
    return pd.Series([entropia_permutacion(vals[i - v:i]) for i in range(v, len(vals) + 1)],
                     index=serie.index[v - 1:])

df = cargar_base().set_index("fecha")
print(f"Entropia de permutacion global (m={M}, tau={TAU}): {entropia_permutacion(df['casos']):.4f}"
      "   (0 = totalmente regular, 1 = aleatoria)")
H = movil(df["casos"])
out = pd.DataFrame({"HNP_real": H})

print("\nComparacion en el conjunto de prueba:")
filas = []
for f in sorted(glob.glob(f"{RES_DIR}/pred_*.csv")):
    nombre = os.path.basename(f)[5:-4]
    p = pd.read_csv(f, parse_dates=["fecha"]).set_index("fecha")
    filas.append((nombre, entropia_permutacion(p["real"]), entropia_permutacion(p["prediccion"])))
    if len(p) > VENTANA:
        out[f"HNP_{nombre}"] = movil(p["prediccion"])
if filas:
    print(pd.DataFrame(filas, columns=["modelo", "HNP_real", "HNP_predicho"]).round(4).to_string(index=False))

plt.figure(figsize=(11, 4.5)); ax = plt.gca()
ax.plot(out.index, out["HNP_real"], label="real", lw=1.5)
for c in out.columns[1:]:
    ax.plot(out.index, out[c], ls="--", lw=1, label=c[4:])
ax.set_ylabel(f"H_NP (ventana {VENTANA} d)")
ax2 = ax.twinx(); ax2.plot(df.index, df["casos"], color="gray", alpha=.3, lw=.8)
ax.legend(fontsize=7); plt.title(f"Entropia de permutacion (m={M}, tau={TAU})")
plt.tight_layout(); plt.savefig(f"{RES_DIR}/entropia_permutacion.png", dpi=130); plt.close()
out.to_csv(f"{RES_DIR}/entropia_permutacion.csv")
