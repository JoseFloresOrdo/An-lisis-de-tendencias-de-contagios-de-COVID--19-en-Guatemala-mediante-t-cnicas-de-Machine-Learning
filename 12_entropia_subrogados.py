import math
from itertools import permutations
import numpy as np, pandas as pd
from common import *

M, VENTANA, N_SUB = 3, 40, 2000
rng = np.random.default_rng(SEMILLA)

def patrones(x, tau=1):
    x = np.asarray(x, float)
    c = {p: 0 for p in permutations(range(M))}
    for i in range(len(x) - (M - 1) * tau):
        c[tuple(int(k) for k in np.argsort(x[i:i + M * tau:tau], kind="mergesort"))] += 1
    return c

def hnp(x, tau=1):
    p = np.array([v for v in patrones(x, tau).values() if v > 0], float); p /= p.sum()
    return float(-(p * np.log(p)).sum() / np.log(math.factorial(M)))

movil = lambda x: np.array([hnp(x[i - VENTANA:i]) for i in range(VENTANA, len(x) + 1)])
s = cargar_base().set_index("fecha")["casos"]
x = s.values

razon = s / s.rolling(7, center=True).mean()
factor = razon.groupby(s.index.dayofweek).median()
factor /= factor.mean()
sin_ciclo = x / factor.reindex(s.index.dayofweek).values
ciclo = factor.reindex(s.index.dayofweek).values

azar = np.array([hnp(rng.permutation(x)) for _ in range(N_SUB)])
azar_v = np.array([hnp(rng.permutation(x)[:VENTANA]) for _ in range(N_SUB)])
print("Factor por dia (0 = lunes):", factor.round(2).to_dict())
for n, v in (("real", x), ("sin ciclo semanal", sin_ciclo), ("ciclo exacto", ciclo)):
    w = movil(v)
    print(f"{n:18s} global {hnp(v):.3f} | ventanas: media {w.mean():.3f}, min {w.min():.3f}, max {w.max():.3f}")
print(f"{'barajada':18s} global {azar.mean():.3f}, IC95 [{np.percentile(azar, 2.5):.3f}, {np.percentile(azar, 97.5):.3f}], "
      f"min {azar.min():.3f} | ventanas: media {azar_v.mean():.3f}, P5 {np.percentile(azar_v, 5):.3f}")
print(f"p (barajada <= real): {(1 + (azar <= hnp(x)).sum()) / (N_SUB + 1):.4f}")
print(f"Ventanas reales por debajo del P5 del azar: {(movil(x) < np.percentile(azar_v, 5)).mean():.1%}")
tot = len(x) - 2
print("Frecuencia de patrones (real):", {k: round(v / tot, 3) for k, v in patrones(x).items()})

import glob, os
from scipy.stats import rankdata
N_BINS, VENT_SH, BLOQUE, N_BOOT = 8, 30, 7, 2000
bordes = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1))); bordes[-1] += 1e-9

def shannon(v):
    h, _ = np.histogram(np.clip(v, bordes[0], bordes[-1]), bins=bordes); p = h[h > 0] / h.sum()
    return float(-(p * np.log(p)).sum())

H = pd.DataFrame({"permutacion": [hnp(x[i - VENTANA:i]) for i in range(VENTANA, len(x))],
                  "shannon": [shannon(x[i - VENT_SH:i]) for i in range(VENTANA, len(x))]}, index=s.index[VENTANA:])
nivel = s.shift(1).rolling(7).mean()
rho = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]

def parcial(a, b, c):                       
    ab, ac, bc = rho(a, b), rho(a, c), rho(b, c)
    return (ab - ac * bc) / np.sqrt((1 - ac ** 2) * (1 - bc ** 2))

def ic(f, *v):
    n, r = len(v[0]), []
    for _ in range(N_BOOT):
        k = np.concatenate([np.arange(i, i + BLOQUE) for i in
                            rng.integers(0, n - BLOQUE + 1, math.ceil(n / BLOQUE))])[:n]
        r.append(f(*[w[k] for w in v]))
    return "[%.2f, %.2f]" % tuple(np.nanpercentile(r, [2.5, 97.5]))

filas = []
for f in sorted(glob.glob(f"{RES_DIR}/pred_*.csv")):
    p = pd.read_csv(f, parse_dates=["fecha"]).set_index("fecha")
    e, n = (p["real"] - p["prediccion"]).abs().values, nivel.reindex(p.index).values
    for m in H:
        h = H[m].reindex(p.index).values
        filas.append({"modelo": os.path.basename(f)[5:-4], "entropia": m,
                      "rho_relativo": rho(h, e / n), "rho_absoluto": rho(h, e), "IC95_abs": ic(rho, h, e),
                      "rho_abs_sin_nivel": parcial(h, e, n), "IC95_sin_nivel": ic(parcial, h, e, n),
                      "empates": int((np.diff(p["prediccion"]) == 0).sum())})
tabla = pd.DataFrame(filas)
print("\nrho(entropia, nivel de casos):", {m: round(rho(H[m].reindex(p.index).values, n), 2) for m in H})
print(tabla.round(2).to_string(index=False))
tabla.to_csv(f"{RES_DIR}/entropia_error_absoluto.csv", index=False)
