import glob, os, math
from itertools import permutations
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import *

VENT_PERM, M, TAU = 40, 3, 1
VENT_SH, N_BINS = 30, 8
BLOQUE, N_BOOT = 7, 2000
rng = np.random.default_rng(42)

def hnp(x, m=M, tau=TAU):
    x = np.asarray(x, float); n = len(x) - (m - 1) * tau
    c = {p: 0 for p in permutations(range(m))}
    for i in range(n):
        c[tuple(np.argsort(x[i:i + m * tau:tau], kind="mergesort"))] += 1
    p = np.array([v for v in c.values() if v > 0]) / n
    return float(-(p * np.log(p)).sum() / np.log(math.factorial(m)))

def shannon(x, bordes):
    x = np.clip(np.asarray(x, float), bordes[0], bordes[-1])
    h, _ = np.histogram(x, bins=bordes); p = h[h > 0] / h.sum()
    return float(-(p * np.log(p)).sum())

base = cargar_base().set_index("fecha")["casos"]
bordes = np.unique(np.quantile(base, np.linspace(0, 1, N_BINS + 1))); bordes[-1] += 1e-9

H_perm = pd.Series({base.index[i]: hnp(base.values[i - VENT_PERM:i]) for i in range(VENT_PERM, len(base))})
H_sh = pd.Series({base.index[i]: shannon(base.values[i - VENT_SH:i], bordes) for i in range(VENT_SH, len(base))})
nivel = base.shift(1).rolling(7).mean()

def boot_ci(x, y):
    n = len(x); nb = math.ceil(n / BLOQUE); r = []
    for _ in range(N_BOOT):
        ini = rng.integers(0, n - BLOQUE + 1, nb)
        idx = np.concatenate([np.arange(i, i + BLOQUE) for i in ini])[:n]
        r.append(spearmanr(x[idx], y[idx])[0])
    return np.nanpercentile(r, [2.5, 97.5])

filas = []
for f in sorted(glob.glob(f"{RES_DIR}/pred_*.csv")):
    nombre = os.path.basename(f)[5:-4]
    p = pd.read_csv(f, parse_dates=["fecha"]).set_index("fecha")
    err = (p["real"] - p["prediccion"]).abs() / nivel.reindex(p.index)
    for medida, H in (("permutacion", H_perm), ("shannon", H_sh)):
        d = pd.DataFrame({"H": H.reindex(p.index), "err": err}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(d) < 20 or d["err"].nunique() < 3 or d["H"].nunique() < 3:
            continue   # modelos constantes: no hay variacion que correlacionar
        rho, pv = spearmanr(d["H"], d["err"]); lo, hi = boot_ci(d["H"].values, d["err"].values)
        filas.append({"modelo": nombre, "entropia": medida, "n_dias": len(d),
                      "spearman": round(rho, 3), "IC95_bootstrap": f"[{lo:.2f}, {hi:.2f}]",
                      "p_ingenuo": round(pv, 3), "IC_incluye_0": bool(lo <= 0 <= hi)})
out = pd.DataFrame(filas)
os.makedirs(RES_DIR, exist_ok=True); out.to_csv(f"{RES_DIR}/entropia_vs_error.csv", index=False)
print(out.to_string(index=False))
