import glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

VENTANA, N_BINS = 30, 8

def shannon(x, bordes):
    x = np.clip(np.asarray(x, float), bordes[0], bordes[-1])   # <-- parche
    h, _ = np.histogram(x, bins=bordes)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log(p)).sum())          # logaritmo natural (nats)

def shannon_movil(serie, bordes, v=VENTANA):
    vals = serie.values
    return pd.Series([shannon(vals[i - v:i], bordes) for i in range(v, len(vals) + 1)],
                     index=serie.index[v - 1:])

df = cargar_base().set_index("fecha")
bordes = np.quantile(df["casos"], np.linspace(0, 1, N_BINS + 1))
bordes = np.unique(bordes); bordes[-1] += 1e-9
print(f"Entropia de Shannon global (casos): {shannon(df['casos'].values, bordes):.4f} nats "
      f"(maximo teorico ln({len(bordes)-1}) = {np.log(len(bordes)-1):.4f})")

H = shannon_movil(df["casos"], bordes)
out = pd.DataFrame({"H_real": H})
plt.figure(figsize=(11, 4.5))
ax = plt.gca(); ax.plot(H.index, H, label="Shannon (casos reales)")
ax.set_ylabel(f"H (ventana {VENTANA} d)")
ax2 = ax.twinx(); ax2.plot(df.index, df["casos"], color="gray", alpha=.35, lw=.8)
ax2.set_ylabel("casos diarios")

for f in sorted(glob.glob(f"{RES_DIR}/pred_*.csv")):
    nombre = os.path.basename(f)[5:-4]
    p = pd.read_csv(f, parse_dates=["fecha"]).set_index("fecha")["prediccion"]
    fuera = int(((p < bordes[0]) | (p > bordes[-1])).sum())
    if fuera:
        print(f"  {nombre}: {fuera} de {len(p)} predicciones fuera del rango de los bins (asignadas al bin extremo)")
    if len(p) > VENTANA:
        out[f"H_{nombre}"] = shannon_movil(p, bordes)
        ls = ":" if nombre.startswith("referencia_") else "--"
        ax.plot(out.index, out[f"H_{nombre}"], ls=ls, lw=1, label=f"Shannon {nombre}")
ax.legend(fontsize=7, loc="upper left"); plt.title("Entropia de Shannon en ventanas moviles")
plt.tight_layout(); plt.savefig(f"{RES_DIR}/entropia_shannon.png", dpi=130); plt.close()
out.to_csv(f"{RES_DIR}/entropia_shannon.csv")
print(out.dropna().describe().T[["mean", "min", "max"]])
