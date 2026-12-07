import glob, os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

VERDE, GRIS = "#114734", "#9AA5A0"
es_ref = lambda n: n.startswith("referencia_")

filas, preds = [], {}
for f in sorted(glob.glob(f"{RES_DIR}/metricas_*.json")):
    n = os.path.basename(f)[9:-5]
    m = json.load(open(f))
    filas.append({"modelo": n, **{k: m[k] for k in ("MAE", "RMSE", "R2")}})
    preds[n] = pd.read_csv(f"{RES_DIR}/pred_{n}.csv", parse_dates=["fecha"])
tabla = pd.DataFrame(filas).sort_values("RMSE").reset_index(drop=True)
print(tabla.round(3).to_string(index=False))
tabla.to_csv(f"{RES_DIR}/comparacion_modelos.csv", index=False)

primero = next(iter(preds.values()))
real = primero["real"]
techo = 1.3 * real.max()
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(primero["fecha"], real, "k", lw=2.2, label="Registro historico", zorder=5)
for n, p in preds.items():
    if es_ref(n):
        ax.plot(p["fecha"], p["prediccion"], color=GRIS, lw=1, ls="--", label=n)
    else:
        ax.plot(p["fecha"], p["prediccion"], lw=1.1, label=n)
ax.set_ylim(-0.03 * techo, techo)
fuera = [n for n, p in preds.items() if p["prediccion"].max() > techo]
if fuera:
    ax.text(0.99, 0.97, "Valores recortados (fuera de escala): " + ", ".join(fuera),
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color="firebrick")
ax.set_title("Comparacion de modelos (conjunto de prueba)"); ax.set_ylabel("Casos diarios")
ax.legend(fontsize=8, ncol=2, loc="upper left"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{RES_DIR}/comparacion_modelos.png", dpi=130); plt.close()

orden = tabla["modelo"].tolist()
colores = [GRIS if es_ref(n) else VERDE for n in orden]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
for a, met in zip(axes, ("MAE", "RMSE", "R2")):
    v = tabla[met].values
    if met == "R2":
        lo = max(v.min(), -1.0); hi = 1.0
        ancho = np.clip(v, lo, None); a.set_xlim(lo - 0.05, hi + 0.25)
        fuera_m = v < lo
    else:
        hi = 2.5 * np.median(v)                  
        ancho = np.minimum(v, hi); a.set_xlim(0, hi * 1.25)
        fuera_m = v > hi
    a.barh(orden, ancho, color=colores)
    for i, (val, fm) in enumerate(zip(v, fuera_m)):
        txt = f"{val:,.3f}" if met == "R2" else f"{val:,.0f}"
        if fm and met == "R2":      
            a.text(0.03, i, txt + " (fuera de escala)", va="center", fontsize=7.5, color="firebrick")
        else:
            a.text(max(ancho[i], 0), i, ("  " + txt + " (fuera de escala)") if fm else "  " + txt,
                   va="center", fontsize=7.5, color="firebrick" if fm else "black")
    a.set_title(met if met != "R2" else "$R^2$ (eje recortado a [-1, 1])")
    a.invert_yaxis(); a.grid(axis="x", alpha=.3)
plt.tight_layout(); plt.savefig(f"{RES_DIR}/comparacion_metricas.png", dpi=130); plt.close()
print("\nGraficas guardadas en", RES_DIR)