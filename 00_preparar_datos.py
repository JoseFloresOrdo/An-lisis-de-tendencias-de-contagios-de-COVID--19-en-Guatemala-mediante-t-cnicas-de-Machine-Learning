
import sys, os
import pandas as pd
from common import DATA_DIR

ruta = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA_DIR, "BB.xlsx")
raw = pd.read_excel(ruta)
raw.columns = [c.strip() for c in raw.columns]
df = pd.DataFrame({
    "fecha": pd.to_datetime(raw["Fecha"]),
    "casos": raw["Casostotal"].astype(float),
    "muertes": raw["FallecTotal"].astype(float),
    "vacunacion_pct": raw["Vacuna Porcentaje"].astype(float),
}).sort_values("fecha").drop_duplicates("fecha").set_index("fecha")

df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="D"))
df["casos"] = df["casos"].interpolate().clip(lower=0)
df["muertes"] = df["muertes"].interpolate().clip(lower=0)
n_nan = int(df["vacunacion_pct"].isna().sum())

df["vacunacion_pct"] = df["vacunacion_pct"].interpolate(limit_direction="both")
df.index.name = "fecha"
df.reset_index().to_csv(os.path.join(DATA_DIR, "base_datos.csv"), index=False)
print(f"Base generada: {len(df)} dias, {df.index.min().date()} a {df.index.max().date()}")
print(f"Valores de vacunacion interpolados: {n_nan}")
