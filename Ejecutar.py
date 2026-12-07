import subprocess, sys

scripts = [
    "00_preparar_datos.py",
    "01_regresion_lineal.py",
    "02_regresion_polinomial.py",
    "03_regresion_exponencial.py",
    "04_arima.py",
    "04b_referencia_ingenua.py",
    "05_random_forest.py",
    "06_xgboost.py",
    "09_comparacion.py",
    "07_entropia_shannon.py",
    "08_entropia_permutacion.py",
    "10_entropia_vs_error.py",
]
for s in scripts:
    print(f"\n########## {s} ##########")
    if subprocess.run([sys.executable, s]).returncode != 0:
        sys.exit(f"Fallo en {s}; revise el mensaje de arriba.")