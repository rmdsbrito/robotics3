'''
plots.py

Script para fazer o plot dos valores obtidos em laboratório
com o script "lab3_pyserial_comm_arduino_new.py", contidos
num ficheiro .csv

Utilização:
- python plots.py "/caminho/absoluto/ficheiro.csv"

'''

import argparse
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt


# Argumentos para receber o ficheiro
parser = argparse.ArgumentParser(description="Plot das variáveis de um ficheiro CSV de dados IMU.")
parser.add_argument("csv_file", type=Path, help="Caminho absoluto do ficheiro CSV.")
args = parser.parse_args()

DATA_FILE = args.csv_file.resolve()

if not DATA_FILE.is_file():
    parser.error(f"O ficheiro não existe: {DATA_FILE}")


# Transformar os valores obtidos num Dataframe
df = pd.read_csv(DATA_FILE)
rows = []

# Obter as linhas completas
for index, row in df.iterrows():
    parts = str(row.get("raw_line", "")).strip().split()

    if len(parts) == 7:
        try:
            vals = [float(x) for x in parts]
            rows.append([float(row["t_rel_s"])] + vals)
        except (ValueError, KeyError):
            pass

COLS = ["t_rel_s", "t_timer_us", "ax_mg", "ay_mg", "az_mg", "gx_dps", "gy_dps", "gz_dps"]

sensor_cols = [
    ("ax_mg", "Aceleração X (mg)", "C0"),
    ("ay_mg", "Aceleração Y (mg)", "C1"),
    ("az_mg", "Aceleração Z (mg)", "C2"),
    ("gx_dps", "Vel. Angular wx (dps)", "C3"),
    ("gy_dps", "Vel. Angular wy (dps)", "C4"),
    ("gz_dps", "Vel. Angular wz (dps)", "C5"),
]

df = pd.DataFrame(rows, columns=COLS)
df["t_timer_s"] = df["t_timer_us"] * 1e-6

time_col = "t_rel_s"
time_label = "Tempo relativo t_rel_s (s)"

# Plots (6 subplots, um para cada variável)
fig, axes = plt.subplots(3, 2, figsize=(11, 8.5), sharex=True)
axes = axes.flatten()

for ax, (col, label, color) in zip(axes, sensor_cols):

    ax.plot(
        df[time_col],
        df[col],
        marker="o",
        linewidth=1.8,
        markersize=1,
        color=color,
    )
    
    ax.set_ylabel(label, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.tick_params(labelsize=8.5)

axes[4].set_xlabel(time_label, fontsize=10)
axes[5].set_xlabel(time_label, fontsize=10)

fig.suptitle("Evolução temporal dos eixos do acelerómetro e giroscópio", fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])

# Guardar imagem na pasta "images"
OUTPUT_FILE = Path(__file__).resolve().parent.parent.parent / "images"

plt.savefig(OUTPUT_FILE / "imu_columns_vs_time.png", dpi=150)
print(f"Imagem guardada em: {OUTPUT_FILE}")

plt.show()