'''
data_dynamic_tests.py

Script que analisa um conjunto de ficheiros de dados .csv obtidos
em laboratório com o script "lab3_pyserial_comm_arduino_new.py"
para os testes dinâmicos

Calcula:
- Os fatores de escala do giroscópio (matriz 3x3 diagonal)

Configuração (em CONFIG_GYRO):
- Mudar o nome de cada fichiero de acordo com o ensaio realizado
- Preencher "t_bias" com um intervalo de tempo em que o IMU esteja parado, para calcular o bias local
- Preencher "segments" com (t_inicio, t_fim, sinal_da_rotacao) - ver cada intervalo à mão nos ficheiros de dados

Utilização:
- python data_dynamic_tests.py

'''

import numpy as np
import pandas as pd
from pathlib import Path

CODE_FOLDER = Path(__file__).resolve().parent
DATA_FOLDER = CODE_FOLDER.parent / "data/arm"

ANGLE_REF = 180.0 # Ângulo nominal de cada rotação (graus)
DISCARD = 1.0 # Segundos a descartar no início e no fim de cada ensaio
COLS = ["t_rel_s", "t_timer_us", "ax", "ay", "az", "gx", "gy", "gz"]

CONFIG_GYRO = {
    0: {  # Eixo X
        "file": "imu_log_20261207_161033_arm_x.csv",
        "t_bias": (1.5, 4.5),
        "segments": [
            (4.5, 13.5, +1),
            (14.8, 23.4, -1),
            (25.2, 33.5, +1),
            (37.0, 45.3, -1),
            (48.0, 56.2, +1),
            (59.1, 67.6, -1),
        ],
    },
    1: {  # Eixo Y
        "file": "imu_log_20261207_162246_arm_y.csv",
        "t_bias": (70.0, 80.0),
        "segments": [
            (3.8, 12.2, +1),
            (15.0, 23.5, -1),
            (27.0, 35.5, +1),
            (37.2, 45.6, -1),
            (48.6, 56.9, +1),
            (60.8, 69.1, -1),
        ],
    },
    2: {  # Eixo Z
        "file": "imu_log_20261207_160432_arm_z.csv",
        "t_bias": (66.0, 73.0),
        "segments": [
            (3.4, 11.7, -1),
            (13.8, 22.8, +1),
            (25.0, 33.4, -1),
            (36.0, 44.3, +1),
            (46.1, 54.5, -1),
            (56.8, 65.2, +1),
        ],
    },
}


def load(path):
    df = pd.read_csv(path)

    rows = []
    for _, row in df.iterrows():
        parts = str(row.get("raw_line", "")).strip().split()
        if len(parts) == 7:
            try:
                rows.append([float(row["t_rel_s"])] + [float(x) for x in parts])
            except (ValueError, KeyError):
                pass

    d = pd.DataFrame(rows, columns=COLS)

    # Descartar os segundos iniciais e finais
    d = d[d.t_rel_s >= d.t_rel_s.iloc[0] + DISCARD]
    d = d[d.t_rel_s <= d.t_rel_s.iloc[-1] - DISCARD]

    t = d["t_rel_s"].to_numpy()
    gyro = d[["gx", "gy", "gz"]].to_numpy()
    return t, gyro


s_gyr_diag = np.ones(3)
axis_names = ["X", "Y", "Z"]

for axis_idx, cfg in CONFIG_GYRO.items():
    t, gyro = load(DATA_FOLDER / cfg["file"])
    w_raw = gyro[:, axis_idx]

    # Bias local neste ensaio, calculado no intervalo preenchido à mão
    t_b0, t_b1 = cfg["t_bias"]
    mask_bias = (t >= t_b0) & (t <= t_b1)
    b_local = np.mean(w_raw[mask_bias])
    w_unbiased = w_raw - b_local

    scales_k = []
    print(f"\n--- Eixo {axis_names[axis_idx]} (bias local = {b_local:.4f} dps) ---")

    for k, (t0, t1, sign) in enumerate(cfg["segments"], start=1):
        mask = (t >= t0) & (t <= t1)
        t_seg = t[mask]
        w_seg = w_unbiased[mask]

        # Integração trapezoidal
        angle_meas = np.trapezoid(w_seg, t_seg)
        angle_true = sign * ANGLE_REF
        s_k = angle_meas / angle_true
        scales_k.append(s_k)

        # Verificação dos eixos transversais no mesmo intervalo
        other_angles = [
            np.trapezoid(gyro[mask, j] - np.mean(gyro[mask_bias, j]), t_seg)
            for j in range(3) if j != axis_idx
        ]

        print(f"  Seg {k} [{t0:.2f}s - {t1:.2f}s]: Medido = {angle_meas:7.2f}° | "
                f"Ref = {angle_true:6.1f}° | s_k = {s_k:.5f} | "
                f"Transversais = [{other_angles[0]:5.1f}°, {other_angles[1]:5.1f}°]")

    s_gyr_diag[axis_idx] = np.mean(scales_k)
    print(f"  => Fator de escala médio Eixo {axis_names[axis_idx]}: "
            f"{s_gyr_diag[axis_idx]:.5f} (std = {np.std(scales_k):.5f})")

S_gyr = np.diag(s_gyr_diag)
print("\nMatriz S_gyr final:\n", S_gyr)

# Calibrar a matriz da covariância do gyro com os fatores de escala e atualizar
# o calibration.npz existente (correr primeiro o data_static_tests.py)
cal_path = DATA_FOLDER.parent / "calibration.npz"
if cal_path.exists():

    existing = dict(np.load(cal_path))

    # Obter o valor anterior de Sn_gyr (covariância) dos testes estáticos e efetuar a calibração
    Sn_gyr = existing["Sn_gyr"]
    Sg_inv = np.linalg.inv(S_gyr)
    Sn_gyr_cal = Sg_inv @ Sn_gyr @ Sg_inv.T
    print("Sigma_n giroscópio calibrado (dps²):\n", Sn_gyr_cal)

    # Acrescentar o fator de escala do gyro
    existing["S_gyr"] = S_gyr
    np.savez(cal_path, **existing)
    print(f"\nS_gyr atualizado com sucesso em {cal_path}")
else:
    print(f"\nAviso: {cal_path} não encontrado. Correr data_static_tests.py primeiro.")