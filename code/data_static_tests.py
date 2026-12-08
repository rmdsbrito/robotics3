'''
data_static_tests.py

Script que analisa um conjunto de ficheiros de dados .csv obtidos
em laboratório com o script "lab3_pyserial_comm_arduino_new.py"
para os testes estáticos

Calcula:
- A média da aceleração (em cada eixo), para cada ficheiro, e o desvio padrão correspondente
- A média das velocidades angulares (em cada eixo), para cada ficheiro, e o desvio padrão correspondente
- A covariância do ruído para o acelerómetro e para o giroscópio (matrizes 3x3)
- O bias do giroscópio (a média dos vários ensaios)
- O bias do acelerómetro
- Os fatores de escala do acelerómetro (matriz 3x3 diagonal)

Configuração:
- Mudar a pasta de ficheiros "DATA_FOLDER" e o conjunto de ficheiros a analisar "TESTS"

Utilização:
- python data_static_tests.py

Nota:
- Este ficheiro não calcula os fatores de escala do giroscópio. Para isso, são precisos testes dinâmicos.

'''

import numpy as np
import pandas as pd
from pathlib import Path

# Config
CODE_FOLDER = Path(__file__).resolve().parent
DATA_FOLDER = CODE_FOLDER.parent / "data/set1"
DISCARD = 2.0 # Segundos a descartar no início e no fim de cada ensaio
G = 1000.0 # Valor esperado da gravidade medida pelo sensor (1000 mg)

# Ideal: seis ensaios estáticos, um por semi-eixo
# Colocar os ficheiros de acordo com o eixo da gravidade
TESTS = {
    "imu_log_20261207_142842_x_pos.csv": np.array([+1.0, 0.0, 0.0]),
    "imu_log_20261207_143107_x_neg.csv": np.array([-1.0, 0.0, 0.0]),
    "imu_log_20261207_142210_y_pos.csv": np.array([0.0, +1.0, 0.0]),
    "imu_log_20261207_141612_y_neg.csv": np.array([0.0, -1.0, 0.0]),
    "imu_log_20261207_141329_z_pos.csv": np.array([0.0, 0.0, +1.0]),
    "imu_log_20261207_143336_z_neg.csv": np.array([0.0, 0.0, -1.0]),
}

COLS = ["t_rel_s", "t_timer_us", "ax", "ay", "az", "gx", "gy", "gz"]
acc_means, gyr_means, acc_covs, gyr_covs, Ns, units = [], [], [], [], [], []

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
    return d


# Loop para cada ensaio
for name, u in TESTS.items():
    d = load(DATA_FOLDER / name)
    A = d[["ax", "ay", "az"]].to_numpy()
    W = d[["gx", "gy", "gz"]].to_numpy()
    N = len(d)

    ma, mw = A.mean(axis=0), W.mean(axis=0)
    Ca, Cw = np.cov(A, rowvar=False), np.cov(W, rowvar=False)

    acc_means.append(ma)
    gyr_means.append(mw)
    acc_covs.append(Ca)
    gyr_covs.append(Cw)
    Ns.append(N)
    units.append(u)

    # Imprimir dados para cada ficheiro
    print(f"\n----- FICHEIRO: {name} -----")
    print(f"Num. amostras = {N}, Frequência de amostragem = {(N-1)/(d.t_rel_s.iloc[-1]-d.t_rel_s.iloc[0]):.1f} Hz")
    print("- Média acel (mg):", ma, "; Std:", A.std(axis=0, ddof=1))
    print("- Média gyro (dps):", mw, "; Std:", W.std(axis=0, ddof=1))

acc_means, gyr_means = np.array(acc_means), np.array(gyr_means) # (K,3)
units = np.array(units)                                         # (K,3)
K = len(TESTS)

# Covariância do ruído
w = np.array(Ns) - 1
Sn_acc = sum(wi * C for wi, C in zip(w, acc_covs)) / w.sum()
Sn_gyr = sum(wi * C for wi, C in zip(w, gyr_covs)) / w.sum()
print("\nSigma_n acelerómetro bruto (mg²):\n", Sn_acc)
print("Sigma_n giroscópio (dps²):\n", Sn_gyr)

# Bias do giroscópio
b_gyr = gyr_means.mean(axis=0)
print("\nBias giroscópio (média dos ensaios, dps):", b_gyr)
print("Desvio das médias entre posições (dps) [sensibilidade à gravidade / deriva]:",
      gyr_means.std(axis=0, ddof=1))
print("(Fatores de escala do giroscópio: exigem o ensaio dinâmico; assume-se S_g = I.)")
S_gyr = np.eye(3)

# Acelerómetro: calibração  a_m = S a + b
# a = G * u (força específica verdadeira no referencial do cubo)
# Eixo a eixo: b_i = (m+ + m-)/2, s_i = (m+ - m-)/(2G)
bias, scale = np.zeros(3), np.zeros(3)
for i in range(3):
    e = np.eye(3)[i]
    kp = [k for k in range(K) if np.allclose(units[k], +e)]
    kn = [k for k in range(K) if np.allclose(units[k], -e)]
    mp = acc_means[kp, i].mean()
    mn = acc_means[kn, i].mean()
    bias[i] = (mp + mn) / 2
    scale[i] = (mp - mn) / (2 * G)

S_acc = np.diag(scale)
b_acc = bias

print("\n--- Acelerómetro ---")
print("Bias b_a (mg):", b_acc)
print("Fatores de escala:\n", S_acc)

# Validação
S_inv = np.linalg.inv(S_acc)
a_cal = (S_inv @ (acc_means - b_acc).T).T
print("\n||a|| calibrado (mg):", np.linalg.norm(a_cal, axis=1))
print("||a|| bruto (mg):", np.linalg.norm(acc_means, axis=1))
print("Erro RMS calibrado vs esperado (mg):", np.sqrt(np.mean((a_cal - G * units) ** 2)))

# Covariância do ruído do acelerómetro no referencial calibrado
Sn_acc_cal = S_inv @ Sn_acc @ S_inv.T
print("\nSigma_n acelerómetro calibrado (mg²):\n", Sn_acc_cal)

# Guardar em data/calibration.npz
np.savez(DATA_FOLDER.parent / "calibration.npz",
         S_acc=S_acc, b_acc=b_acc, S_gyr=S_gyr, b_gyr=b_gyr,
         Sn_acc=Sn_acc, Sn_acc_cal=Sn_acc_cal, Sn_gyr=Sn_gyr)
print("\nCalibração guardada em", DATA_FOLDER.parent / "calibration.npz")