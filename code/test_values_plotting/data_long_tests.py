'''
data_long_tests.py

Script que analisa o ficheiro .csv obtido com o script
"lab3_pyserial_comm_arduino_new.py" durante o teste longo

Calcula:
- As matrizes de covariância da derivada do bias para o
  acelerómetro e para o giroscópio (Q_a e Q_g)

Configuração:
- Mudar o nome do fichiero .csv

Utilização:
- python data_long_tests.py

'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

CODE_FOLDER = Path(__file__).resolve().parent
DATA_FOLDER = CODE_FOLDER.parent / "data/other"
LONG_TEST_FILE = "imu_log_20261207_144832_long_20min.csv"

DISCARD = 5.0  # Segundos iniciais e finais a descartar
COLS = ["t_rel_s", "t_timer_us", "ax", "ay", "az", "gx", "gy", "gz"]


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

    d = d[d.t_rel_s >= d.t_rel_s.iloc[0] + DISCARD]
    d = d[d.t_rel_s <= d.t_rel_s.iloc[-1] - DISCARD]
    return d


def overlapping_allan_deviation(x, fs, max_clusters=100):
    """
    Calcula o Desvio de Allan Sobreposto, com base na soma acumulada
    (equivalente a integrar o sinal para fase/ângulo/velocidade).
    """
    N = len(x)
    dt = 1.0 / fs 

    # Integral acumulada y[k] = sum_{i=0}^{k-1} x[i] * dt
    y = np.concatenate(([0.0], np.cumsum(x) * dt))

    # Tamanhos de janela logarítmicos
    m_max = max(2, N // 3)
    m_vals = np.unique(np.logspace(0, np.log10(m_max), num=max_clusters).astype(int))
    m_vals = m_vals[m_vals >= 1]

    taus = []
    adevs = []

    for m in m_vals:
        if 2 * m >= N:
            break
        tau = m * dt

        # y[k + 2m] - 2*y[k + m] + y[k]
        diff2 = y[2 * m:] - 2.0 * y[m:-m] + y[:-2 * m]
        avar = np.mean(diff2 ** 2) / (2.0 * (tau ** 2))
        taus.append(tau)
        adevs.append(np.sqrt(avar))

    return np.array(taus), np.array(adevs)


def extract_allan_parameters(taus, adevs):
    """
    Extrai os coeficientes a partir da curva log-log do mét. Allan sobreposto:
    - Ruído branco (declive -1/2): sigma(tau) = N / sqrt(tau) -> sigma(1s) = N
    - Instabilidade do bias (declive 0): mínimo da curva / 0.664
    - Passeio aleatório do bias (declive +1/2): sigma(tau) = K * sqrt(tau / 3)
      Se o mínimo ocorrer quando ainda não existir subida, usa o limite
      superior conservador em tau_max: K_max = sigma(tau_max) * sqrt(3 / tau_max).
    """
    log_tau = np.log10(taus)
    log_adev = np.log10(adevs)
    slopes = np.gradient(log_adev, log_tau)

    # Ruído Branco (declive mais próximo de -0.5 na zona de tau curto)
    short_mask = taus <= np.percentile(taus, 35)
    idx_white = np.argmin(np.abs(slopes[short_mask] - (-0.5)))
    tau_w = taus[short_mask][idx_white]
    adev_w = adevs[short_mask][idx_white]
    N_coeff = adev_w * np.sqrt(tau_w)

    # Instabilidade do bias (mínimo global da curva)
    idx_min = np.argmin(adevs)
    tau_min = taus[idx_min]
    B_coeff = adevs[idx_min] / 0.664

    # Passeio aleatório do bias (declive +1/2 após o mínimo, ou limite superior em tau_max)
    long_mask = taus >= tau_min
    if np.sum(long_mask) >= 3:
        slopes_long = slopes[long_mask]
        taus_long = taus[long_mask]
        adevs_long = adevs[long_mask]
        idx_rrw = np.argmin(np.abs(slopes_long - 0.5))
        tau_k = taus_long[idx_rrw]
        adev_k = adevs_long[idx_rrw]
        method = "ajuste declive +1/2"
    else:
        tau_k = taus[-1]
        adev_k = adevs[-1]
        method = "limite superior em tau_max"

    K_coeff = adev_k * np.sqrt(3.0 / tau_k)
    q_bias = K_coeff ** 2

    return {
        "N": N_coeff, "tau_w": tau_w, "adev_w": adev_w,
        "B": B_coeff, "tau_min": tau_min, "adev_min": adevs[idx_min],
        "K": K_coeff, "q_bias": q_bias, "tau_k": tau_k, "adev_k": adev_k,
        "method": method,
    }


# Carregar o ensaio longo e aplicar os fatores de escala - não esquecer de correr
#  os scripts "data_static_tests.py" e "data_dynamic_tests.py" para obter os fatores S
d = load(DATA_FOLDER / LONG_TEST_FILE)
t = d["t_rel_s"].to_numpy()
fs = (len(t) - 1) / (t[-1] - t[0])
duracao_min = (t[-1] - t[0]) / 60.0

print(f"Ficheiro: {LONG_TEST_FILE}")
print(f"Amostras: {len(d)} | Duração: {duracao_min:.2f} min ({t[-1]-t[0]:.1f} s) | fs = {fs:.2f} Hz")

A_raw = d[["ax", "ay", "az"]].to_numpy()
W_raw = d[["gx", "gy", "gz"]].to_numpy()

# Aplicar S_acc^-1 e S_gyr^-1 se calibration.npz existir
cal_path = DATA_FOLDER.parent / "calibration.npz"
if cal_path.exists():
    cal = np.load(cal_path)
    A = (np.linalg.inv(cal["S_acc"]) @ A_raw.T).T
    W = (np.linalg.inv(cal["S_gyr"]) @ W_raw.T).T
    print("Fatores de escala S_acc e S_gyr carregados e aplicados.")
else:
    A, W = A_raw, W_raw
    print("Aviso: calibration.npz não encontrado; a usar sinais brutos.")


# Aplicar mét Allan e parâmetros para acelerómetro e giroscópio
axis_names = ["X", "Y", "Z"]
Qa_diag = np.zeros(3)
Qg_diag = np.zeros(3)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

print("\n=== ACELERÓMETRO (mg) ===")
for i in range(3):
    taus, adevs = overlapping_allan_deviation(A[:, i], fs)
    res = extract_allan_parameters(taus, adevs)
    Qa_diag[i] = res["q_bias"]

    print(f"Eixo {axis_names[i]}:")
    print(f"  VRW (N, tau=1s)      = {res['N']:.4f} mg/sqrt(Hz)")
    print(f"  Bias Instability (B) = {res['B']:.4f} mg  (em tau = {res['tau_min']:.1f} s)")
    print(f"  Bias RW (K)          = {res['K']:.6f} mg/sqrt(s)  -> q_a = {res['q_bias']:.4e} mg^2/s")

    line, = axes[0].loglog(taus, adevs, label=f"Acel {axis_names[i]} (q={res['q_bias']:.2e})")
    axes[0].loglog(res["tau_min"], res["adev_min"], "o", color=line.get_color())
    if not np.isnan(res["tau_k"]):
        axes[0].loglog(res["tau_k"], res["adev_k"], "s", color=line.get_color())

axes[0].set_title("Desvio de Allan — Acelerómetro")
axes[0].set_xlabel(r"Tempo de correlação $\tau$ (s)")
axes[0].set_ylabel(r"$\sigma_a(\tau)$ (mg)")
axes[0].grid(True, which="both", ls="--", alpha=0.5)
axes[0].legend()

print("\n=== GIROSCÓPIO (dps) ===")
for i in range(3):
    taus, adevs = overlapping_allan_deviation(W[:, i], fs)
    res = extract_allan_parameters(taus, adevs)
    Qg_diag[i] = res["q_bias"]

    print(f"Eixo {axis_names[i]}:")
    print(f"  ARW (N, tau=1s)      = {res['N']:.4f} dps/sqrt(Hz)")
    print(f"  Bias Instability (B) = {res['B']:.4f} dps  (em tau = {res['tau_min']:.1f} s)")
    print(f"  Bias RW (K)          = {res['K']:.6f} dps/sqrt(s)  -> q_g = {res['q_bias']:.4e} dps^2/s")

    line, = axes[1].loglog(taus, adevs, label=f"Gyro {axis_names[i]} (q={res['q_bias']:.2e})")
    axes[1].loglog(res["tau_min"], res["adev_min"], "o", color=line.get_color())
    if not np.isnan(res["tau_k"]):
        axes[1].loglog(res["tau_k"], res["adev_k"], "s", color=line.get_color())

axes[1].set_title("Desvio de Allan — Giroscópio")
axes[1].set_xlabel(r"Tempo de correlação $\tau$ (s)")
axes[1].set_ylabel(r"$\sigma_g(\tau)$ (dps)")
axes[1].grid(True, which="both", ls="--", alpha=0.5)
axes[1].legend()

plt.tight_layout()
plt.show()

Qa = np.diag(Qa_diag)
Qg = np.diag(Qg_diag)

print("\nMatriz Qa (mg^2 / s):\n", Qa)
print("\nMatriz Qg (dps^2 / s):\n", Qg)