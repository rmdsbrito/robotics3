import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==============================================================================
# BLOCO 1: Leitura de dados e carregamento da calibração
# ==============================================================================
def load_imu_csv(csv_path: Path) -> pd.DataFrame:
    df_raw = pd.read_csv(csv_path)
    rows = []
    for _, row in df_raw.iterrows():
        parts = str(row.get("raw_line", "")).strip().split()
        if len(parts) == 7:
            try:
                vals = [float(x) for x in parts]
                rows.append([float(row["t_rel_s"])] + vals)
            except (ValueError, KeyError):
                pass
    cols = ["t_rel_s", "t_timer_us", "ax_mg", "ay_mg", "az_mg", "gx_dps", "gy_dps", "gz_dps"]
    df = pd.DataFrame(rows, columns=cols)
    df["t_s"] = df["t_timer_us"] * 1e-6
    return df


def load_calibration(npz_path: Path):
    cal = np.load(npz_path)
    b_a = cal["b_acc"]
    S_a = cal["S_acc"]
    b_g = cal["b_gyr"]
    S_g = cal["S_gyr"]
    Sn_a_cal = cal["Sn_acc_cal"]
    Sn_g_cal = cal["Sn_gyr_cal"] if "Sn_gyr_cal" in cal else cal["Sn_gyr"]
    return b_a, S_a, b_g, S_g, Sn_a_cal, Sn_g_cal


# ==============================================================================
# BLOCO 2: Filtros digitais (Tarefa 2)
# ==============================================================================
def filter_sma(data: np.ndarray, window: int = 5) -> np.ndarray:
    return pd.DataFrame(data).rolling(window=window, min_periods=1).mean().to_numpy()


def filter_median(data: np.ndarray, window: int = 5) -> np.ndarray:
    return pd.DataFrame(data).rolling(window=window, min_periods=1).median().to_numpy()


def filter_ema(data: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    return pd.DataFrame(data).ewm(alpha=alpha, adjust=False).mean().to_numpy()


# ==============================================================================
# BLOCO 3: Funções auxiliares de rotação 3D (Convenção Euler-ZYX)
# ==============================================================================
def zyx_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Constrói a matriz de rotação R = Rz(yaw) * Ry(pitch) * Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,               cp * cr]
    ])


def rot_to_zyx(R: np.ndarray):
    """Extrai (roll, pitch, yaw) em radianos a partir de R."""
    sy = np.clip(-R[2, 0], -1.0, 1.0)
    pitch = np.arcsin(sy)
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def align_angle(angle: float, ref: float) -> float:
    """Evita saltos bruscos de +-360 graus mantendo a continuidade face a 'ref'."""
    return ref + ((angle - ref + np.pi) % (2.0 * np.pi) - np.pi)


# ==============================================================================
# BLOCO 4: Inclinómetro (Tarefa 3) e Orientação pelo Giroscópio (Tarefa 4)
# ==============================================================================
def compute_inclinometer(acc_cal: np.ndarray):
    ax, ay, az = acc_cal[:, 0], acc_cal[:, 1], acc_cal[:, 2]
    roll = np.arctan2(ay, az)
    pitch = np.arctan2(-ax, np.sqrt(ay**2 + az**2))
    return roll, pitch  # radianos


def compute_gyro_orientation(t_s: np.ndarray, gyro_cal_dps: np.ndarray, init_angles=(0.0, 0.0, 0.0)):
    w = np.deg2rad(gyro_cal_dps)
    n = len(t_s)
    roll = np.zeros(n)
    pitch = np.zeros(n)
    yaw = np.zeros(n)

    R = zyx_to_rot(*init_angles)
    roll[0], pitch[0], yaw[0] = init_angles
    dt_default = np.median(np.diff(t_s))

    for k in range(n - 1):
        dt = t_s[k + 1] - t_s[k]
        if dt <= 0 or dt > 1.0:
            dt = dt_default

        wx, wy, wz = w[k]
        Omega = np.array([
            [0.0, -wz,  wy],
            [wz,  0.0, -wx],
            [-wy, wx,  0.0]
        ])
        R = R @ (np.eye(3) + Omega * dt)
        U, _, Vt = np.linalg.svd(R)  # Garante ortogonalidade de R
        R = U @ Vt

        r_raw, p_raw, y_raw = rot_to_zyx(R)
        roll[k + 1] = align_angle(r_raw, roll[k])
        pitch[k + 1] = align_angle(p_raw, pitch[k])
        yaw[k + 1] = align_angle(y_raw, yaw[k])

    return roll, pitch, yaw


# ==============================================================================
# BLOCO 5: Fusão sensorial com Covariance Intersection (Tarefa 5)
# ==============================================================================
def fuse_ci(t_s: np.ndarray, roll_a: np.ndarray, pitch_a: np.ndarray,
            gyro_cal_dps: np.ndarray, w_ci: float,
            P_a: np.ndarray, Q_g: np.ndarray, init_angles=(0.0, 0.0, 0.0)):
    w_gyro = np.deg2rad(gyro_cal_dps)
    n = len(t_s)

    x_est = np.zeros((n, 2))  # [roll, pitch]
    x_est[0] = [init_angles[0], init_angles[1]]
    yaw = np.zeros(n)
    yaw[0] = init_angles[2]

    P_g = P_a.copy()
    inv_Pa = np.linalg.inv(P_a)
    dt_default = np.median(np.diff(t_s))

    for k in range(n - 1):
        dt = t_s[k + 1] - t_s[k]
        if dt <= 0 or dt > 1.0:
            dt = dt_default

        # 1. Predição usando a matriz de rotação R (sem gimbal lock)
        R_curr = zyx_to_rot(x_est[k, 0], x_est[k, 1], yaw[k])
        wx, wy, wz = w_gyro[k]
        Omega = np.array([
            [0.0, -wz,  wy],
            [wz,  0.0, -wx],
            [-wy, wx,  0.0]
        ])
        R_pred = R_curr @ (np.eye(3) + Omega * dt)
        U, _, Vt = np.linalg.svd(R_pred)
        R_pred = U @ Vt

        r_p, p_p, y_p = rot_to_zyx(R_pred)
        r_p = align_angle(r_p, x_est[k, 0])
        p_p = align_angle(p_p, x_est[k, 1])
        yaw[k + 1] = align_angle(y_p, yaw[k])

        x_pred = np.array([r_p, p_p])
        P_g = P_g + Q_g * dt

        # 2. Atualização por Covariance Intersection com o inclinómetro
        r_acc_aligned = align_angle(roll_a[k + 1], r_p)
        p_acc_aligned = align_angle(pitch_a[k + 1], p_p)
        x_acc = np.array([r_acc_aligned, p_acc_aligned])

        inv_Pg = np.linalg.inv(P_g)
        inv_Pci = w_ci * inv_Pa + (1.0 - w_ci) * inv_Pg
        P_ci = np.linalg.inv(inv_Pci)

        x_est[k + 1] = P_ci @ (w_ci * inv_Pa @ x_acc + (1.0 - w_ci) * inv_Pg @ x_pred)
        P_g = P_ci

    return x_est[:, 0], x_est[:, 1], yaw


# ==============================================================================
# BLOCO 6: Execução principal e geração dos gráficos
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Processamento IMU: Filtros, Inclinómetro, Gyro e CI.")
    parser.add_argument("csv_file", type=Path, help="Caminho para o ficheiro CSV.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    df = load_imu_csv(args.csv_file.resolve())
    b_a, S_a, b_g, S_g, _, _ = load_calibration(base_dir / "data" / "calibration.npz")

    # 1. Calibração dos 6 eixos
    acc_raw = df[["ax_mg", "ay_mg", "az_mg"]].to_numpy()
    gyr_raw = df[["gx_dps", "gy_dps", "gz_dps"]].to_numpy()
    acc_cal = (np.linalg.inv(S_a) @ (acc_raw - b_a).T).T
    gyr_cal = (np.linalg.inv(S_g) @ (gyr_raw - b_g).T).T
    t_s = df["t_s"].to_numpy()

    # 2. Aplicação dos filtros (Tarefa 2)
    acc_sma = filter_sma(acc_cal, window=5)
    acc_med = filter_median(acc_cal, window=5)
    acc_ema = filter_ema(acc_cal, alpha=0.25)
    gyr_sma = filter_sma(gyr_cal, window=3)  # Filtro leve no giroscópio

    # Gráfico 1: Comparação de filtros no acelerómetro (eixo X)
    fig_f, ax_f = plt.subplots(figsize=(10, 4))
    ax_f.plot(t_s, acc_cal[:, 0], label="Calibrado (Bruto)", color="lightgray", linewidth=1.2)
    ax_f.plot(t_s, acc_sma[:, 0], label="Média Móvel (SMA, N=5)", linewidth=1.5)
    ax_f.plot(t_s, acc_med[:, 0], label="Mediana (N=5)", linestyle="--", linewidth=1.3)
    ax_f.plot(t_s, acc_ema[:, 0], label="Exponencial (EMA, alpha=0.25)", linewidth=1.3)
    ax_f.set_title("Comparação de Filtros — Acelerómetro Eixo X")
    ax_f.set_xlabel("Tempo (s)")
    ax_f.set_ylabel("Aceleração (mg)")
    ax_f.legend()
    ax_f.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    # 3. Inclinómetro (Tarefa 3) e Giroscópio (Tarefa 4)
    roll_a, pitch_a = compute_inclinometer(acc_sma)
    init_angles = (roll_a[0], pitch_a[0], 0.0)
    roll_g, pitch_g, yaw_g = compute_gyro_orientation(t_s, gyr_sma, init_angles=init_angles)

    roll_a_plot = np.unwrap(roll_a)
    pitch_a_plot = np.unwrap(pitch_a)

    # 4. Fusão CI com vários valores de w (Tarefa 5)
    P_a = np.diag([np.deg2rad(2.0)**2, np.deg2rad(2.0)**2])
    Q_g = np.diag([np.deg2rad(0.5)**2, np.deg2rad(0.5)**2])

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)

    # Subplot 1: Roll
    axes[0].plot(t_s, np.rad2deg(roll_a_plot), label="Acelerómetro (Inclinómetro)", alpha=0.6)
    axes[0].plot(t_s, np.rad2deg(roll_g), label="Giroscópio (sem fusão)", linestyle="--")
    for w_val in [0.05, 0.2, 0.8]:
        r_ci, _, _ = fuse_ci(t_s, roll_a, pitch_a, gyr_sma, w_val, P_a, Q_g, init_angles)
        axes[0].plot(t_s, np.rad2deg(r_ci), label=f"CI (w={w_val})")
    axes[0].set_ylabel("Roll (graus)")
    axes[0].legend(loc="upper right", ncol=2, fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Subplot 2: Pitch
    axes[1].plot(t_s, np.rad2deg(pitch_a_plot), label="Acelerómetro (Inclinómetro)", alpha=0.6)
    axes[1].plot(t_s, np.rad2deg(pitch_g), label="Giroscópio (sem fusão)", linestyle="--")
    for w_val in [0.05, 0.2, 0.8]:
        _, p_ci, _ = fuse_ci(t_s, roll_a, pitch_a, gyr_sma, w_val, P_a, Q_g, init_angles)
        axes[1].plot(t_s, np.rad2deg(p_ci), label=f"CI (w={w_val})")
    axes[1].set_ylabel("Pitch (graus)")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # Subplot 3: Yaw (apenas giroscópio, não observável no acelerómetro)
    axes[2].plot(t_s, np.rad2deg(yaw_g), label="Giroscópio (Yaw)", color="tab:orange")
    axes[2].set_ylabel("Yaw (graus)")
    axes[2].set_xlabel("Tempo (s)")
    axes[2].legend(loc="upper right", fontsize=8.5)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()