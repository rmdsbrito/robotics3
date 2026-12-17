import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Função que garante que os .csv na cmd line têm o formato correto
def load_and_calibrate_imu(csv_path: Path, npz_path: Path):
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
    t_s = df["t_timer_us"].to_numpy() * 1e-6
    t_s = t_s - t_s[0]

    cal = np.load(npz_path)
    ba_key = "b_acc" if "b_acc" in cal else "b_accel"
    Sa_key = "S_acc" if "S_acc" in cal else "S_accel"
    bg_key = "b_gyro" if "b_gyro" in cal else "b_gyr"
    Sg_key = "S_gyro" if "S_gyro" in cal else "S_gyr"

    acc_raw = df[["ax_mg", "ay_mg", "az_mg"]].to_numpy()
    gyro_raw = df[["gx_dps", "gy_dps", "gz_dps"]].to_numpy()

    acc_cal = (np.linalg.inv(cal[Sa_key]) @ (acc_raw - cal[ba_key]).T).T
    gyro_cal = (np.linalg.inv(cal[Sg_key]) @ (gyro_raw - cal[bg_key]).T).T  # deg/s
    return t_s, acc_cal, gyro_cal


def wrap_to_ref(angle: float, ref: float) -> float:
    return ref + (angle - ref + np.pi) % (2.0 * np.pi) - np.pi

# Semelhante ao ficheiro plot_inclinometer.py
def estimate_task3_inclinometer(acc_cal: np.ndarray) -> np.ndarray:
    """Tarefa 3: estimativa de [roll=0, pitch, yaw] pelo acelerómetro (rad)."""
    ax, ay, az = acc_cal[:, 0], acc_cal[:, 1], acc_cal[:, 2]
    pitch = np.arctan2(az, np.hypot(ax, ay))
    yaw = np.arctan2(-ay, ax)
    roll = np.zeros_like(pitch)
    return np.column_stack([roll, pitch, yaw])

# Semelhante ao ficheiro plot_gyro.py
def estimate_task4_gyroscope(t_s: np.ndarray, gyro_dps: np.ndarray) -> np.ndarray:
    """Tarefa 4: estimativa de [roll, pitch, yaw] pela integração da matriz R (rad)."""
    omega = np.deg2rad(gyro_dps)
    n = len(t_s)
    theta = np.zeros((n, 3))
    R = np.eye(3)

    for k in range(n - 1):
        dt = t_s[k + 1] - t_s[k]
        wx, wy, wz = omega[k]
        Omega = np.array([
            [0.0, -wz,  wy],
            [wz,  0.0, -wx],
            [-wy,  wx, 0.0]
        ])
        R = R @ (np.eye(3) + dt * Omega)
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt

        pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
        theta[k + 1] = [roll, pitch, yaw]

    return np.unwrap(theta, axis=0)

# Ciclo para a fusion dos dados com CI
def fuse_covariance_intersection(
    t_s: np.ndarray,
    mu1_acc: np.ndarray,
    mu2_gyro: np.ndarray,
    alpha_ci: float,
    sigma_acc_deg: float = 2.0,
    sigma_g0_deg: float = 0.5,
    drift_rate_deg2_s: float = 0.25,
) -> np.ndarray:
    """
    Fusão Covariance Intersection (CI) entre Tarefa 3 (mu1) e Tarefa 4 (mu2):
      Sigma^{-1} = alpha_ci * Sigma1^{-1} + (1 - alpha_ci) * Sigma2^{-1}
      mu = Sigma * (alpha_ci * Sigma1^{-1} * mu1 + (1 - alpha_ci) * Sigma2^{-1} * mu2)
    """
    n = len(t_s)
    mu_fused = np.zeros((n, 3))

    var_acc = np.deg2rad(sigma_acc_deg) ** 2
    var_g0 = np.deg2rad(sigma_g0_deg) ** 2
    q_g = np.deg2rad(np.sqrt(drift_rate_deg2_s)) ** 2

    # Inclinómetro não observa roll (informação nula na entrada [0, 0])
    inv_Sigma1 = np.diag([0.0, 1.0 / var_acc, 1.0 / var_acc])

    for k in range(n):
        var_gyro_k = var_g0 + q_g * t_s[k]
        inv_Sigma2 = np.eye(3) / var_gyro_k

        # Alinha ramo angular de mu1 (pitch e yaw) ao de mu2 antes de fundir
        mu2 = mu2_gyro[k]
        mu1 = np.array([
            mu1_acc[k, 0],
            wrap_to_ref(mu1_acc[k, 1], mu2[1]),
            wrap_to_ref(mu1_acc[k, 2], mu2[2]),
        ])

        inv_Sigma_fused = alpha_ci * inv_Sigma1 + (1.0 - alpha_ci) * inv_Sigma2
        Sigma_fused = np.linalg.inv(inv_Sigma_fused)

        rhs = alpha_ci * (inv_Sigma1 @ mu1) + (1.0 - alpha_ci) * (inv_Sigma2 @ mu2)
        mu_fused[k] = Sigma_fused @ rhs

    return np.rad2deg(np.unwrap(mu_fused, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fusão Covariance Intersection para vários valores de alpha_CI.")
    parser.add_argument("csv_x", type=Path, help="CSV rotação em X")
    parser.add_argument("csv_y", type=Path, help="CSV rotação em Y")
    parser.add_argument("csv_z", type=Path, help="CSV rotação em Z")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    cal_path = base_dir / "data" / "calibration.npz"
    out_path = base_dir / "Imagens" / "Part5" / "ci_fusion_3axes.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    datasets = [
        (args.csv_x, "Rotação em X (Roll)"),
        (args.csv_y, "Rotação em Y (Pitch)"),
        (args.csv_z, "Rotação em Z (Yaw)"),
    ]
    alpha_values = [0.1, 0.5, 0.9]

    fig, axes = plt.subplots(3, 3, figsize=(15, 9), sharex="row")

    for row_idx, (csv_file, axis_label) in enumerate(datasets):
        t_s, acc_cal, gyro_cal = load_and_calibrate_imu(csv_file.resolve(), cal_path)
        mu1_acc = estimate_task3_inclinometer(acc_cal)
        mu2_gyro = estimate_task4_gyroscope(t_s, gyro_cal)

        for col_idx, alpha_ci in enumerate(alpha_values):
            ang_ci = fuse_covariance_intersection(t_s, mu1_acc, mu2_gyro, alpha_ci=alpha_ci)

            ax = axes[row_idx, col_idx]
            ax.plot(t_s, ang_ci[:, 0], label=r"Roll ($\gamma$)", color="tab:blue", linewidth=1.3)
            ax.plot(t_s, ang_ci[:, 1], label=r"Pitch ($\beta$)", color="tab:orange", linewidth=1.3)
            ax.plot(t_s, ang_ci[:, 2], label=r"Yaw ($\alpha$)", color="tab:green", linewidth=1.3)

            if row_idx == 0:
                ax.set_title(rf"Covariance Intersection ($\alpha_{{CI}} = {alpha_ci}$)", fontsize=10.5, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f"{axis_label}\nÂngulo (°)", fontsize=9.5)
            ax.grid(True, linestyle="--", alpha=0.5)
            if row_idx == 0 and col_idx == 2:
                ax.legend(loc="upper right", fontsize=8)

    for col_idx in range(3):
        axes[-1, col_idx].set_xlabel("Tempo (s)", fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Figura guardada em: {out_path}")
    plt.show()