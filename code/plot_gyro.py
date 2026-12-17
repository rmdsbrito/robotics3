import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Função que garante que os .csv na cmd line têm o formato correto
def load_and_calibrate_gyro(csv_path: Path, npz_path: Path):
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
    b_key = "b_gyro" if "b_gyro" in cal else "b_gyr"
    S_key = "S_gyro" if "S_gyro" in cal else "S_gyr"
    b_g, S_g = cal[b_key], cal[S_key]

    gyro_raw = df[["gx_dps", "gy_dps", "gz_dps"]].to_numpy()
    gyro_cal = (np.linalg.inv(S_g) @ (gyro_raw - b_g).T).T  # deg/s
    return t_s, gyro_cal

# Método do giroscópio -> Calcula ângulos segundo o método da matriz R
def integrate_via_rotation_matrix(t_s: np.ndarray, gyro_dps: np.ndarray):
    """
    Via 1: Integração de Euler da matriz de rotação R(t+dt) = R(t)*(I + dt*Omega)
    com re-ortogonalização SVD e extração dos ângulos Euler-ZYX.
    """
    omega = np.deg2rad(gyro_dps)
    n = len(t_s)
    theta = np.zeros((n, 3))  # [roll, pitch, yaw]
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

    theta = np.unwrap(theta, axis=0)
    return np.rad2deg(theta)

# Método do giroscópio -> Calcula ângulos segundo o método dos angulos de euler
def integrate_via_euler_angles(t_s: np.ndarray, gyro_dps: np.ndarray):
    """
    Via 2: Integração direta das derivadas dos ângulos de Euler-ZYX.
    """
    omega = np.deg2rad(gyro_dps)
    n = len(t_s)
    theta = np.zeros((n, 3))  # [roll, pitch, yaw]

    for k in range(n - 1):
        dt = t_s[k + 1] - t_s[k]
        roll, pitch, yaw = theta[k]
        wx, wy, wz = omega[k]

        sr, cr = np.sin(roll), np.cos(roll)
        sb, cb = np.sin(pitch), np.cos(pitch)
        if abs(cb) < 1e-4:
            cb = np.sign(cb) * 1e-4 if cb != 0 else 1e-4

        d_beta = cr * wy - sr * wz
        d_alpha = (sr * wy + cr * wz) / cb
        d_gamma = wx + sb * d_alpha

        theta[k + 1, 0] = roll + dt * d_gamma
        theta[k + 1, 1] = pitch + dt * d_beta
        theta[k + 1, 2] = yaw + dt * d_alpha

    return np.rad2deg(theta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compara as duas vias de integração do giroscópio.")
    parser.add_argument("csv_x", type=Path, help="CSV rotação em X")
    parser.add_argument("csv_y", type=Path, help="CSV rotação em Y")
    parser.add_argument("csv_z", type=Path, help="CSV rotação em Z")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    cal_path = base_dir / "data" / "calibration.npz"
    out_path = base_dir / "Imagens" / "Part4" / "giroscopio_3axes.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    datasets = [
        (args.csv_x, "Rotação em X (Roll)"),
        (args.csv_y, "Rotação em Y (Pitch)"),
        (args.csv_z, "Rotação em Z (Yaw)"),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex="row")

    for row_idx, (csv_file, axis_label) in enumerate(datasets):
        t_s, gyro_cal = load_and_calibrate_gyro(csv_file.resolve(), cal_path)
        ang_mat = integrate_via_rotation_matrix(t_s, gyro_cal)
        ang_eul = integrate_via_euler_angles(t_s, gyro_cal)

        for col_idx, (angles, method_title) in enumerate([
            (ang_mat, "Via 1: Integração de Matriz $R$"),
            (ang_eul, "Via 2: Integração Direta de Ângulos"),
        ]):
            ax = axes[row_idx, col_idx]
            ax.plot(t_s, angles[:, 0], label=r"Roll ($\gamma$)", color="tab:blue", linewidth=1.4)
            ax.plot(t_s, angles[:, 1], label=r"Pitch ($\beta$)", color="tab:orange", linewidth=1.4)
            ax.plot(t_s, angles[:, 2], label=r"Yaw ($\alpha$)", color="tab:green", linewidth=1.4)

            if row_idx == 0:
                ax.set_title(method_title, fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f"{axis_label}\nÂngulo (°)", fontsize=9.5)
            ax.grid(True, linestyle="--", alpha=0.5)
            if row_idx == 0 and col_idx == 1:
                ax.legend(loc="upper right", fontsize=8.5)

    axes[-1, 0].set_xlabel("Tempo (s)", fontsize=10)
    axes[-1, 1].set_xlabel("Tempo (s)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Figura guardada em: {out_path}")
    plt.show()