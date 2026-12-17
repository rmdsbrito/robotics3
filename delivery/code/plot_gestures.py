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

# Transformações de angulos de euler para a matriz de rotação
def euler_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return Rz @ Ry @ Rx

# Transformação da matriz de rotação para os angulos de euler
def R_to_euler(R: np.ndarray):
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def wrap_angle_diff(target: float, ref: float) -> float:
    return ref + (target - ref + np.pi) % (2.0 * np.pi) - np.pi

# Garantir que a fusion é feita com o Filtro Complementar
def run_complementary(t_s: np.ndarray, acc_cal: np.ndarray, gyro_dps: np.ndarray, lam: float = 0.98):
    omega = np.deg2rad(gyro_dps)
    n = len(t_s)
    theta_comp = np.zeros((n, 3))
    R_comp = np.eye(3)

    for k in range(n - 1):
        dt = t_s[k + 1] - t_s[k]
        wx, wy, wz = omega[k]
        Omega = np.array([
            [0.0, -wz,  wy],
            [wz,  0.0, -wx],
            [-wy,  wx, 0.0]
        ])

        R_pred = R_comp @ (np.eye(3) + dt * Omega)
        U_c, _, Vt_c = np.linalg.svd(R_pred)
        R_pred = U_c @ Vt_c
        r_pred, p_pred, y_pred = R_to_euler(R_pred)

        ax, ay, az = acc_cal[k + 1]
        p_acc = wrap_angle_diff(np.arctan2(az, np.hypot(ax, ay)), p_pred)
        y_acc = wrap_angle_diff(np.arctan2(-ay, ax), y_pred)

        r_fused = r_pred
        p_fused = lam * p_pred + (1.0 - lam) * p_acc
        y_fused = lam * y_pred + (1.0 - lam) * y_acc

        theta_comp[k + 1] = [r_fused, p_fused, y_fused]
        R_comp = euler_to_R(r_fused, p_fused, y_fused)

    return np.rad2deg(np.unwrap(theta_comp, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimação de orientação para gestos manuais (Tarefa 6).")
    parser.add_argument("csv_wave", type=Path, help="CSV do gesto de acenar (waving)")
    parser.add_argument("csv_punch", type=Path, help="CSV do gesto de soco (punching)")
    parser.add_argument("--lam", type=float, default=0.98, help="Parâmetro lambda do filtro complementar (default: 0.98)")
    parser.add_argument("--wave-win", type=float, nargs=2, default=[18.0, 35.0], help="Janela [t_ini, t_fim] para waving")
    parser.add_argument("--punch-win", type=float, nargs=2, default=[6.0, 27.0], help="Janela [t_ini, t_fim] para punching")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    cal_path = base_dir / "data" / "calibration.npz"
    out_path = base_dir / "Imagens" / "Part6" / "gestos_complementar.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gestures = [
        (args.csv_wave, "(i) Gesto de Acenar (Waving)", args.wave_win),
        (args.csv_punch, "(ii) Gesto de Soco (Punching)", args.punch_win),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    for col_idx, (csv_file, title, (t_start, t_end)) in enumerate(gestures):
        t_s, acc_cal, gyro_cal = load_and_calibrate_imu(csv_file.resolve(), cal_path)
        ang_comp = run_complementary(t_s, acc_cal, gyro_cal, lam=args.lam)

        mask = (t_s >= t_start) & (t_s <= t_end)
        if not np.any(mask):
            raise ValueError(f"Janela temporal [{t_start}, {t_end}] fora do intervalo do ficheiro {csv_file.name}.")

        t_win = t_s[mask] - t_s[mask][0]
        ang_win = ang_comp[mask]

        ax = axes[col_idx]
        ax.plot(t_win, ang_win[:, 0], label=r"Roll ($\gamma$)", color="tab:blue", linewidth=1.5)
        ax.plot(t_win, ang_win[:, 1], label=r"Pitch ($\beta$)", color="tab:orange", linewidth=1.5)
        ax.plot(t_win, ang_win[:, 2], label=r"Yaw ($\alpha$)", color="tab:green", linewidth=1.5)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Tempo (s)", fontsize=10)
        if col_idx == 0:
            ax.set_ylabel("Ângulo (°)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        if col_idx == 1:
            ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Figura guardada em: {out_path}")
    plt.show()