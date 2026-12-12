import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_and_calibrate(csv_path: Path, npz_path: Path, window: int = 5):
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
    b_a, S_a = cal["b_acc"], cal["S_acc"]

    acc_raw = df[["ax_mg", "ay_mg", "az_mg"]].to_numpy()
    acc_cal = (np.linalg.inv(S_a) @ (acc_raw - b_a).T).T
    acc_filt = pd.DataFrame(acc_cal).rolling(window=window, min_periods=1).mean().to_numpy()

    return t_s, acc_filt


def compute_observable_angles(acc_filt: np.ndarray, force_axis: str = None):
    """
    Deteta o eixo inicial da gravidade (ou usa force_axis in {'x', 'y', 'z'})
    e calcula os dois ângulos de Euler observáveis correspondentes.
    """
    ax, ay, az = acc_filt[:, 0], acc_filt[:, 1], acc_filt[:, 2]
    g0 = np.mean(acc_filt[:10], axis=0)

    if force_axis is None:
        dominant_idx = int(np.argmax(np.abs(g0)))
        vertical_axis = ["x", "y", "z"][dominant_idx]
    else:
        vertical_axis = force_axis.lower()

    if vertical_axis == "z":
        # Gravidade em Z -> Yaw inobservável; calcula Roll e Pitch
        ang1 = np.rad2deg(np.arctan2(ay, az))
        ang2 = np.rad2deg(np.arctan2(-ax, np.sqrt(ay**2 + az**2)))
        labels = (r"Roll ($\gamma$)", r"Pitch ($\beta$)")
        colors = ("tab:blue", "tab:orange")
    elif vertical_axis == "y":
        # Gravidade em Y -> Pitch inobservável; calcula Roll e Yaw
        ang1 = np.rad2deg(np.arctan2(-az, ay))
        ang2 = np.rad2deg(np.arctan2(ax, np.sqrt(ay**2 + az**2)))
        labels = (r"Roll ($\gamma$)", r"Yaw ($\alpha$)")
        colors = ("tab:blue", "tab:green")
    else:
        # Gravidade em X -> Roll inobservável; calcula Pitch e Yaw
        ang1 = np.rad2deg(np.arctan2(az, np.sqrt(ax**2 + ay**2)))
        ang2 = np.rad2deg(np.arctan2(-ay, ax))
        labels = (r"Pitch ($\beta$)", r"Yaw ($\alpha$)")
        colors = ("tab:orange", "tab:green")

    return vertical_axis, g0, (ang1, labels[0], colors[0]), (ang2, labels[1], colors[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera figura do inclinómetro para os 3 eixos.")
    parser.add_argument("csv_x", type=Path, help="CSV rotação em X")
    parser.add_argument("csv_y", type=Path, help="CSV rotação em Y")
    parser.add_argument("csv_z", type=Path, help="CSV rotação em Z")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    cal_path = base_dir / "data" / "calibration.npz"
    out_path = base_dir / "Imagens" / "Part3" / "inclinometro_3axes.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    datasets = [
        (args.csv_x, "Rotação em torno de X"),
        (args.csv_y, "Rotação em torno de Y"),
        (args.csv_z, "Rotação em torno de Z"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5))

    for ax_plot, (csv_file, base_title) in zip(axes, datasets):
        t_s, acc_filt = load_and_calibrate(csv_file.resolve(), cal_path)
        v_axis, g0, curve1, curve2 = compute_observable_angles(acc_filt)

        print(f"[{csv_file.name}] g0 = [{g0[0]:.1f}, {g0[1]:.1f}, {g0[2]:.1f}] mg -> eixo vertical: {v_axis.upper()}")

        ax_plot.plot(t_s, curve1[0], label=curve1[1], color=curve1[2], linewidth=1.6)
        ax_plot.plot(t_s, curve2[0], label=curve2[1], color=curve2[2], linewidth=1.6)
        ax_plot.set_title(f"{base_title} (gravidade inicial em {v_axis.upper()})", fontsize=10.5, fontweight="bold")
        ax_plot.set_ylabel("Ângulo (°)", fontsize=9.5)
        ax_plot.set_ylim(-195, 195)
        ax_plot.set_yticks([-180, -90, 0, 90, 180])
        ax_plot.grid(True, linestyle="--", alpha=0.5)
        ax_plot.legend(loc="upper right", fontsize=9)

    axes[-1].set_xlabel("Tempo (s)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Figura guardada em: {out_path}")
    plt.show()