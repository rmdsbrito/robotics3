import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Função que garante que os .csv na cmd line têm o formato correto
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
    cols = ["t_rel_s", "t_timer_us", "ax_mg", "ay_mg", "az_mg", "gx_dps", "gy_dps", "gz_dps"] #Campos necessários
    df = pd.DataFrame(rows, columns=cols)
    t_s = df["t_timer_us"].to_numpy() * 1e-6
    t_s = t_s - t_s[0]

    cal = np.load(npz_path)
    b_a, S_a = cal["b_acc"], cal["S_acc"]

    acc_raw = df[["ax_mg", "ay_mg", "az_mg"]].to_numpy()
    acc_cal = (np.linalg.inv(S_a) @ (acc_raw - b_a).T).T
    acc_filt = pd.DataFrame(acc_cal).rolling(window=window, min_periods=1).mean().to_numpy()

    return t_s, acc_cal, acc_filt

# Método do inclinómetro -> Consegue apenas calcular dois dos três angulos disponíveis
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

    # Casos em que se especifica o eixo fixo da gravidade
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

# Função para comparar os diferentes filtros
def plot_filter_comparison(t_s: np.ndarray, acc_cal: np.ndarray, out_path: Path, window: int = 5, axis_idx: int = 0):
    """
    Compara o sinal bruto calibrado com Mediana, Passa-Baixo de 1.ª ordem (EMA) e SMA (window=5).
    """
    axis_name = ["a_x", "a_y", "a_z"][axis_idx]
    s_raw = pd.Series(acc_cal[:, axis_idx])

    sig_raw = s_raw.to_numpy()
    sig_med = s_raw.rolling(window=window, center=True, min_periods=1).median().to_numpy()
    sig_ema = s_raw.ewm(alpha=0.25, adjust=False).mean().to_numpy()
    sig_sma = s_raw.rolling(window=window, min_periods=1).mean().to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

    # Painel esquerdo: ensaio completo
    axes[0].plot(t_s, sig_raw, label="Bruto calibrado", color="lightgray", linewidth=1.0)
    axes[0].plot(t_s, sig_med, label=f"Mediana (N={window})", color="tab:orange", linewidth=1.2, alpha=0.85)
    axes[0].plot(t_s, sig_ema, label=r"Passa-baixo 1.ª ordem ($\alpha=0.25$)", color="tab:green", linewidth=1.2, alpha=0.85)
    axes[0].plot(t_s, sig_sma, label=f"SMA (escolhida) (N={window})", color="tab:blue", linewidth=1.6)
    axes[0].set_title(f"Ensaio Completo ({axis_name})", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Tempo (s)", fontsize=10)
    axes[0].set_ylabel("Aceleração (mg)", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Painel direito: zoom numa janela de transição/patamar (ex: 10 s a 25 s)
    t_start = min(10.0, t_s[-1] * 0.2)
    t_end = min(t_start + 10.0, t_s[-1])
    mask = (t_s >= t_start) & (t_s <= t_end)

    axes[1].plot(t_s[mask], sig_raw[mask], label="Bruto calibrado", color="lightgray", linewidth=1.1)
    axes[1].plot(t_s[mask], sig_med[mask], label=f"Mediana (N={window})", color="tab:orange", linewidth=1.3)
    axes[1].plot(t_s[mask], sig_ema[mask], label=r"Passa-baixo 1.ª ordem ($\alpha=0.25$)", color="tab:green", linewidth=1.3)
    axes[1].plot(t_s[mask], sig_sma[mask], label=f"SMA escolhida (N={window})", color="tab:blue", linewidth=1.7)
    axes[1].set_title(f"Detalhe ({t_start:.0f} s – {t_end:.0f} s)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Tempo (s)", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="best", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Figura de comparação de filtros guardada em: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera figura do inclinómetro (Tarefa 3) e comparação de filtros (Tarefa 2).")
    parser.add_argument("csv_x", type=Path, help="CSV rotação em X")
    parser.add_argument("csv_y", type=Path, help="CSV rotação em Y")
    parser.add_argument("csv_z", type=Path, help="CSV rotação em Z")
    parser.add_argument("--window", type=int, default=5, help="Janela da média móvel SMA (default: 5)")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    cal_path = base_dir / "data" / "calibration.npz"

    out_path_inc = base_dir / "Imagens" / "Part3" / "inclinometro_3axes.png"
    out_path_inc.parent.mkdir(parents=True, exist_ok=True)

    out_path_flt = base_dir / "Imagens" / "Part2" / "comparacao_filtros.png"
    out_path_flt.parent.mkdir(parents=True, exist_ok=True)

    datasets = [
        (args.csv_x, "Rotação em torno de X"),
        (args.csv_y, "Rotação em torno de Y"),
        (args.csv_z, "Rotação em torno de Z"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5))

    # Ciclo para criar os plots
    for idx, (ax_plot, (csv_file, base_title)) in enumerate(zip(axes, datasets)):
        t_s, acc_cal, acc_filt = load_and_calibrate(csv_file.resolve(), cal_path, window=args.window)
        v_axis, g0, curve1, curve2 = compute_observable_angles(acc_filt)

        print(f"[{csv_file.name}] g0 = [{g0[0]:.1f}, {g0[1]:.1f}, {g0[2]:.1f}] mg -> eixo vertical: {v_axis.upper()}")

        # Gera a comparação de filtros usando o ensaio da rotação em Z (idx == 2), onde a_x alterna entre +1g e -1g
        if idx == 2:
            plot_filter_comparison(t_s, acc_cal, out_path_flt, window=args.window, axis_idx=0)

        ax_plot.plot(t_s, curve1[0], label=curve1[1], color=curve1[2], linewidth=1.6)
        ax_plot.plot(t_s, curve2[0], label=curve2[1], color=curve2[2], linewidth=1.6)
        ax_plot.set_title(f"{base_title} (gravidade inicial em {v_axis.upper()})", fontsize=10.5, fontweight="bold")
        ax_plot.set_ylabel("Ângulo (°)", fontsize=9.5)
        ax_plot.set_ylim(-195, 195)
        ax_plot.set_yticks([-180, -90, 0, 90, 180])
        ax_plot.grid(True, linestyle="--", alpha=0.5)
        ax_plot.legend(loc="upper right", fontsize=9)

    axes[-1].set_xlabel("Tempo (s)", fontsize=10)
    plt.figure(fig.number)
    plt.tight_layout()
    plt.savefig(out_path_inc, dpi=200)
    print(f"Figura do inclinómetro guardada em: {out_path_inc}")
    plt.show()