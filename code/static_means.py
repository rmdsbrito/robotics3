import argparse
import csv
import os
import numpy as np
import pandas as pd


def parse_imu_line(raw_line: str):
    """Extrai os 7 valores numéricos esperados de uma linha raw_line."""
    if not isinstance(raw_line, str):
        return None
    parts = raw_line.strip().split()
    if len(parts) != 7:
        return None
    try:
        vals = [float(p) for p in parts]
        if any(np.isnan(v) or np.isinf(v) for v in vals):
            return None
        return vals
    except ValueError:
        return None


def load_imu_csv(filepath: str) -> pd.DataFrame:
    """Lê um CSV gerado pelo script de aquisição e separa as colunas da IMU."""
    rows = []
    with open(filepath, mode="r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "raw_line" not in reader.fieldnames:
            raise ValueError(f"O ficheiro '{filepath}' não contém a coluna 'raw_line'.")

        has_t_rel = "t_rel_s" in reader.fieldnames
        for row in reader:
            parsed = parse_imu_line(row.get("raw_line", ""))
            if parsed is None:
                continue
            t_rel = np.nan
            if has_t_rel:
                try:
                    t_rel = float(row["t_rel_s"])
                except (TypeError, ValueError):
                    t_rel = np.nan

            # timer_us, ax_mg, ay_mg, az_mg, wx_dps, wy_dps, wz_dps
            rows.append([t_rel, *parsed])

    columns = ["t_rel_s", "timer_us", "ax_mg", "ay_mg", "az_mg", "wx_dps", "wy_dps", "wz_dps"]
    return pd.DataFrame(rows, columns=columns)


def mad_outlier_mask(series: pd.Series, k: float = 3.5) -> pd.Series:
    """Devolve uma máscara booleana True para valores válidos (não-outliers) via MAD."""
    med = series.median()
    mad = (series - med).abs().median()

    if mad == 0.0:
        q25, q75 = series.quantile(0.25), series.quantile(0.75)
        iqr = q75 - q25
        if iqr > 0.0:
            return (series - med).abs() <= (k * 0.7413 * iqr)
        return series == med

    modified_z = 0.6745 * (series - med).abs() / mad
    return modified_z <= k


def process_static_file(filepath: str, k_mad: float = 3.5, per_axis_filter: bool = False) -> dict:
    """Calcula médias brutas e filtradas (remoção de outliers) para um ficheiro estático."""
    df = load_imu_csv(filepath)
    signal_cols = ["ax_mg", "ay_mg", "az_mg", "wx_dps", "wy_dps", "wz_dps"]

    total_valid_lines = len(df)
    if total_valid_lines == 0:
        return {
            "file_name": os.path.basename(filepath),
            "filepath": filepath,
            "samples_total": 0,
            "samples_kept": 0,
            "samples_removed": 0,
            "removed_pct": 0.0,
        }

    if per_axis_filter:
        kept_counts = []
        record = {
            "file_name": os.path.basename(filepath),
            "filepath": filepath,
            "samples_total": total_valid_lines,
        }
        for col in signal_cols:
            mask = mad_outlier_mask(df[col], k=k_mad)
            clean_s = df.loc[mask, col]
            record[f"{col}_mean_raw"] = df[col].mean()
            record[f"{col}_mean"] = clean_s.mean()
            record[f"{col}_std"] = clean_s.std(ddof=1) if len(clean_s) > 1 else 0.0
            kept_counts.append(len(clean_s))

        avg_kept = float(np.mean(kept_counts))
        record["samples_kept"] = round(avg_kept, 1)
        record["samples_removed"] = round(total_valid_lines - avg_kept, 1)
        record["removed_pct"] = 100.0 * (total_valid_lines - avg_kept) / total_valid_lines
        return record

    joint_mask = pd.Series(True, index=df.index)
    for col in signal_cols:
        joint_mask &= mad_outlier_mask(df[col], k=k_mad)

    df_clean = df.loc[joint_mask]
    samples_kept = len(df_clean)
    samples_removed = total_valid_lines - samples_kept
    removed_pct = 100.0 * samples_removed / total_valid_lines if total_valid_lines > 0 else 0.0

    record = {
        "file_name": os.path.basename(filepath),
        "filepath": filepath,
        "samples_total": total_valid_lines,
        "samples_kept": samples_kept,
        "samples_removed": samples_removed,
        "removed_pct": removed_pct,
    }

    for col in signal_cols:
        record[f"{col}_mean_raw"] = df[col].mean()
        record[f"{col}_mean"] = df_clean[col].mean() if samples_kept > 0 else np.nan
        record[f"{col}_std"] = df_clean[col].std(ddof=1) if samples_kept > 1 else np.nan

    return record


def main():
    default_files = [
        "imu_log_20261203_150925_static1.csv",
        "imu_log_20261203_151046_static2.csv",
        "imu_log_20261203_151207_static3.csv",
    ]

    parser = argparse.ArgumentParser(
        description="Calcula as médias dos ficheiros CSV estáticos da IMU excluindo outliers."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=default_files,
        help="Ficheiros CSV a processar (por omissão: static1, static2 e static3 de 20261203_150925).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Pasta onde procurar os ficheiros caso não existam no diretório atual (padrão: data).",
    )
    parser.add_argument(
        "--k-mad",
        type=float,
        default=3.5,
        help="Limiar do Modified Z-score baseado em MAD para excluir outliers (padrão: 3.5).",
    )
    parser.add_argument(
        "--per-axis",
        action="store_true",
        help="Filtra outliers de forma independente por eixo em vez de exigir que todos os 6 eixos passem na mesma linha.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="static_means_data.csv",
        help="Nome do ficheiro CSV de resumo a guardar (padrão: static_means_data.csv).",
    )
    args = parser.parse_args()

    resolved_files = []
    for item in args.inputs:
        if os.path.isfile(item):
            resolved_files.append(item)
        else:
            candidate = os.path.join(args.data_dir, os.path.basename(item))
            if os.path.isfile(candidate):
                resolved_files.append(candidate)
            else:
                print(f"Aviso: ficheiro não encontrado: {item} (nem em {candidate})")

    # Remove duplicados mantendo a ordem
    resolved_files = list(dict.fromkeys(resolved_files))
    resolved_files = [f for f in resolved_files if os.path.abspath(f) != os.path.abspath(args.out)]

    if not resolved_files:
        print("Nenhum ficheiro válido encontrado para processar.")
        return

    results = [
        process_static_file(fp, k_mad=args.k_mad, per_axis_filter=args.per_axis)
        for fp in resolved_files
    ]
    res_df = pd.DataFrame(results)

    res_df.to_csv(args.out, index=False, encoding="utf-8")

    display_cols = [
        "file_name",
        "samples_total",
        "samples_kept",
        "removed_pct",
        "ax_mg_mean",
        "ay_mg_mean",
        "az_mg_mean",
        "wx_dps_mean",
        "wy_dps_mean",
        "wz_dps_mean",
    ]
    existing_cols = [c for c in display_cols if c in res_df.columns]
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")

    print("\nFiltered Means:")
    print(res_df[existing_cols].to_string(index=False))
    print(f"\nMeans data saved in: {args.out}")


if __name__ == "__main__":
    main()
