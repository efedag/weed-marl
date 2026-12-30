"""Deney CSV çıktılarından Dönem 4 karşılaştırma grafiklerini üretir."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_results(input_csv: Path, output_dir: Path) -> None:
    if not input_csv.exists():
        raise FileNotFoundError(f"Girdi CSV bulunamadı: {input_csv}")

    df = pd.read_csv(input_csv)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. İletişim kaybına göre ilaçlanan ot oranı
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (method, model), grp in df.groupby(["method", "comms_model"]):
        agg = (
            grp.groupby("comms_loss_rate")["sprayed_weed_rate_pct"]
            .agg(["mean", "std"])
            .reset_index()
        )
        ax.errorbar(
            agg["comms_loss_rate"],
            agg["mean"],
            yerr=agg["std"].fillna(0.0),
            marker="o",
            capsize=3,
            label=f"{method} ({model})",
        )
    ax.set_title("İletişim Kaybına Göre İlaçlanan Ot (%)")
    ax.set_xlabel("Hedef Kayıp Oranı")
    ax.set_ylabel("İlaçlanan Ot (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "weed_rate_vs_comms_loss.png", dpi=200)
    plt.close(fig)

    # 2. Dedektör hatasına göre ilaçlanan alan oranı
    if "detector_error_rate" in df.columns:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for method, grp in df.groupby("method"):
            agg = (
                grp.groupby("detector_error_rate")["sprayed_area_rate_pct"]
                .agg(["mean", "std"])
                .reset_index()
            )
            ax.errorbar(
                agg["detector_error_rate"],
                agg["mean"],
                yerr=agg["std"].fillna(0.0),
                marker="s",
                capsize=3,
                label=method,
            )
        ax.set_title("Dedektör Hatasına Göre İlaçlanan Alan (%)")
        ax.set_xlabel("Dedektör Hata Oranı")
        ax.set_ylabel("İlaçlanan Alan (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "area_rate_vs_detector_error.png", dpi=200)
        plt.close(fig)

    # 3. Yöntemlere göre ortalama toplam yol uzunluğu
    fig, ax = plt.subplots(figsize=(8, 4.5))
    methods = sorted(df["method"].unique())
    means = [df[df["method"] == m]["total_path_length"].mean() for m in methods]
    stds = [df[df["method"] == m]["total_path_length"].std() for m in methods]
    x = np.arange(len(methods))
    ax.bar(x, means, yerr=stds, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_title("Yöntemlere Göre Ortalama Toplam Yol")
    ax.set_ylabel("Toplam Yol")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "path_length_by_method.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deney CSV'lerinden grafik üretir")
    parser.add_argument("--input", type=Path, default=Path("results/period3_results.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()

    plot_results(args.input, args.output_dir)
    print(f"Grafikler kaydedildi: {args.output_dir}")


if __name__ == "__main__":
    main()