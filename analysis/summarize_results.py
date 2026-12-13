"""Ham deney CSV dosyasından yöntem ve iletişim koşulu bazlı
ilk sonuç özet tablosunu (ortalama ± standart sapma) üretir.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    avg = sum(values) / n
    if n == 1:
        return avg, 0.0
    var = sum((x - avg) ** 2 for x in values) / (n - 1)
    return avg, math.sqrt(var)


def summarize_csv(input_csv: Path, output_csv: Path) -> list[dict[str, str]]:
    if not input_csv.exists():
        raise FileNotFoundError(f"Girdi CSV dosyası bulunamadı: {input_csv}")

    with input_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError("CSV dosyası boş.")

    # (method, comms_model, comms_loss_rate) bazında grupla
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        key = (r["method"], r["comms_model"], r["comms_loss_rate"])
        groups[key].append(r)

    summary_rows: list[dict[str, str]] = []
    for (method, comms_model, loss_rate), items in sorted(groups.items()):
        steps = [float(x["completion_steps"]) for x in items]
        weed_pct = [float(x["sprayed_weed_rate_pct"]) for x in items]
        area_pct = [float(x["sprayed_area_rate_pct"]) for x in items]
        path_len = [float(x["total_path_length"]) for x in items]
        msg_sent = [float(x["messages_sent"]) for x in items]
        msg_loss_pct = [float(x["message_loss_rate_pct"]) for x in items]

        s_m, s_s = mean_std(steps)
        w_m, w_s = mean_std(weed_pct)
        a_m, a_s = mean_std(area_pct)
        p_m, p_s = mean_std(path_len)
        ms_m, ms_s = mean_std(msg_sent)
        ml_m, ml_s = mean_std(msg_loss_pct)

        summary_rows.append(
            {
                "Yontem": method,
                "Iletisim_Modeli": comms_model,
                "Hedef_Kayip": loss_rate,
                "Kosum_Sayisi": str(len(items)),
                "Tamamlanma_Adimi": f"{s_m:.1f} ± {s_s:.1f}",
                "Ilaclanan_Ot_%": f"{w_m:.2f} ± {w_s:.2f}",
                "Ilaclanan_Alan_%": f"{a_m:.2f} ± {a_s:.2f}",
                "Toplam_Yol": f"{p_m:.1f} ± {p_s:.1f}",
                "Gonderilen_Mesaj": f"{ms_m:.1f} ± {ms_s:.1f}",
                "Gerceklesen_Kayip_%": f"{ml_m:.2f} ± {ml_s:.2f}",
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(summary_rows[0].keys())
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    return summary_rows


def print_markdown_table(summary_rows: list[dict[str, str]]) -> None:
    headers = list(summary_rows[0].keys())
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in summary_rows:
        print("| " + " | ".join(row[h] for h in headers) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deney sonuçlarından özet tablo üretir")
    parser.add_argument("--input", type=Path, default=Path("results/period3_results.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/period3_summary_table.csv"))
    args = parser.parse_args()

    summary = summarize_csv(args.input, args.output)
    print(f"Özet tablo kaydedildi: {args.output}\n")
    print_markdown_table(summary)


if __name__ == "__main__":
    main()