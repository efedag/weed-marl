"""Ham deney CSV dosyasından yöntem, iletişim koşulu ve dedektör hata oranı
bazlı özet tabloları (ortalama ± standart sapma) üretir.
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


def _build_summary_rows(
    rows: list[dict[str, str]],
    include_detector_error: bool,
) -> list[dict[str, str]]:
    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        if include_detector_error:
            key = (
                r["method"],
                r["comms_model"],
                r["comms_loss_rate"],
                r.get("detector_error_rate", "0.0"),
            )
        else:
            key = (r["method"], r["comms_model"], r["comms_loss_rate"])
        groups[key].append(r)

    summary_rows: list[dict[str, str]] = []
    for key, items in sorted(groups.items()):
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

        row: dict[str, str] = {
            "Yontem": key[0],
            "Iletisim_Modeli": key[1],
            "Hedef_Kayip": key[2],
        }
        if include_detector_error:
            row["Dedektor_Hatasi"] = key[3]

        row.update(
            {
                "Kosum_Sayisi": str(len(items)),
                "Tamamlanma_Adimi": f"{s_m:.1f} ± {s_s:.1f}",
                "Ilaclanan_Ot_%": f"{w_m:.2f} ± {w_s:.2f}",
                "Ilaclanan_Alan_%": f"{a_m:.2f} ± {a_s:.2f}",
                "Toplam_Yol": f"{p_m:.1f} ± {p_s:.1f}",
                "Gonderilen_Mesaj": f"{ms_m:.1f} ± {ms_s:.1f}",
                "Gerceklesen_Kayip_%": f"{ml_m:.2f} ± {ml_s:.2f}",
            }
        )
        summary_rows.append(row)

    return summary_rows


def summarize_csv(input_csv: Path, output_csv: Path) -> list[dict[str, str]]:
    if not input_csv.exists():
        raise FileNotFoundError(f"Girdi CSV dosyası bulunamadı: {input_csv}")

    with input_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError("CSV dosyası boş.")

    summary_rows = _build_summary_rows(rows, include_detector_error=False)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(summary_rows[0].keys())
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    return summary_rows


def summarize_by_detector_error(input_csv: Path, output_csv: Path) -> list[dict[str, str]]:
    if not input_csv.exists():
        raise FileNotFoundError(f"Girdi CSV dosyası bulunamadı: {input_csv}")

    with input_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError("CSV dosyası boş.")

    summary_rows = _build_summary_rows(rows, include_detector_error=True)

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
    parser.add_argument(
        "--detector-output",
        type=Path,
        default=None,
        help="Dedektör hata oranı kırılım CSV yolu (opsiyonel)",
    )
    args = parser.parse_args()

    summary = summarize_csv(args.input, args.output)
    print(f"Özet tablo kaydedildi: {args.output}\n")
    print_markdown_table(summary)

    if args.detector_output is not None:
        det_summary = summarize_by_detector_error(args.input, args.detector_output)
        print(f"\nDedektör hata kırılımı kaydedildi: {args.detector_output}\n")
        print_markdown_table(det_summary)


if __name__ == "__main__":
    main()