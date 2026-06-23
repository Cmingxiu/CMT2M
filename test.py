#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Parse eval logs and extract multiple metrics (ignore 'conf.').

Supported metrics by default:
  FID, Diversity, TOP1, TOP2, TOP3, Matching, Multimodality

Usage:
  python parse_eval_logs.py --root /path/to/logs --pattern "*.log" --recursive
"""

import argparse
import csv
import glob
import os
import re
from typing import Dict, Optional, List, Tuple

# Metrics to extract: {name: regex}
# Note:
# - TOP2 / TOP3 sometimes appear as "TOP2. 0.591" with a dot.
# - We take the last occurrence in the file (logs may include multiple runs).
METRICS = {
    "FID": re.compile(r"\bFID\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    "Diversity": re.compile(r"\bDiversity\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    "TOP1": re.compile(r"\bTOP1\s*[:\.\s]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    "TOP2": re.compile(r"\bTOP2\s*[:\.\s]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    "TOP3": re.compile(r"\bTOP3\s*[:\.\s]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    "Matching": re.compile(r"\bMatching\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    "Multimodality": re.compile(r"\bMultimodality\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
}

DEFAULT_HEADERS = ["log_file"] + list(METRICS.keys())


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def find_last_value(pattern: re.Pattern, text: str) -> Optional[float]:
    ms = list(pattern.finditer(text))
    if not ms:
        return None
    return float(ms[-1].group(1))


def parse_metrics(text: str) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for k, pat in METRICS.items():
        out[k] = find_last_value(pat, text)
    return out


def collect_logs(root: str, pattern: str, recursive: bool) -> List[str]:
    if recursive and "**" not in pattern:
        pattern = os.path.join("**", pattern)

    if os.path.isabs(pattern):
        paths = glob.glob(pattern, recursive=recursive)
    else:
        paths = glob.glob(os.path.join(root, pattern), recursive=recursive)

    paths = [p for p in paths if os.path.isfile(p)]
    paths.sort()
    return paths


def fmt(v: Optional[float]) -> str:
    return "" if v is None else f"{v:.6g}"


def print_table(headers: List[str], rows: List[List[str]]) -> None:
    colw = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            colw[i] = max(colw[i], len(cell))

    def line(ch: str) -> str:
        return "+" + "+".join((ch * (w + 2)) for w in colw) + "+"

    print(line("-"))
    print("| " + " | ".join(headers[i].ljust(colw[i]) for i in range(len(headers))) + " |")
    print(line("="))
    for r in rows:
        print("| " + " | ".join(r[i].ljust(colw[i]) for i in range(len(headers))) + " |")
    print(line("-"))


def write_csv(path: str, headers: List[str], rows: List[List[str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for r in rows:
            # CSV里保持原始数值（不是fmt字符串）也可以；这里写fmt后的字符串更直观
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./checkpoints/t2m/my_t2m8/eval", help="root directory to search logs")
    ap.add_argument("--pattern", type=str, default="*.log", help='glob pattern, e.g. "*.log" or "name*.log"')
    ap.add_argument("--recursive", action="store_true", help="recursive search under root")
    ap.add_argument("--csv", type=str, default="parsed_metrics.csv", help="output csv filename or path")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    paths = collect_logs(root, args.pattern, recursive=args.recursive)

    if not paths:
        print(f"[ERROR] No log files found under: {root}  pattern={args.pattern}  recursive={args.recursive}")
        return

    headers = DEFAULT_HEADERS

    table_rows: List[List[str]] = []
    for p in paths:
        text = read_text(p)
        m = parse_metrics(text)

        rel = os.path.relpath(p, root)
        row = [rel] + [fmt(m[k]) for k in METRICS.keys()]
        table_rows.append(row)

    print_table(headers, table_rows)

    out_csv = args.csv
    if not os.path.isabs(out_csv):
        out_csv = os.path.join(root, out_csv)
    write_csv(out_csv, headers, table_rows)
    print(f"[OK] Wrote CSV: {out_csv}")


if __name__ == "__main__":
    main()
