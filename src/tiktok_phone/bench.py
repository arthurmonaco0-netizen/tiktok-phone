"""Benchmark report from session event logs (and optional human labels)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def _load(session: Path) -> list[dict]:
    return [json.loads(l) for l in open(session / "events.jsonl") if l.strip()]


def _pct(a, q):
    return round(float(np.percentile(a, q)), 1) if len(a) else None


def _row(name, a, unit="ms"):
    return f"| {name} | {len(a)} | {_pct(a, 50)} | {_pct(a, 95)} | {unit} |"


def report(sessions: list[Path], labels: Path | None = None) -> dict:
    lag, bar_ms, classify, skip_mot, end_mot, gest = [], [], [], [], [], []
    end_err, end_methods, decisions = [], {}, {}
    videos = watched = skipped = 0
    minutes = 0.0
    for s in sessions:
        evs = _load(s)
        stats = [e for e in evs if e["type"] == "stats"]
        if stats:
            last = stats[-1]
            videos += last["videos"]
            watched += last["watched"]
            skipped += last["skipped"]
            minutes += last["elapsed_s"] / 60
        # per-event metrics
        sent = {}
        last_end = {}
        for e in evs:
            t = e["type"]
            if t == "video.classified":
                classify.append(e["latency_ms"])
                decisions[(s.name, e["video"])] = e
            elif t == "gesture.verified":
                gest.append(e["latency_ms"])
            elif t == "video.ended":
                end_methods[e["method"] + ":" + e["kind"]] = end_methods.get(e["method"] + ":" + e["kind"], 0) + 1
            elif t == "video.end_truth" and e.get("error_ms") is not None and e.get("kind") == "wrap":
                end_err.append(e["error_ms"])
        # latency arrays stored by the engine in the final stats event
        if stats:
            L = stats[-1]["latency"]
            # the engine only keeps percentiles; re-derive sample lists where kept
        lat_file = s / "latency.json"
        if lat_file.exists():
            d = json.loads(lat_file.read_text())
            lag += d.get("frame_lag", [])
            bar_ms += d.get("bar_ms", [])
            skip_mot += d.get("skip_to_motion", [])
            end_mot += d.get("end_to_motion", [])
    md = ["# tiktok-phone benchmark", "",
          f"Sessions: {len(sessions)} · minutes: {minutes:.1f} · videos: {videos} "
          f"(watched {watched}, skipped {skipped}) · "
          f"{(videos / minutes if minutes else 0):.1f} videos/min", "",
          "## Latency", "", "| metric | n | p50 | p95 | unit |", "|---|---|---|---|---|",
          _row("capture: frame composed → in our process", lag),
          _row("progress-bar read per frame (CPU)", bar_ms),
          _row("classification: video settled → decision", classify),
          _row("irrelevant: decision → screen starts moving", skip_mot),
          _row("end: end detected → screen starts moving", end_mot),
          _row("gesture: first event → screen starts moving", gest), ""]
    md += ["## End of video", "", "| how it ended | count |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in sorted(end_methods.items())]
    if end_err:
        a = np.abs(end_err)
        md += ["", f"Prediction error vs. the real restart (observe mode, n={len(end_err)}): "
               f"median |err| {np.median(a):.0f} ms, p95 {np.percentile(a, 95):.0f} ms, "
               f"within 250 ms: {100 * (a <= 250).mean():.0f}%"]
    data = {"videos": videos, "watched": watched, "skipped": skipped, "minutes": minutes,
            "end_methods": end_methods, "end_error_ms": end_err}
    if labels and labels.exists():
        tp = fp = tn = fn = 0
        for r in csv.DictReader(open(labels)):
            key = (r["session"], int(r["video"]))
            d = decisions.get(key)
            if d is None:
                continue
            truth = r["in_niche"].strip() in ("1", "yes", "y", "sim")
            pred = d["label"] == "watch"
            tp += truth and pred
            fp += (not truth) and pred
            tn += (not truth) and (not pred)
            fn += truth and (not pred)
        n = tp + fp + tn + fn
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        md += ["", "## Niche classification (vs. labels)", "",
               f"n={n} · accuracy {(tp + tn) / n:.2f} · precision {prec if prec is None else round(prec, 2)}"
               f" · recall {rec if rec is None else round(rec, 2)} · TP {tp} FP {fp} TN {tn} FN {fn}"]
        data["classification"] = {"n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                                  "precision": prec, "recall": rec}
    data.update(lag=lag[:0], latency={k: {"n": len(v), "p50": _pct(v, 50), "p95": _pct(v, 95)}
                                      for k, v in (("frame_lag", lag), ("bar_ms", bar_ms),
                                                   ("classify", classify), ("skip_to_motion", skip_mot),
                                                   ("end_to_motion", end_mot), ("gesture", gest))})
    return {"markdown": "\n".join(md), "data": data}
