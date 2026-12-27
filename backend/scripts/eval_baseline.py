"""ANI-25: real-world classification baseline for the /predict model.

Run inside the api image, so the model file, Ultralytics version and preprocessing are exactly
what /predict uses (PowerShell, from backend/):

    docker compose run --rm --no-deps -v "${PWD}/scripts:/app/scripts:ro" `
        -v "C:/Users/Prince/ani-eval:/eval" api python scripts/eval_baseline.py <mode> ...

Modes:
  scans    re-run every stored scan doc; check accepted ones against their stored result
  folder   evaluate a <true_label>/<image> folder (A0: held-out split), optional train manifest
  report   metrics for one or more runs, side by side
  selftest check the metric maths on made-up rows

Photos and predictions are user data: write them outside the repo (/eval), never commit them.
Labels: <run>/labels.csv with scan_id,crop,mode,true_label,certainty,labeller,checked_by,notes.
"""
import argparse
import base64
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # /app, so `api` imports

CUTOFF = 0.70  # production MIN_PREDICTION_CONFIDENCE; reported here, never changed (decision 2026-12-27)
SWEEP = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30 .. 0.95
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_COLUMNS = ["scan_id", "crop", "mode", "true_label", "certainty", "labeller", "checked_by", "notes"]
BASE_COLUMNS = [
    "scan_id", "crop", "mode", "stored_state", "stored_reason", "stored_result", "match",
    "leak", "decision", "reason", "pred_label", "filtered_conf", "best_all_label", "best_all_conf",
]


# ---------- classification (production code, imported lazily so report/selftest need no model)

def classify(image_bytes: bytes, crop: str, mode: str) -> dict:
    from PIL import Image
    from api import predict as p

    row = {"decision": "", "reason": "", "pred_label": "", "filtered_conf": "",
           "best_all_label": "", "best_all_conf": ""}
    try:
        result = p.run_prediction(image_bytes, crop, mode)
        row.update(decision="accepted", pred_label=result["top_label"])
    except p.InvalidImageError:
        row.update(decision="invalid_image", reason="INVALID_IMAGE")
        return row
    except p.NoSuitablePredictionError as exc:
        row.update(decision="rejected", reason=exc.reason)

    with Image.open(BytesIO(image_bytes)) as image:
        probs = p.model(image.convert("RGB"), verbose=False)[0].probs.data.tolist()
    names = p.model.names
    # Same candidate rule as predict.py: classes of the selected crop, pest vs non-pest by mode.
    wanted = p.normalize_crop(crop)
    pest_mode = mode.strip().lower() == "pest"
    candidates = [i for i, n in names.items()
                  if p.normalize_crop(p.get_crop_name(n)) == wanted and (n in p.PEST_LABELS) == pest_mode]
    best_all = max(names, key=lambda i: probs[i])
    row.update(best_all_label=names[best_all], best_all_conf=f"{probs[best_all]:.4f}")
    row.update({f"p_{names[i]}": f"{probs[i]:.4f}" for i in names})
    if candidates:
        best = max(candidates, key=lambda i: probs[i])
        row.update(filtered_conf=f"{probs[best]:.4f}")
        if row["decision"] == "accepted" and names[best] != row["pred_label"]:
            sys.exit(f"PARITY FAIL: production chose {row['pred_label']}, script chose {names[best]}")
        if row["reason"] == "LOW_CONFIDENCE" and probs[best] >= CUTOFF:
            sys.exit(f"PARITY FAIL: production rejected at {probs[best]:.4f} >= {CUTOFF}")
        row["pred_label"] = names[best]  # also kept for rejections, so lower cut-offs can be swept
        row["_conf_display"] = f"{probs[best]:.1%}"  # same format as the stored overall_accuracy
    return row


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prob_columns(rows: list[dict]) -> list[str]:
    return sorted({key for row in rows for key in row if key.startswith("p_")})


# ---------- mode: scans

def cmd_scans(args) -> None:
    from couchbase.auth import PasswordAuthenticator
    from couchbase.cluster import Cluster
    from couchbase.options import ClusterOptions
    from api.config import CB_BUCKET, CB_HOST, CB_PASSWORD, CB_USER

    cluster = Cluster(f"couchbase://{CB_HOST}", ClusterOptions(PasswordAuthenticator(CB_USER, CB_PASSWORD)))
    docs = list(cluster.query(
        f"SELECT s.* FROM `{CB_BUCKET}` s WHERE s.type = 'scan_result' ORDER BY s.`timestamp`"))
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    rows = []
    for doc in docs:
        image_bytes = base64.b64decode(doc["image_base64"])
        ext = ".png" if doc.get("image_content_type") == "image/png" else ".jpg"
        (out / "images" / f"{doc['scan_id']}{ext}").write_bytes(image_bytes)
        row = classify(image_bytes, doc["crop"], doc["scan_mode"])
        state = doc.get("classification_state", "")
        reason = doc.get("failure_reason", "")
        if state == "classified":
            stored = f"{doc.get('disease_detail', '')} @ {doc.get('overall_accuracy', '')}"
            match = (row["decision"] == "accepted"
                     and doc.get("disease_detail") == row["pred_label"].replace("_", " ")
                     and doc.get("overall_accuracy") == row.get("_conf_display"))
        elif state == "failed":
            stored = reason
            expected = "INVALID_IMAGE" if doc.get("status") == "invalid_image" else reason
            match = row["reason"] == expected
        else:
            stored, match = "", ""  # still "captured": nothing to compare against
        row.update(scan_id=doc["scan_id"], crop=doc["crop"], mode=doc["scan_mode"], stored_state=state,
                   stored_reason=reason, stored_result=stored, match=match, leak="")
        rows.append(row)

    write_csv(out / "predictions.csv", rows, BASE_COLUMNS + prob_columns(rows))
    write_csv(out / "labels_template.csv",
              [{"scan_id": r["scan_id"], "crop": r["crop"], "mode": r["mode"]} for r in rows], LABEL_COLUMNS)
    checked = [r for r in rows if r["match"] != ""]
    print(f"{len(rows)} scans; match with stored production result: "
          f"{sum(r['match'] is True for r in checked)}/{len(checked)}")
    for r in checked:
        if r["match"] is not True:
            print(f"  MISMATCH {r['scan_id']}: stored {r['stored_result']!r}, re-run "
                  f"{r['decision']} {r['reason']} {r['pred_label']} {r['filtered_conf']}")


# ---------- mode: folder (A0)

def cmd_folder(args) -> None:
    from api import predict as p

    leaked = set()
    if args.train_manifest:
        with open(args.train_manifest, newline="", encoding="utf-8") as handle:
            leaked = {row["sha256"].lower() for row in csv.DictReader(handle)}
    known = set(p.model.names.values())
    rows, labels, skipped = [], [], Counter()
    for class_dir in sorted(d for d in Path(args.images).iterdir() if d.is_dir()):
        if class_dir.name not in known:
            skipped[class_dir.name] += 1
            continue
        crop = p.get_crop_name(class_dir.name)  # simulate a user who picked the right crop and mode
        mode = "pest" if class_dir.name in p.PEST_LABELS else "disease"
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            image_bytes = path.read_bytes()
            sample_id = f"{class_dir.name}/{path.name}"
            row = classify(image_bytes, crop, mode)
            row.update(scan_id=sample_id, crop=crop, mode=mode, stored_state="", stored_reason="",
                       stored_result="", match="",
                       leak=(hashlib.sha256(image_bytes).hexdigest() in leaked) if args.train_manifest else "")
            rows.append(row)
            labels.append({"scan_id": sample_id, "crop": crop, "mode": mode, "true_label": class_dir.name,
                           "certainty": "sure", "labeller": "dataset folder"})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "predictions.csv", rows, BASE_COLUMNS + prob_columns(rows))
    write_csv(out / "labels.csv", labels, LABEL_COLUMNS)
    (out / "NOTE.txt").write_text(
        (args.note or "") + ("" if args.train_manifest else "\nNo train manifest: leak check not done.")
        + "\nNear-duplicate check not done (needs the train images, not only hashes).\n", encoding="utf-8")
    print(f"{len(rows)} images; leaks: {sum(r['leak'] is True for r in rows)}; "
          f"skipped unknown class folders: {dict(skipped) or 'none'}")


# ---------- metrics

def answered(row: dict, cutoff: float) -> bool:
    """Would this row get a diagnosis at this cut-off? Only confidence rejections can change."""
    return row["filtered_conf"] != "" and row["reason"] in ("", "LOW_CONFIDENCE") \
        and float(row["filtered_conf"]) >= cutoff


def cutoff_sweep(rows: list[dict], cutoffs: list[float]) -> list[dict]:
    result = []
    for cutoff in cutoffs:
        hits = [r for r in rows if answered(r, cutoff)]
        labelled = [r for r in hits if r.get("true_label")]
        correct = sum(r["pred_label"] == r["true_label"] for r in labelled)
        result.append({"cutoff": cutoff, "coverage": len(hits) / len(rows) if rows else 0.0,
                       "answered": len(hits), "labelled": len(labelled),
                       "accuracy": correct / len(labelled) if labelled else None})
    return result


def wrong_crop_or_mode(row: dict) -> bool:
    """Best class over all 26 is another crop or mode, above the cut-off, and wasn't chosen."""
    best = row["best_all_label"]
    return bool(best) and best != row["pred_label"] and float(row["best_all_conf"]) >= CUTOFF


def load_run(run_dir: Path, include_leaks: bool = False) -> tuple[list[dict], int]:
    with open(run_dir / "predictions.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    labels = {}
    labels_path = run_dir / "labels.csv"
    if labels_path.exists():
        with open(labels_path, newline="", encoding="utf-8") as handle:
            labels = {r["scan_id"]: r for r in csv.DictReader(handle)}
    for row in rows:
        label = labels.get(row["scan_id"], {})
        usable = label.get("true_label") and label.get("certainty") in ("sure", "unsure")
        row["true_label"] = label.get("true_label", "") if usable else ""
        row["certainty"] = label.get("certainty", "") if usable else ""
    leaks = sum(r["leak"] == "True" for r in rows)
    if not include_leaks:
        rows = [r for r in rows if r["leak"] != "True"]
    return rows, leaks


def pct(value) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def summarize(rows: list[dict]) -> dict:
    accepted = [r for r in rows if r["decision"] == "accepted"]
    labelled = [r for r in rows if r["true_label"]]
    sure = [r for r in labelled if r["certainty"] == "sure"]

    def selective(subset):
        hits = [r for r in subset if r["decision"] == "accepted"]
        return sum(r["pred_label"] == r["true_label"] for r in hits) / len(hits) if hits else None

    match = [r for r in rows if r["match"] in ("True", "False")]
    return {
        "n": len(rows), "accepted": len(accepted), "coverage": len(accepted) / len(rows) if rows else None,
        "labelled": len(labelled), "sure": len(sure),
        "selective_all": selective(labelled), "selective_sure": selective(sure),
        "wrong_crop_mode": sum(wrong_crop_or_mode(r) for r in rows),
        "parity": f"{sum(r['match'] == 'True' for r in match)}/{len(match)}" if match else "n/a",
    }


def run_section(name: str, rows: list[dict], leaks: int, note: str) -> list[str]:
    lines = [f"## {name}", ""]
    if note.strip():
        lines += [f"> {line}" for line in note.strip().splitlines()] + [""]
    s = summarize(rows)
    lines += [f"- Images: {s['n']} (leaks excluded: {leaks}); answered at {CUTOFF:.2f}: {s['accepted']} "
              f"(coverage {pct(s['coverage'])})",
              f"- Labelled: {s['labelled']} (sure: {s['sure']}); selective accuracy all labelled "
              f"{pct(s['selective_all'])}, sure only {pct(s['selective_sure'])}",
              f"- Accepted scans reproducing the stored production result: {s['parity']}",
              f"- Best class over all 26 is another crop/mode at >= {CUTOFF:.2f}: {s['wrong_crop_mode']}", ""]

    lines += ["### Coverage by selected crop and mode", "", "| crop | mode | n | answered | rejected reasons |",
              "|---|---|---|---|---|"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["crop"].lower().replace("corn", "maize"), r["mode"])].append(r)
    for (crop, mode), group in sorted(groups.items()):
        reasons = Counter(r["reason"] for r in group if r["decision"] != "accepted")
        lines.append(f"| {crop} | {mode} | {len(group)} | {sum(r['decision'] == 'accepted' for r in group)} | "
                     f"{', '.join(f'{k} {v}' for k, v in reasons.items()) or '-'} |")

    rejected = [float(r["filtered_conf"]) for r in rows if r["reason"] == "LOW_CONFIDENCE"]
    bins = [(0.0, 0.3), (0.3, 0.5), (0.5, 0.6), (0.6, 0.7)]
    lines += ["", "### Scores of LOW_CONFIDENCE rejections", "",
              "| " + " | ".join(f"{lo:.1f}-{hi:.1f}" for lo, hi in bins) + " |",
              "|" + "---|" * len(bins),
              "| " + " | ".join(str(sum(lo <= c < hi for c in rejected)) for lo, hi in bins) + " |", ""]

    lines += ["### Cut-off sweep (0.70 = production)", "",
              "| cut-off | coverage | answered | labelled answered | accuracy |", "|---|---|---|---|---|"]
    for step in cutoff_sweep(rows, SWEEP):
        mark = " **(current)**" if abs(step["cutoff"] - CUTOFF) < 1e-9 else ""
        lines.append(f"| {step['cutoff']:.2f}{mark} | {pct(step['coverage'])} | {step['answered']} | "
                     f"{step['labelled']} | {pct(step['accuracy'])} |")

    labelled = [r for r in rows if r["true_label"]]
    lines += ["", "### Per class (true label)", ""]
    if not labelled:
        lines += ["No labels yet: fill labels.csv (copy labels_template.csv) and run report again.", ""]
        return lines
    lines += ["| true label | n | answered | correct |", "|---|---|---|---|"]
    by_true = defaultdict(list)
    for r in labelled:
        by_true[r["true_label"]].append(r)
    for label, group in sorted(by_true.items()):
        hits = [r for r in group if r["decision"] == "accepted"]
        lines.append(f"| {label} | {len(group)} | {len(hits)} | {sum(r['pred_label'] == label for r in hits)} |")

    predicted = sorted({r["pred_label"] for r in labelled if r["decision"] == "accepted"})
    columns = predicted + ["REJECTED"]
    lines += ["", "### Confusion matrix (rows = true, columns = answer at 0.70)", "",
              "| true \\ predicted | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for label, group in sorted(by_true.items()):
        counts = Counter(r["pred_label"] if r["decision"] == "accepted" else "REJECTED" for r in group)
        lines.append(f"| {label} | " + " | ".join(str(counts.get(c, 0) or "") for c in columns) + " |")
    return lines + [""]


def cmd_report(args) -> None:
    sections, summary = [], []
    for spec in args.run:
        name, _, directory = spec.partition("=")
        run_dir = Path(directory)
        rows, leaks = load_run(run_dir)
        note_path = run_dir / "NOTE.txt"
        note = note_path.read_text(encoding="utf-8") if note_path.exists() else ""
        s = summarize(rows)
        summary.append(f"| {name} | {s['n']} | {pct(s['coverage'])} | {s['labelled']} | "
                       f"{pct(s['selective_all'])} | {pct(s['selective_sure'])} | {s['wrong_crop_mode']} | "
                       f"{s['parity']} |")
        sections += run_section(name, rows, leaks, note)
    lines = ["# ANI-25 classification baseline", "",
             "| run | images | coverage @0.70 | labelled | selective acc. (all) | selective acc. (sure) | "
             "wrong crop/mode | parity |", "|---|---|---|---|---|---|---|---|", *summary, "", *sections]
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"report -> {args.out}")


# ---------- mode: selftest

def cmd_selftest(_args) -> None:
    def row(conf, pred, true="", reason="LOW_CONFIDENCE", decision="rejected", best="", best_conf="0"):
        return {"filtered_conf": conf, "pred_label": pred, "true_label": true, "reason": reason,
                "decision": decision, "best_all_label": best or pred, "best_all_conf": best_conf,
                "certainty": "sure" if true else "", "match": "", "crop": "Rice", "mode": "disease"}

    rows = [
        row("0.95", "A", "A", reason="", decision="accepted"),   # right, confident
        row("0.80", "B", "A", reason="", decision="accepted"),   # wrong, confident
        row("0.65", "A", "A"),                                   # right, rejected at 0.70
        row("0.40", "C"),                                        # unlabelled, low
        row("", "", reason="INVALID_IMAGE", decision="invalid_image"),
    ]
    sweep = {s["cutoff"]: s for s in cutoff_sweep(rows, [0.6, 0.7, 0.9])}
    assert sweep[0.7]["answered"] == 2 and sweep[0.7]["coverage"] == 2 / 5
    assert sweep[0.7]["accuracy"] == 0.5
    assert sweep[0.6]["answered"] == 3 and abs(sweep[0.6]["accuracy"] - 2 / 3) < 1e-9
    assert sweep[0.9]["answered"] == 1 and sweep[0.9]["accuracy"] == 1.0
    assert cutoff_sweep([], [0.7])[0]["accuracy"] is None

    s = summarize(rows)
    assert s["accepted"] == 2 and s["labelled"] == 3 and s["selective_all"] == 0.5

    assert wrong_crop_or_mode(row("0.20", "A", best="Corn_Borers", best_conf="0.84"))
    assert not wrong_crop_or_mode(row("0.20", "A", best="Corn_Borers", best_conf="0.60"))
    assert not wrong_crop_or_mode(row("0.90", "A", best_conf="0.90"))
    print("selftest OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    scans = sub.add_parser("scans")
    scans.add_argument("--out", required=True)
    folder = sub.add_parser("folder")
    folder.add_argument("--images", required=True, help="folder of <class_name>/<image>")
    folder.add_argument("--train-manifest", help="CSV path,sha256 from make_manifest.py")
    folder.add_argument("--note", default="")
    folder.add_argument("--out", required=True)
    report = sub.add_parser("report")
    report.add_argument("--run", action="append", required=True, help="NAME=DIR (repeatable)")
    report.add_argument("--out", required=True)
    sub.add_parser("selftest")
    args = parser.parse_args()
    {"scans": cmd_scans, "folder": cmd_folder, "report": cmd_report, "selftest": cmd_selftest}[args.mode](args)


if __name__ == "__main__":
    main()
