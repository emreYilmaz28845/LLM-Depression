"""Advisor workbook: zero-shot vs many-shot Qwen3.8 decisions and explanations, one tab per dataset (OZY-176).

Rows are sorted: decisions differ first, then both wrong, then the rest. Subject IDs are replaced by an anonymous
number per dataset (the same number is used for cited examples, so they can be looked up); the map is written next to
the workbook and must stay local. Deterministic, no model calls. Prints only aggregate counts, never explanation text
(the Turkish tab must not be read by an external model).
Usage: python experiments/papermaxxing/explanation_sheet.py --out outputs/explanation_sheet/explanations_0shot_vs_manyshot.xlsx
"""
import argparse
import json
import hashlib
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

HERE = Path(__file__).resolve().parents[2]
FOLDS = HERE / "outputs/manyshot_folds"
DAIC_MANY = Path("/home/emre/Projects/AudioLLM/worktrees/LLM-Depression-feat-qwen-manyshot-explain/"
                 "outputs/qwen_manyshot_explain/full_daic")
MANIFESTS = HERE / "outputs/explanation_sheet/manifests"  # copies of the run manifests (sha checked below)


def transcripts(tab, zero_dir):
    """Subject text exactly as the runner gave it to the model (same loader, same manifest as the run)."""
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE / "experiments/manyshot_qwen_explain"))
    import run_qwen_manyshot_explain as R  # noqa: PLC0415  (needs torch for src.data.runtime)

    info = json.loads((Path(zero_dir) / "run_info.json").read_text())
    src = Path(info["manifest"])
    local = MANIFESTS / src.name
    assert hashlib.sha256(local.read_bytes()).hexdigest() == info["manifest_sha256"], local
    rows = [json.loads(x) for x in local.read_text().splitlines() if x.strip()]
    if tab == "DAIC":
        subs = R.load_daic(rows)
    elif tab == "Turkish":
        subs = R.load_turkish(rows)
    else:
        subs = R.load_harmonized(rows, tab.lower())
    return {k: v["text"] for k, v in subs.items()}


RUNS = [  # tab, zero-shot dir, many-shot dir, protocol, score name
    ("DAIC", HERE / "outputs/shot_curve/n0", DAIC_MANY, "official test 47, 142 train+dev shots", None),
    ("Androids", FOLDS / "androids_0", FOLDS / "androids_all", "LoRA 5 folds, shots = fold train", None),
    ("CMDC", FOLDS / "cmdc_0", FOLDS / "cmdc_all", "LoRA 5 folds, shots = fold train", None),
    ("D3TEC", FOLDS / "d3tec_0", FOLDS / "d3tec_all", "LoRA 5 folds, shots = fold train", None),
    ("Turkish", FOLDS / "turkish_0", FOLDS / "turkish_all", "LoRA 5 folds, shots = fold train", "BDI"),
]
LAB = {0: "Non-depressed", 1: "Depressed"}
WRAP = Alignment(wrap_text=True, vertical="top")
HEAD = Font(bold=True)
DIFF = PatternFill("solid", fgColor="FFF2CC")


def f1_score(y, p, average="macro"):
    f = []
    for c in (0, 1):
        tp = sum(a == c and b == c for a, b in zip(y, p))
        fp = sum(a != c and b == c for a, b in zip(y, p))
        fn = sum(a == c and b != c for a, b in zip(y, p))
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f) / 2


def load(d):
    rows = [json.loads(x) for x in (Path(d) / "responses.jsonl").read_text().splitlines() if x.strip()]
    return {str(r["subject_id"]): r for r in rows}


def headline(d):
    m = json.loads((Path(d) / "metrics.json").read_text())
    return m.get("fold_mean_macro_f1", m.get("macro_f1"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--transcripts", action="store_true", help="add the full transcript column (off by default)")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    summ = wb.active
    summ.title = "Summary"
    summ.append(["Dataset", "Protocol", "Subjects", "Zero-shot macro-F1", "Many-shot macro-F1",
                 "Decisions differ", "…many-shot right", "…zero-shot right", "Both wrong", "Both right"])
    anon_maps = {}
    for tab, zd, md, proto, score_name in RUNS:
        z, m = load(zd), load(md)
        text = transcripts(tab, zd) if a.transcripts else {}
        assert not a.transcripts or set(z) <= set(text), tab
        assert set(z) == set(m), tab
        sids = sorted(z)
        amap = {s: i + 1 for i, s in enumerate(sids)}
        anon_maps[tab] = amap
        y = [int(z[s]["label"]) for s in sids]
        assert all(int(m[s]["label"]) == int(z[s]["label"]) for s in sids), tab

        def cat(s):
            zp, mp, t = int(z[s]["pred"]), int(m[s]["pred"]), int(z[s]["label"])
            if zp != mp:
                return 0, ("Many-shot" if mp == t else "Zero-shot")
            return (1, "Both wrong") if zp != t else (2, "Both right")

        cats = {s: cat(s) for s in sids}
        n_diff = sum(c[0] == 0 for c in cats.values())
        summ.append([tab, proto, len(sids), round(headline(zd), 3), round(headline(md), 3), n_diff,
                     sum(c[1] == "Many-shot" for c in cats.values()),
                     sum(c[1] == "Zero-shot" for c in cats.values()),
                     sum(c[1] == "Both wrong" for c in cats.values()),
                     sum(c[1] == "Both right" for c in cats.values())])
        # sanity: pooled F1 from rows equals the pooled number in metrics.json
        for d, r in ((zd, z), (md, m)):
            pooled = f1_score(y, [int(r[s]["pred"]) for s in sids], average="macro")
            mj = json.loads((Path(d) / "metrics.json").read_text())["macro_f1"]
            assert abs(pooled - mj) < 1e-3, (tab, d, pooled, mj)

        ws = wb.create_sheet(tab)
        cols = ["Subject #", "Fold", "True label"] + ([score_name] if score_name else []) + [
            "Zero-shot decision", "Many-shot decision", "Decisions differ?", "Who is right",
            "Zero-shot explanation", "Many-shot explanation", "Many-shot cited examples (Subject #, true label)",
            "Advisor notes"] + (["Full transcript (as given to the model)"] if a.transcripts else [])
        ws.append(cols)
        order = sorted(sids, key=lambda s: (cats[s][0], int(z[s]["label"]) * -1, amap[s]))
        for s in order:
            cited = "; ".join(f"Ex. {c.get('number')} → #{amap.get(str(c.get('subject_id')), '?')} "
                              f"({c.get('label')})" for c in (m[s].get("cited_examples") or []))
            row = [amap[s], m[s].get("fold", "test"), LAB[int(z[s]["label"])]]
            if score_name:
                row.append(z[s].get("score"))
            row += [LAB[int(z[s]["pred"])], LAB[int(m[s]["pred"])], "YES" if cats[s][0] == 0 else "",
                    cats[s][1], z[s].get("explanation") or "", m[s].get("explanation") or "", cited, ""] + ([text[s]] if a.transcripts else [])
            ws.append(row)
            if cats[s][0] == 0:
                for c in ws[ws.max_row]:
                    c.fill = DIFF
        widths = {"Zero-shot explanation": 70, "Many-shot explanation": 70,
                  "Many-shot cited examples (Subject #, true label)": 32, "Advisor notes": 30, "Who is right": 13}
        for i, name in enumerate(cols, 1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = widths.get(name, 12)
            ws.cell(1, i).font = HEAD
        for r in ws.iter_rows(min_row=2):
            for c in r:
                c.alignment = WRAP if c.column < len(cols) or not a.transcripts else Alignment(wrap_text=False, vertical="top")
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        print(tab, "subjects", len(sids), "differ", n_diff)
    for c in summ[1]:
        c.font = HEAD
    for i, w in enumerate([10, 36, 9, 12, 12, 10, 12, 12, 10, 10], 1):
        summ.column_dimensions[summ.cell(1, i).column_letter].width = w
    summ.append([])
    summ.append(["Notes"])
    for t in ["Same model (Qwen3.8-27B), same prompt (v3), greedy decoding; only the labelled examples in the "
              "prompt change. Zero-shot = no examples; many-shot = all training subjects of the fold (DAIC: 142).",
              "Macro-F1: DAIC on the official test set; other datasets = mean over the 5 LoRA folds.",
              "Rows: decisions differ first (yellow), then both wrong, then both right. Filter column "
              "'Decisions differ?' = YES for OZY-176.",
              "Subject # is anonymous per dataset; cited examples use the same numbers.",
              "Example numbers ('Ex. 12') are positions in that subject's prompt, so they differ between rows."]:
        summ.append([t])
    wb.save(out)
    mp = out.with_name(out.stem + "_subject_map.json")
    mp.write_text(json.dumps(anon_maps, indent=1))
    print("wrote", out, "and", mp.name)


if __name__ == "__main__":
    main()
