#!/usr/bin/env python3
"""Human-readable report of one nucleon-GPD run (decomposition -> RI/MOM -> Backus-Gilbert -> matching).

    python make_report.py runs/<run_id>/artifacts
    python make_report.py runs/<run_id>/artifacts --ai claude --model claude-opus-5-5
    python make_report.py runs/<run_id>/artifacts --compare-with ../reproduce/runs/<run_id>/artifacts

It only reads what the stages saved (summary.json, plateau_scan.json, bg_scan.json, plots, HDF5 results) and
writes <artifacts>/report/report.md and report.html (images embedded, opens in any browser).
With --ai, the model condenses the recorded rationales into short points and writes the conclusion; it is
given only the numbers listed in the report and is told not to add any.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import sys
from pathlib import Path

import numpy as np

TEXT = {
    "title": "Nucleon GPD analysis report", "overview": "Overview", "decisions": "Parameter choices",
    "parameter": "parameter", "value": "value", "chosen_by": "chosen by", "candidates": "candidates",
    "model": "model", "manifest": "manifest", "plateau": "1. Ratio and plateau window (gpd_decomposition)",
    "renorm": "2. RI/MOM renormalization (renormalization)",
    "bg": "3. Backus-Gilbert reconstruction (backus_gilbert)",
    "matching": "4. RI/MOM matching (matching)", "comparison": "5. Comparison with the published results",
    "other": "6. Comparison with another run", "conclusion": "Conclusion", "reason": "Rationale",
    "reason_ai": "Rationale (summarised by the model)", "reason_raw": "Rationale (as recorded)",
    "figures": "Figures", "window_table": "Quality of every candidate window (all significant components)",
    "zmax_table": "zmax scan (xc_bg and rho at the chosen values)",
    "grid_table": "xc_bg and rho (zmax at the chosen value)",
    "no_scan": "The parameters are fixed in the manifest; no candidate scan was made.",
    "pull_note": "pull = (this run - reference) / combined error; median and maximum over the compared range.",
}


# ----------------------------------------------------------------------------
# Reading the run
# ----------------------------------------------------------------------------
def _job(root: Path, stage: str) -> Path | None:
    found = sorted(root.glob(f"*_{stage}/*/summary.json"))
    return found[0].parent if found else None


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def load_run(root: Path) -> dict:
    run = {"root": root}
    for key, stage in (("dec", "gpd_decomposition"), ("ren", "renormalization"), ("bg", "backus_gilbert"),
                       ("mat", "matching")):
        directory = _job(root, stage)
        run[key] = None if directory is None else {"dir": directory, "summary": _json(directory / "summary.json")}
    if run["dec"]:
        run["dec"]["scan"] = _json(run["dec"]["dir"] / "plateau_scan.json")
    if run["bg"]:
        run["bg"]["scan"] = _json(run["bg"]["dir"] / "bg_scan.json")
    return run


def _fmt(value, digits=3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


# ----------------------------------------------------------------------------
# Facts (shared by the report and the model)
# ----------------------------------------------------------------------------
def facts(run: dict) -> dict:
    out: dict = {}
    if run["dec"]:
        s = run["dec"]["summary"]
        out["plateau"] = {
            "tau_cut": s["decisions"]["tau_cut"], "window": s["decisions"]["plateau_tau"],
            "chosen_by": s["decisions"]["tau_cut_source"],
            "recorded_rationale": s["decisions"].get("tau_cut_rationale"),
            "candidates": {cut: {"window": e["tau_window"],
                                 "chi2_dof_median": round(e["correlated_chi2_per_dof"]["median"], 3),
                                 "fraction_p_below_0.05": round(e["fraction_p_below_0.05"], 3),
                                 "shift_to_narrower_median_sigma":
                                     round(e["shift_to_next_narrower_window_in_sigma"]["median"], 3)
                                     if "shift_to_next_narrower_window_in_sigma" in e else None,
                                 "relative_error_median": round(e["relative_error"]["median"], 4)}
                           for cut, e in (run["dec"]["scan"] or {}).items()},
            "H_E_at_z0": s["diagnostics"].get("H_E_z0_real"),
            "bare_vs_reference": s["diagnostics"].get("reference_comparison"),
            "n_configurations": s["diagnostics"].get("n_configurations"),
            "n_samples": s["diagnostics"].get("n_samples"),
        }
    if run["ren"]:
        s = run["ren"]["summary"]
        out["renormalization"] = {"strategy": s["decisions"].get("strategy"),
                                  "conjugate": s["decisions"].get("conjugate"),
                                  "z_range": s["diagnostics"].get("z_range_lattice"),
                                  "z0": s["diagnostics"].get("z0_real")}
    if run["bg"]:
        s = run["bg"]["summary"]
        d = s["decisions"]
        out["backus_gilbert"] = {"zmax": d["zmax"], "xc_bg": d["xc_bg"], "rho": d["rho"], "chosen_by": d["source"],
                                 "recorded_rationale": d.get("rationale"),
                                 "quasi_vs_reference": s["diagnostics"].get("reference_comparison")}
        scan = run["bg"]["scan"]
        if scan:
            pick = [c for c in scan["candidates"] if c["xc_bg"] == d["xc_bg"] and c["rho"] == d["rho"]]
            out["backus_gilbert"]["zmax_scan"] = [
                {"zmax": c["zmax"], **scan["signal_at_zmax"].get(str(c["zmax"]), {}),
                 "shift_H_sigma": c.get("median_shift_from_zmax_minus_1_H_sigma"),
                 "sigma_H": c["median_sigma_H"], "width_0.6": c["resolution_width"].get("0.6")} for c in pick]
            same = [c for c in scan["candidates"] if c["zmax"] == d["zmax"]]
            out["backus_gilbert"]["xc_rho_grid"] = [
                {"xc_bg": c["xc_bg"], "rho": c["rho"], "sigma_H": c["median_sigma_H"], "sigma_E": c["median_sigma_E"],
                 "width_0.6": c["resolution_width"].get("0.6")} for c in same]
    if run["mat"]:
        s = run["mat"]["summary"]
        out["matching"] = {"inversion": s["decisions"].get("inversion"), "alpha_s": s["decisions"].get("alpha_s"),
                           "integrals": s["diagnostics"].get("integrals"),
                           "lightcone_vs_reference": s["diagnostics"].get("reference_comparison")}
    return out


# ----------------------------------------------------------------------------
# Optional model summary
# ----------------------------------------------------------------------------
SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "plateau": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "backus_gilbert": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "comparison": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "conclusion": {"type": "string"},
    },
    "required": ["plateau", "backus_gilbert", "comparison", "conclusion"],
    "additionalProperties": False,
}


def model_summary(fact_sheet: dict, backend) -> dict:
    from lamet_agent.llm import Message

    system = (
        "You write the summary sections of a lattice-QCD analysis report for physicists. Use only the facts in the "
        "user message; never add numbers, parameters or claims that are not there. Quote numbers exactly as given. "
        "Write in English. Keep technical names (tau_cut, zmax, xc_bg, rho, chi2/dof, H, E) unchanged."
    )
    user = (
        "Facts of one run (JSON):\n" + json.dumps(fact_sheet, ensure_ascii=True, default=str) + "\n\n"
        "Return: 'plateau' and 'backus_gilbert': at most 4 and 5 short bullet points explaining why the recorded "
        "values were chosen (from recorded_rationale and the candidate tables; if chosen_by is 'manifest', say the "
        "value was fixed and what the tables show about it); 'comparison': at most 4 bullet points on the agreement "
        "with the published reference at each stage (pull = deviation in combined errors); 'conclusion': at most "
        "120 words."
    )
    response = backend.complete(
        messages=[Message("system", system), Message("user", user)], tools=[], prompt_digest="gpd-report-summary",
        response_schema={"name": "gpd_report_summary", "schema": SUMMARY_SCHEMA},
    )
    if response.structured is None:
        raise RuntimeError("the model returned no structured summary")
    return dict(response.structured)


# ----------------------------------------------------------------------------
# Comparison with another run (e.g. the reproduction path)
# ----------------------------------------------------------------------------
def other_run_figures(run: dict, other: dict, out_dir: Path) -> list:
    import h5py
    from matplotlib.figure import Figure

    blocks = []
    rows = []
    for key, filename, label in (("bg", "quasi_gpd.hdf5", "quasi"), ("mat", "lightcone_gpd.hdf5", "light-cone")):
        if not (run[key] and other[key]):
            continue
        with h5py.File(run[key]["dir"] / filename) as a, h5py.File(other[key]["dir"] / filename) as b:
            for gpd in ("H", "E"):
                name = next((n for n in a if n.startswith(f"{gpd}_") and not n.startswith("quasi_")), None)
                if name is None or name not in b:
                    continue
                xa, xb, va, vb = a["x"][...], b["x"][...], a[name][...], b[name][...]
                figure = Figure(figsize=(7, 4.2))
                axis = figure.subplots()
                for x, v, color, tag in ((xa, va, "tab:blue", "this run"), (xb, vb, "tab:green", "other run")):
                    mean, err = v.mean(0), v.std(0)
                    axis.fill_between(x, mean - err, mean + err, color=color, alpha=0.3, lw=0)
                    axis.plot(x, mean, color=color, label=tag)
                axis.axhline(0, color="k", lw=0.5)
                axis.set_xlim(-1, 1)
                axis.set_xlabel("x")
                axis.set_title(f"{label} {name}: this run vs other run", fontsize=10)
                axis.legend(fontsize=8)
                figure.tight_layout()
                path = out_dir / f"other_{label}_{name}.png"
                figure.savefig(path, dpi=110)
                blocks.append(("img", path, f"{label} {name}"))
                for x0 in (0.1, 0.3, 0.5, 0.7):
                    ma, mb = np.interp(x0, xa, va.mean(0)), np.interp(x0, xb, vb.mean(0))
                    sa, sb = np.interp(x0, xa, va.std(0)), np.interp(x0, xb, vb.std(0))
                    rows.append([f"{label} {name}", x0, _fmt(float(ma)), _fmt(float(mb)),
                                 _fmt(float((ma - mb) / np.hypot(sa, sb)), 2)])
    if rows:
        blocks.insert(0, ("table", ["", "x", "this run", "other run", "(this - other)/sigma"], rows))
    return blocks


# ----------------------------------------------------------------------------
# Report blocks
# ----------------------------------------------------------------------------
def _pull_rows(table: dict | None) -> list:
    rows = []
    for key, value in (table or {}).items():
        if isinstance(value, dict) and "median_abs_pull" in value:
            rows.append([key, _fmt(value["median_abs_pull"]), _fmt(value["max_abs_pull"])])
    return rows


def _images(directory: Path, names: list[str]) -> list:
    return [("img", directory / name, name) for name in names if (directory / name).is_file()]


def build(run: dict, fact_sheet: dict, summary: dict | None, other_blocks: list) -> list:
    t = TEXT
    b: list = [("h1", t["title"])]
    p = fact_sheet.get("plateau", {})
    bg = fact_sheet.get("backus_gilbert", {})
    b += [("h2", t["overview"]),
          ("p", f"run: `{run['root']}`; N_conf = {p.get('n_configurations')}, bootstrap = {p.get('n_samples')}; "
                f"gpd_decomposition -> renormalization (RI/MOM) -> backus_gilbert -> matching (RI/MOM)")]
    source = lambda value: t["model"] if value == "model" else t["manifest"]  # noqa: E731
    rows = []
    if p:
        rows.append(["tau_cut", f"{p['tau_cut']} (tau = {p['window'][0]}..{p['window'][1]})", source(p["chosen_by"]),
                     ", ".join(p["candidates"]) or "-"])
    if bg:
        candidates = {"zmax": sorted({r["zmax"] for r in bg.get("zmax_scan", [])}),
                      "xc_bg": sorted({r["xc_bg"] for r in bg.get("xc_rho_grid", [])}),
                      "rho": sorted({r["rho"] for r in bg.get("xc_rho_grid", [])})}
        for key in ("zmax", "xc_bg", "rho"):
            rows.append([key, _fmt(bg[key], 4), source(bg["chosen_by"][key]),
                         ", ".join(_fmt(v, 4) for v in candidates[key]) or "-"])
    b += [("h2", t["decisions"]), ("table", [t["parameter"], t["value"], t["chosen_by"], t["candidates"]], rows)]

    def reason(key_summary: str, recorded: str | None) -> list:
        if summary and summary.get(key_summary):
            return [("h3", t["reason_ai"]), ("ul", summary[key_summary])]
        return [("h3", t["reason_raw"]), ("p", recorded)] if recorded else []

    if run["dec"]:
        d = run["dec"]["dir"]
        b += [("h2", t["plateau"])]
        if p["candidates"]:
            b += [("h3", t["window_table"]),
                  ("table", ["tau_cut", "tau", "chi2/dof (median)", "p<0.05", "shift to narrower (sigma)",
                             "rel. error"],
                   [[(f"**{cut}** <" if int(cut) == p["tau_cut"] else cut), f"{e['window'][0]}..{e['window'][1]}",
                     _fmt(e["chi2_dof_median"]), _fmt(e["fraction_p_below_0.05"]),
                     _fmt(e["shift_to_narrower_median_sigma"]), _fmt(e["relative_error_median"])]
                    for cut, e in p["candidates"].items()])]
        b += reason("plateau", p.get("recorded_rationale") if p.get("chosen_by") == "model" else None)
        b += [("h3", t["figures"])] + _images(
            d, ["plots/H.png", "plots/E.png", "plots/plateau/case1/u-d_z+_proj13_g0.png"])
    if run["ren"]:
        r = fact_sheet["renormalization"]
        b += [("h2", t["renorm"]),
              ("p", f"strategy = {r['strategy']}, conjugate = {r['conjugate']}, z/a = {r['z_range']}"),
              ("table", ["", "z = 0 (real)"], [[k, v] for k, v in (r["z0"] or {}).items()])]
        b += _images(run["ren"]["dir"], sorted(str(q.relative_to(run["ren"]["dir"]))
                                               for q in (run["ren"]["dir"] / "plots").glob("*.png")))
    if run["bg"]:
        d = run["bg"]["dir"]
        b += [("h2", t["bg"])]
        if bg.get("zmax_scan"):
            b += [("h3", t["zmax_table"]),
                  ("table", ["zmax", "z (fm)", "|H|/sigma at zmax", "|E|/sigma at zmax", "shift_H (sigma)",
                             "sigma_H (median)", "width (x=0.6)"],
                   [[(f"**{r['zmax']}** <" if r["zmax"] == bg["zmax"] else r["zmax"]), _fmt(r.get("z_fm")),
                     _fmt(r.get("H_abs_over_sigma")), _fmt(r.get("E_abs_over_sigma")), _fmt(r.get("shift_H_sigma")),
                     _fmt(r["sigma_H"]), _fmt(r["width_0.6"])] for r in bg["zmax_scan"]]),
                  ("h3", t["grid_table"]),
                  ("table", ["xc_bg", "rho", "sigma_H", "sigma_E", "width (x=0.6)"],
                   [[(f"**{_fmt(r['xc_bg'], 4)}**" if r["xc_bg"] == bg["xc_bg"] else _fmt(r["xc_bg"], 4)),
                     (f"**{_fmt(r['rho'], 4)}**" if r["rho"] == bg["rho"] else _fmt(r["rho"], 4)),
                     _fmt(r["sigma_H"]), _fmt(r["sigma_E"]), _fmt(r["width_0.6"])] for r in bg["xc_rho_grid"]])]
        else:
            b += [("p", t["no_scan"])]
        b += reason("backus_gilbert", bg.get("recorded_rationale") if "model" in bg["chosen_by"].values() else None)
        b += [("h3", t["figures"])] + _images(d, ["plots/H_x.png", "plots/E_x.png"])
    if run["mat"]:
        m = fact_sheet["matching"]
        b += [("h2", t["matching"]),
              ("p", f"inversion = {m['inversion']}, alpha_s = {m['alpha_s']}"),
              ("table", ["", "integral quasi", "integral light-cone"],
               [[k, v.get("integral_quasi"), v.get("integral_lightcone")] for k, v in (m["integrals"] or {}).items()])]
        b += _images(run["mat"]["dir"], ["plots/H_u-d_matched.png", "plots/E_u-d_matched.png"])
    b += [("h2", t["comparison"]), ("p", t["pull_note"])]
    for title, table, directory, plots in (
        ("bare H, E (z)", p.get("bare_vs_reference"), run["dec"] and run["dec"]["dir"], []),
        ("quasi-GPD (x)", bg.get("quasi_vs_reference"), run["bg"] and run["bg"]["dir"],
         ["plots/H_x_compare.png", "plots/E_x_compare.png"]),
        ("light-cone GPD (x)", fact_sheet.get("matching", {}).get("lightcone_vs_reference"),
         run["mat"] and run["mat"]["dir"], ["plots/H_lightcone_compare.png", "plots/E_lightcone_compare.png"]),
    ):
        rows = _pull_rows(table)
        if rows:
            b += [("h3", title), ("table", ["", "median |pull|", "max |pull|"], rows)]
            if directory:
                b += _images(directory, plots)
    if summary and summary.get("comparison"):
        b += [("ul", summary["comparison"])]
    if other_blocks:
        b += [("h2", t["other"])] + other_blocks
    if summary and summary.get("conclusion"):
        b += [("h2", t["conclusion"]), ("p", summary["conclusion"])]
    return b


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def to_markdown(blocks: list, base: Path) -> str:
    out = []
    for block in blocks:
        kind = block[0]
        if kind in ("h1", "h2", "h3"):
            out.append("#" * int(kind[1]) + " " + block[1])
        elif kind == "p":
            out.append(str(block[1]))
        elif kind == "ul":
            out.append("\n".join(f"- {item}" for item in block[1]))
        elif kind == "table":
            head, rows = block[1], block[2]
            cell = lambda c: str(c).replace("|", "\\|")  # noqa: E731
            out.append("\n".join(["| " + " | ".join(cell(h) for h in head) + " |", "|" + "---|" * len(head)]
                                  + ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]))
        elif kind == "img":
            rel = Path(os.path.relpath(block[1], base.parent))
            out.append(f"![{block[2]}]({rel.as_posix()})")
        out.append("")
    return "\n".join(out)


def to_html(blocks: list, title: str) -> str:
    def inline(text: str) -> str:
        text = html.escape(str(text))
        parts = text.split("**")
        text = "".join(f"<b>{part}</b>" if i % 2 else part for i, part in enumerate(parts))
        parts = text.split("`")
        return "".join(f"<code>{part}</code>" if i % 2 else part for i, part in enumerate(parts))

    out = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>"
           "body{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:980px;margin:2em auto;padding:0 1em;"
           "line-height:1.5;color:#222}table{border-collapse:collapse;margin:.6em 0}td,th{border:1px solid #ccc;"
           "padding:4px 9px;text-align:left}th{background:#f2f2f2}img{max-width:100%;margin:.4em 0}"
           "h2{border-bottom:1px solid #ddd;padding-bottom:.2em;margin-top:1.6em}figure{margin:.5em 0}"
           "figcaption{color:#666;font-size:.85em}</style></head><body>"]
    for block in blocks:
        kind = block[0]
        if kind in ("h1", "h2", "h3"):
            out.append(f"<{kind}>{inline(block[1])}</{kind}>")
        elif kind == "p":
            out.append(f"<p>{inline(block[1])}</p>")
        elif kind == "ul":
            out.append("<ul>" + "".join(f"<li>{inline(item)}</li>" for item in block[1]) + "</ul>")
        elif kind == "table":
            out.append("<table><tr>" + "".join(f"<th>{inline(h)}</th>" for h in block[1]) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>" for row in block[2])
                       + "</table>")
        elif kind == "img":
            data = base64.b64encode(Path(block[1]).read_bytes()).decode("ascii")
            out.append(f"<figure><img src='data:image/png;base64,{data}'><figcaption>{inline(block[2])}</figcaption>"
                       "</figure>")
    out.append("</body></html>")
    return "\n".join(out)


def main(argv: list[str] | None = None, backend=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("artifacts", type=Path, help="runs/<run_id>/artifacts of the run to report")
    parser.add_argument("--ai", metavar="PROVIDER", help="let a model condense the rationales, e.g. claude")
    parser.add_argument("--model", help="model of the provider, e.g. claude-opus-5-5")
    parser.add_argument("--compare-with", type=Path, help="artifacts directory of a second run to overlay")
    args = parser.parse_args(argv)

    root = args.artifacts.resolve()
    run = load_run(root)
    if not any(run[key] for key in ("dec", "ren", "bg", "mat")):
        print(f"no stage results under {root}")
        return 1
    out_dir = root / "report"
    out_dir.mkdir(exist_ok=True)
    fact_sheet = facts(run)
    summary = None
    if args.ai or backend is not None:
        if backend is None:
            from lamet_agent.llm import create_backend

            backend = create_backend(args.ai, args.model)
        summary = model_summary(fact_sheet, backend)
        (out_dir / "model_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=True),
                                                    encoding="utf-8")
    other_blocks = []
    if args.compare_with:
        other_blocks = other_run_figures(run, load_run(args.compare_with.resolve()), out_dir)
    blocks = build(run, fact_sheet, summary, other_blocks)
    (out_dir / "report.md").write_text(to_markdown(blocks, out_dir / "report.md"), encoding="utf-8")
    (out_dir / "report.html").write_text(to_html(blocks, TEXT["title"]), encoding="utf-8")
    (out_dir / "facts.json").write_text(json.dumps(fact_sheet, indent=1, ensure_ascii=True, default=str),
                                        encoding="utf-8")
    print(f"report: {out_dir / 'report.html'}\n        {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
