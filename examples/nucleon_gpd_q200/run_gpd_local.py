#!/usr/bin/env python3
"""Local test helper: run the GPD manifest without any LLM provider.

Every value the model would otherwise choose must be fixed, either in the
manifest or on the command line: tau_cut (gpd_decomposition) and zmax, xc_bg,
rho (backus_gilbert).

    python run_gpd_local.py examples/nucleon_gpd_q200_manifest.json --tau-cut 3 --zmax 10 --xc-bg 3 --rho 0.001
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lamet_agent.agent import create_session
from lamet_agent.manifest import load_manifest


class _NoModel:
    identity = "local:no-model"

    def complete(self, **_kwargs):
        raise RuntimeError(
            "A job asks the model for a parameter. Pass --tau-cut (and --zmax --xc-bg --rho for "
            "backus_gilbert) here, or use 'lamet-agent run MANIFEST --provider ...' to let the model choose."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--tau-cut", type=int, help="override tau_cut of every gpd_decomposition job")
    parser.add_argument("--zmax", type=int, help="override zmax of every backus_gilbert job")
    parser.add_argument("--xc-bg", type=float, help="override xc_bg of every backus_gilbert job")
    parser.add_argument("--rho", type=float, help="override rho of every backus_gilbert job")
    args = parser.parse_args()

    path = args.manifest.resolve()
    overrides = {
        "gpd_decomposition": {"tau_cut": args.tau_cut},
        "backus_gilbert": {"zmax": args.zmax, "xc_bg": args.xc_bg, "rho": args.rho},
    }
    if any(value is not None for stage in overrides.values() for value in stage.values()):
        document = json.loads(path.read_text(encoding="utf-8"))
        for stage, values in overrides.items():
            for job in document["stages"].get(stage, {}).get("jobs", []):
                job.update({key: value for key, value in values.items() if value is not None})
        # Keep the copy beside the original so relative paths keep their meaning.
        path = path.with_name(f"{path.stem}.local.json")
        path.write_text(json.dumps(document, indent=2), encoding="utf-8")

    manifest = load_manifest(path)
    result = create_session(_NoModel(), progress_mode="job").run_manifest(manifest)
    for job_id, summary in result["summaries"].items():
        print(f"\n[{job_id}] decisions: {json.dumps(summary['decisions'], ensure_ascii=False)}")
        if "H_E_z0_real" in summary["diagnostics"]:
            print(f"[{job_id}] H, E at z=0 (real): {summary['diagnostics']['H_E_z0_real']}")
    artifacts = Path(manifest.document["metadata"]["artifacts_directory"])
    print(f"\nartifacts: {artifacts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
