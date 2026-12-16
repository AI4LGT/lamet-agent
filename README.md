# lamet-agent

<p align="right">
  <a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/lamet-agent-demo.gif" alt="lamet-agent demo" width="800" />
</p>

`lamet-agent` is a Python-first framework for reproducible **La**rge **M**omentum **E**ffective **T**heory (LaMET) and lattice QCD
analysis workflows.

## Quick Start

Requires a logged-in Codex CLI on this machine. Codex does not use
`--api-key-file`.

```bash
git clone https://github.com/AI4LGT/lamet-agent.git && cd lamet-agent
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install --upgrade pip && python3 -m pip install -e ".[codex]"
wget --user=download --password=protonpdf -r -np -nH --no-check-certificate \
  https://149.28.115.134:43999/data_pion_pdf_cg.zip && unzip data_pion_pdf_cg.zip
lamet-agent run examples/pion_pdf_cg_manifest.json \
  --provider codex --model gpt-5.6-luna
```

To compare the run against the reference result:

```bash
cd runs/pion_pdf_cg/ && wget --user=download --password=protonpdf -r -np -nH --no-check-certificate \
  https://149.28.115.134:43999/plot_pion_pdf_compare.py && python plot_pion_pdf_compare.py
```

The archive unpacks to `data_pion_pdf_cg/` at the repository root.
The same files can be downloaded in a browser at
[https://149.28.115.134:43999](https://149.28.115.134:43999)
with user `download` and password `protonpdf`.
The server has no trusted certificate: `wget` uses
`--no-check-certificate`, and a browser must trust the self-signed
certificate.

Alternatively with `uv`:

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[codex]"
```

### Other providers

API providers (`openai`, `anthropic`, `google`, `xai`, `deepseek`, or a custom
HTTP(S) OpenAI-compatible URL) need `python3 -m pip install -e .` (no `[codex]`
extra) and a key via `--api-key-file` or the provider's environment variable.
See [Providers and models](#providers-and-models) for details.

```bash
lamet-agent run examples/pion_pdf_cg_manifest.json \
  --provider openai --model gpt-5.6-luna \
  --api-key-file api.key
```

### Example manifests

| Manifest or recipe                          | Workflow                                                       | Data reference                                                                        |
| -------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| `examples/pion_pdf_cg_manifest.json`         | Coulomb-gauge pion PDF, least-squares correlator analysis.     | [data_pion_pdf_cg.zip](https://download:protonpdf@149.28.115.134:43999/data_pion_pdf_cg.zip)[^1]         |
| `examples/pion_pdf_cg_lanczos_manifest.json` | Coulomb-gauge pion PDF with nested-bootstrap Lanczos analysis. | [data_pion_pdf_cg.zip](https://download:protonpdf@149.28.115.134:43999/data_pion_pdf_cg_lanczos.zip)[^1] |
| `examples/pion_pdf_gi_manifest.json`         | Gauge-invariant pion PDF.                                      | [data_pion_pdf_gi.zip](https://download:protonpdf@149.28.115.134:43999/data_pion_pdf_gi.zip)[^1]         |
| `examples/pion_da_gi_manifest.json`          | Gauge-invariant pion DA with systematic variants.              | [data_pion_da_gi.zip](https://download:protonpdf@149.28.115.134:43999/data_pion_da_gi.zip)[^2]           |
| `examples/kaon_da_gi_manifest.json`          | Gauge-invariant kaon DA with systematic variants.              | [data_kaon_da_gi.zip](https://download:protonpdf@149.28.115.134:43999/data_kaon_da_gi.zip)[^2]           |
| `examples/c32p23_native_p4_p1_2_b1.json`     | C32P23 bootstrap TMDWF through correlator, renormalization, and Fourier stages. | External C32P23 data; see `notes/cs_kernel_gi.md`. |
| `examples/cs_kernel.json`                    | C32P23 GI CSK recipe using the native pipeline and pairwise soft analysis. | External C32P23 bootstrap HDF5. |

Other example archives are on the same host; pick the zip that matches the
`data_*` directory used by that manifest (`data_pion_pdf_cg`,
`data_pion_pdf_gi`, `data_pion_da_gi`, `data_kaon_da_gi`).

[^1]: Xiang Gao, Wei-Yang Liu, and Yong Zhao, [*Parton Distributions from Boosted Fields in the Coulomb Gauge*](https://arxiv.org/pdf/2306.14960), arXiv:2306.14960.
[^2]: Jun Hua et al., [*Pion and Kaon Distribution Amplitudes from Lattice QCD*](https://arxiv.org/pdf/2201.09173), arXiv:2201.09173.

## Command Line

`lamet-agent` and `python -m lamet_agent` expose the same interface:

```text
lamet-agent {validate,plan,run} ...
```

### Validate

```bash
lamet-agent validate MANIFEST
```

Validate reads JSON5 or YAML manifests and performs no LLM communication. It checks the
manifest envelope, stage contracts, systematics declarations, job DAG, paths,
correlator descriptors, and kernel parameters.

### Plan

```bash
lamet-agent plan MANIFEST \
  --provider PROVIDER \
  [--model MODEL] \
  [--api-key-file FILE] \
  [--output FILE | --in-place]
```

Plan completes an incomplete manifest through an interactive LLM conversation.
It validates proposed changes and presents a final natural-language summary for
explicit user confirmation.

Options:

- `--provider`: registered provider name or an HTTP(S) OpenAI-compatible URL;
- `--model`: model ID; prompts for selection when omitted or unavailable;
- `--api-key-file`: text file containing only the API key;
- `--output`: output path;
- `--in-place`: overwrite the source after explicit acceptance.

`--output` and `--in-place` are mutually exclusive. A planned output must remain
beside its source manifest so relative input paths preserve their meaning.
If neither option is set, Plan first asks for an output filename, resolved relative
to the source manifest's directory. The terminal displays that directory as a fixed
prefix relative to the current working directory. Only the filename is editable,
prefilled with `<manifest>.planned.json` or the source's `.yaml` or `.yml` equivalent;
edit it or press Enter to accept. Clear the input to save in place; in plain-text
mode, empty input also selects in-place. Any output pointing to the source file
requires a separate overwrite confirmation (default No), including `--in-place`.
Saving still requires final acceptance.

Terminal controls include `/show`, `/issues`, `/undo`, `/edit`, `/save`,
`/help`, and `/quit`. `Enter` submits, `Shift+Enter` inserts a newline, and
`Ctrl+C` cancels.

Standalone Plan writes the accepted manifest and exits without running analysis
stages.
Plan does not save LLM transcripts by default. Pass `--plan-log-dir DIRECTORY`
to `plan` or `run` to enable them. The directory is resolved relative to the CLI
working directory; each Plan session gets a manifest-name and timestamp subdirectory.
The UI prints a relative path to the transcript. It records requests, responses,
rejected replies, failure reasons, and durations without overwriting earlier sessions.

### Run

```bash
lamet-agent run MANIFEST \
  --provider PROVIDER \
  [--model MODEL] \
  [--api-key-file FILE] \
  [--progress {auto,stage,job,none}]
```

Run validates before executing numerical stages. If validation fails, it enters
Plan with the selected provider. After the user accepts a valid repaired
manifest, numerical execution continues automatically.

The default progress mode is `auto`:

- `auto`: stage-level job progress when systematics are declared; otherwise
  progress is owned by each numerical job;
- `stage`: one job counter for each stage;
- `job`: stage-specific numerical progress;
- `none`: disable progress bars.

### Providers and models

#### Codex CLI

The `codex` provider uses the optional `openai-codex>=0.147` package and the cached
Codex login on the current machine. It does not use an API key. `--model` is
optional; available models are discovered from the Codex app server.

#### OpenAI-compatible APIs

The registered API providers are `openai`, `anthropic`, `google`, `xai`, and
`deepseek`. Each reads its API key from `--api-key-file` or the corresponding
environment variable:

| Provider  | Environment variable |
| --------- | -------------------- |
| OpenAI    | `OPENAI_API_KEY`     |
| Anthropic | `ANTHROPIC_API_KEY`  |
| Google    | `GOOGLE_API_KEY`     |
| xAI       | `XAI_API_KEY`        |
| DeepSeek  | `DEEPSEEK_API_KEY`   |

All providers discover their available models before selection: API providers use
`/models`, Codex uses app-server `model/list`, and Claude Code uses the SDK server
initialization catalog (including aliases and resolved model IDs). Omit `--model`
or supply an unavailable ID to choose a model by number or name in the shared UI.
No model is selected automatically, even when only one is available. Library
callers can pass a `select_model` callback to `create_backend`; without one,
missing or unavailable models raise an error listing the available choices.
HTTP(S) OpenAI-compatible base URLs can also be passed directly as the provider.

## Core Idea

The manifest contains run metadata and an ordered mapping of stage job lists.
Job ids form a DAG: correlator jobs select raw records, and later jobs consume
earlier outputs through role-named inputs such as `target`, `denominator`,
`input`, and `quasi`.

Expected agent behavior:

- Validate the complete authored workflow before numerical execution.
- Run numerical stages deterministically once their parameters are known.
- Consult the LLM only when a workflow needs fit or range recommendations.
- Write intermediate NetCDF data, diagnostics, plots, and stage reports so the
  complete analysis path remains inspectable.
- Base the final Review on numerical evidence, consistency checks, and selected
  literature.

Implemented stage families, normally authored in this order, are:

1. `correlator_analysis`
2. `renormalization`
3. `fourier_transform`
4. `soft_analysis` (TMD)
5. `matching`
6. `extrapolation`
7. `review`

A partial workflow may omit unneeded stages. The order of keys under `stages`
is the execution order; there is no separate `metadata.stages` list.

Matching uses `matching` for its Python package, manifest and systematics keys,
and new artifact directories. Existing manifests must rename
`perturbative_matching` to `matching`; the old identifier is no longer supported.

Soft Analysis extracts the Collins–Soper kernel and intrinsic soft function from
quasi-TMD wave functions and four-quark form factors. TMD matching consumes
both soft outputs alongside a quasi-TMDWF or quasi-TMDPDF. The mixed TMD
workflow uses `target_observable: "tmd"` and job-specific observables.
An empty `soft_analysis.jobs` remains valid and produces no artifacts.

`examples/pion_tmd_cg_manifest.json` provides the full raw-correlator-to-matching
chain and final Review using `data_pion_tmd_cg`, with **516 numerical jobs**,
NLL coefficients and statistical errors. All three PDF momenta explicitly use
Fourier `projection="real_even"`: only `Re(h) cos(x P z)` contributes, giving
the same valence sector at P3/P4/P5. This matches the packet's transverse PDF
curves, paper exports, and real-even quasi/matched x-space reference files.
Reference preparation uses the original analysis repository inputs and validates
both centers and uncertainties against all 153 saved transverse points.
The example's explicit soft settings
select the reference's uncorrected-ratio CS evolution, source-WF Sudakov momentum,
40 shoulder-fit points, 100 central interpolation points, and
`reference_cs_diagonal` endpoint-fit metric. That metric changes fit weights;
propagated errors still use the original correlated jackknife replicas.
The NLL example explicitly selects `infrared_policy="reference_quad"` to diagnose
the historical integral. Pole-crossing quadrature returns are flagged and do not
establish controlled infrared accuracy. An explicit `freeze` scale-floor policy
is available as an alternative; strict `error` remains the default.
Its explicit Gaussian priors use the [shared prior interface](docs/fit-priors.md)
and are reused for every jackknife fit. Historical WF time windows corresponding
to the packet's saved intermediate results are authored per longitudinal separation. Independent configuration groups
use block jackknife propagation while shared factors retain their correlations.
The fixed-order NLO raw-data validation completed all 516 numerical jobs and scientific Review,
including a separate review pinned to the supplied v5 paper. Low-Q FF fits,
soft momentum dependence and large-distance uncertainties remain documented limitations.
The earlier bootstrap domain failure is retained as historical validation evidence.
See [TMD analysis](notes/tmd-analysis.md) for normalization, sampling lineage,
off-axis geometry, numerical domains, and stage-by-stage debugging, and
[reference comparison](docs/tmd-reference-comparison.md) for stage-by-stage
comparisons with the saved `data_pion_tmd_cg` results and the stated NLL limitations.

Architecture, file ownership, and contributor workflows are documented in
[`DEVELOPMENT.md`](DEVELOPMENT.md).

Unpolarized nonsinglet RGR matches independently at mu0=2*kappa*abs(x)*Pz
and evolves coupled quark and antiquark components to the requested scale.
Set `resummation: "rgr"` with `order: "nlo"` for GI/CG gamma-t or gamma-z
(GI hybrid/ratio; CG hybrid/ratio/MSbar), or `order: "nnlo"` for GI gamma-t
hybrid. Upstream `source_component` may be `re`, `im`, or `both`.
These are flavor differences such as u-d and ubar-dbar; singlet/gluon mixing
and total flavor-summed valence evolution are not included.

For GI gamma-t hybrid matching, set `resummation: "rgr_lrr"` with either
`order: "nlo"` or `order: "nnlo"` to combine RGR and LRR. Matching remains
independent at each intrinsic scale. The additional `eps_m` control defaults
to 0.005 GeV. This selector does not refit upstream mass renormalization;
use a consistent renormalization prescription for a physical LRR analysis.

The signed convention is f(-x)=-antiquark(x). Input x must be uniform,
increasing, nonzero and cover [-1,1]. Output x may be nonuniform within [-1,1].
`kernel_parameters` accepts `kappa`, `mu_min_gev`, `evolution_points` (default
100), `evolution_steps` (40), and `y_max` (100); NNLO also accepts
`quadrature_order` (64). Rows below the cutoff are zero on both sides;
active points below 1/evolution_points are rejected. Splitting functions use
nf=3 with the supplied package's prescription and the existing running-coupling
threshold policy. Check numerical convergence for a production analysis.
Legacy suffixed RGR kernels remain available directly. See each kernel's
companion Markdown for its formula and numerical prescription.

### Sudakov kernel for the intrinsic soft function

The standalone `lamet_agent.kernels.tmd.coefficients.form_factor_kernel`
evaluates the multiplicative coefficient `H_F(x1, x2)` with `order="nlo"`,
the paper's tree-boundary `order="nll"`, or `order="nnll"` with a one-loop
matching boundary (Collins–Rogers, arXiv:1705.07167). It supports NumPy
broadcasting; use `x[:, None]` and `y[None, :]` for a two-dimensional grid.
See the [formulas and usage example](lamet_agent/kernels/tmd/sudakov.md),
including the explicit NLL/NNLL infrared-scale options. Soft Analysis uses the
same form-factor coefficient in its intrinsic-soft integral.

The standalone API also accepts `order="nnnll"` for H_F, with four-loop cusp,
three-loop noncusp, numerical four-loop running, and a two-loop matching boundary.
The subleading evolution and the two-amplitude product are consistently expanded
through NNLO in RG counting.
See [the NNNLL formula and example](lamet_agent/kernels/tmd/cg_nnnll.md).
This selector does not upgrade the separate TMD hard factors or pipeline order controls.

### Fourier tail-fit minimum distance

Fourier tail fits use an effective `zmin_fm >= 0.5` fm by default. For GPD
tail fits, `gpd_min_zmin_fm` sets the lower bound in fm explicitly. It has
no effect on Backus–Gilbert reconstruction, which uses measured points through `zmax`.
The check applies after `tail_window_step_offset` shifts the lower boundary
by measured physical z-grid intervals, including for systematic variants.
Initial and retry recommendations use measured grid points satisfying this
shifted bound. Equality is allowed; invalid authored ranges raise an error.
Each model/order must also have more measured real-valued observations than
fit parameters: `N_z > N_parameters` for one fitted component, or
`2*N_z > N_parameters` for a joint real/imaginary fit, with at least two
positive-z points. This is checked in the range scan, the later model scan,
and direct tail-fit calls. Reflected points, replicas, and priors add no
observations. Diagnostics report `n_observations`, `n_parameters`, and their
difference `data_dof`, separately from the fitter's Bayesian `dof`.
The tail mass gap `Lambda + Lambda0_gev` has a default Gaussian prior
`0.5 +/- 0.3 GeV` and a hard positive domain (`> 0 GeV`). The width is in
physical GeV, and the mass-gap prior remains fixed during posterior-prior
refinement. See [Fourier priors](docs/fit-priors.md#fourier-tails) for the
residual-parameter convention and Python overrides.
The bound concerns |z| in the fitted tail; measured short-distance data remain
in the Fourier transform. The current `strategy="tmd"` direct/tapered TMDWF
and TMDPDF transforms do not fit a tail and therefore have no `zmin_fm` cut.

The positive mass-gap prior damps the oscillation envelope; it does not remove
physical phases or require a monotonic matrix element. Monotonic-range search
is no longer part of the tail-range policy. Fourier fits require an explicit
`sample_error_mode` consistent with the manifest. The pion PDF manifests
`pion_pdf_gi_manifest.json`, `pion_pdf_cg_manifest.json`, and
`pion_pdf_cg_3to3_manifest.json` use `variance`; the Lanczos manifest
`pion_pdf_cg_lanczos_manifest.json` uses `covariance`. See the
[DA/PDF/GPD/TMD test reports](docs/fourier-tail-test-reports.md)
for numerical checks and the current TMD limitations.

## Intermediate Data (NetCDF)

Stage-to-stage numerical artifacts are stored as NetCDF files. Every array has:

- a leading `resample` dimension;
- a sampling mode: `raw`, `jackknife`, `bootstrap`, or `gvar`;
- physical dimensions and coordinates such as `t`, `tsep`, `tau`, `z`, `x`,
  `a`, or momentum;
- ensemble and stage provenance stored as attributes.

A job may also use an external `{ "file": ".../output.nc" }` artifact as its
input.

Typical per-job files are:

| File                | Purpose                                               |
| ------------------- | ----------------------------------------------------- |
| `output.nc`         | Primary sample-bearing numerical result.              |
| `summary.json`      | Decisions, diagnostics, and declared artifacts.       |
| `llm_transcript.md` | Recorded LLM requests and responses, when applicable. |
| `diagnostics/*`     | Candidate tables and numerical diagnostics.           |
| `plots/*`           | PDF/SVG result and fit-quality figures.               |

Matching plots split lines and uncertainty bands at detected grid gaps. Matching
reports give partial quasi and light-cone integrals over the same supported
intervals shared by the input and output grids, excluding gaps in either grid
and coverage outside their intersection rather than extrapolating.
A gap is a spacing greater than twice the median spacing on a grid with at least
four points. Values are interpolated at interval boundaries; isolated points
contribute zero area. With no common interval of positive width, integral
diagnostics are unavailable. These diagnostics are not full-support sum rules.

Stage directories also receive an aggregate `report.md`; job directories do not
write report files. Review writes its final `review.md`, `review_bundle.json`,
and consistency/literature evidence.

### Inspect or read without lamet-agent

NetCDF is self-describing and can be inspected with `ncdump`, Panoply, or
xarray:

```python
import xarray as xr

array = xr.load_dataarray("output.nc", auto_complex=True)
print(array.dims)
print(array.coords)
print(array.attrs)
```

The first dimension is always `resample`; the remaining dimensions describe the
physical layout documented by the corresponding stage report.

## Manifest Example

Manifests, analysis recipes, correlator descriptors and custom literature catalogs
are read as YAML first, with JSON5 as a fallback regardless of filename.
JSON5 supports `//` and `/* … */` comments and trailing commas.
The built-in literature catalog and its maintenance scripts use standard JSON.
Plan sends the complete manifest to the model as compact YAML, using anchors
and aliases for repeated settings and validation rules.

Plan uses the output filename for editing and saving. For example,
`--output pion.planned.yaml` writes YAML even when the input is JSON.
Both `.yaml` and `.yml` select YAML. Other output filenames produce JSON.
Saving rewrites the values and drops
comments. YAML anchors can share settings between jobs, as in this fragment.
Quote numeric keys such as `"0"` and date-like strings to keep them as text.

```yaml
jobs:
  - id: ca_p0
    pt2_windows: &windows [{tmin: 4, tmax: 12}]
  - id: ca_p5
    pt2_windows: *windows
```

The following example shows the full manifest structure in JSON.

```json
{
  "metadata": {
    "run_id": "pion_pdf_cg",
    "root_directory": "..",
    "artifacts_directory": "runs/pion_pdf_cg/artifacts",
    "random_seed": 1984,
    "workers": 4,
    "target_observable": "pdf",
    "parton": "quark",
    "resample_mode": "jackknife",
    "bin_size": 1,
    "sample_error_mode": "covariance"
  },
  "stages": {
    "correlator_analysis": {
      "defaults": {},
      "jobs": [
        {
          "id": "ca_p5",
          "inputs": {
            "correlators": [
              {"json": "examples/pion_pdf_cg_correlators.json", "id": "p5_2pt"},
              {"json": "examples/pion_pdf_cg_correlators.json", "id": "p5_3pt"}
            ]
          }
        }
      ]
    }
  },
  "systematics": {}
}
```

The three top-level objects are:

- `metadata`: run-wide paths, target identity, resampling, errors, seed, and
  worker count;
- `stages`: the ordered stage/job graph;
- `systematics`: optional stage-owned variant declarations.

Each stage contains shared `defaults` and an ordered `jobs` list. A job contains
its global `id`, role-named `inputs`, and parameter overrides directly on the
job. Stage defaults fill omitted job fields; explicit job values remain
authoritative.

Input values may be:

- an earlier job id;
- `{ "file": "path/to/output.nc" }`;
- `{ "json": "descriptor.json", "id": "correlator_record" }`;
- a numeric constant where the receiving contract permits one;
- an ordered list where the receiving role permits multiple sources.

For correlator inputs that use a descriptor record, see
[Standard Correlator HDF5 Format](#standard-correlator-hdf5-format) for the
input-file conventions.

Correlator, self-renormalization, and extrapolation fits accept partial named
Gaussian overrides as gvar strings, for example `"priors": {"E0": "0.3(0.1)"}`.
Missing parameters keep their defaults and unused names are ignored. See
[Configurable fit priors](docs/fit-priors.md) for stage-specific names and units,
replica-prior choices, and fully authored two-point fit examples.

Unknown fields, invalid choices, broken input roles, duplicate ids, forward job
references, missing paths, and cross-parameter inconsistencies are rejected.

Run-wide metadata fields include:

- required: `run_id`, `root_directory`, `artifacts_directory`, `random_seed`,
  `workers`, `target_observable`, `resample_mode`, `sample_error_mode`, and
  `bin_size`;
- `parton`, currently `quark`, with that value as its default;
- `samples`, required only for bootstrap mode;
- `parameter_recommendation_retries`, defaulting to one extra attempt per job.

`target_observable` accepts `pdf`, `da`, `gpd`, and `tmd`. `sample_error_mode` accepts
`covariance`, `variance`, and bootstrap-only `one_sigma`.

Systematic variants are currently supported for Fourier, matching, and
extrapolation. They are expanded into concrete jobs before execution and saved
in `resolved_manifest.json`.

## Standard Correlator HDF5 Format

Correlator jobs select a record by ID. The `json` field holds the descriptor path
for both YAML and JSON5.

```json
{"json": "examples/pion_pdf_cg_correlators.json", "id": "p5_3pt"}
```

### Descriptor example

This complete example defines one two-point correlator:

```json
{
  "correlators": [
    {
      "id": "p5_2pt",
      "ensemble": {"series": "HISQ", "id": "HISQa060_X", "a_s": 0.06,
                   "a_t": 0.06, "L_s": 48, "L_t": 64, "m_pi": 0.3},
      "count": 109,
      "format": "hdf5",
      "path": "correlators/pion_2pt.h5",
      "dataset": "g5/g5/PX5PY0PZ0",
      "dataset_dims": ["t", "configuration"],
      "dims": ["configuration", "t"],
      "coords": {"t": [0, 1, 2, 3]},
      "selectors": {"source_operator": "g5", "sink_operator": "g5",
                    "momentum": "PX5PY0PZ0", "gfix": "CG"},
      "correlator_type": "two_point",
      "hadron": {"name": "pion"},
      "source_momentum": [5, 0, 0],
      "sink_momentum": [5, 0, 0],
      "current": null,
      "source_sink_separation": null
    }
  ]
}
```

`path` locates the HDF5 file relative to the descriptor file; `dataset` locates
the array inside it:

```text
pion_2pt.h5
└── g5
    └── g5
        └── PX5PY0PZ0     dataset, shape (4, 109)
```

The leaf axes are `(t, configuration)`, as declared by `dataset_dims`.

### Dataset paths and dimensions

`dims` begins with `configuration`, while `coords` supplies every other axis.
`dataset_dims` gives the axis order stored in each HDF5 leaf. A `dataset`
template can place coordinate values in the HDF5 path:

```json
{
  "dataset": "g5/g5/gT_nonlocal/PX5PY0PZ0/tsep{tsep}/bT0/bz{z}",
  "dataset_dims": ["tau", "configuration"],
  "dims": ["configuration", "tsep", "tau", "z"],
  "coords": {"tsep": [8, 10, 12], "tau": [0, 1, 2, 3], "z": [0, 1, 2]}
}
```

This expands `tsep` and `z` into separate leaves:

```text
pion_3pt.h5
└── g5/g5/gT_nonlocal/PX5PY0PZ0
    ├── tsep8/bT0/{bz0,bz1,bz2}
    ├── tsep10/bT0/{bz0,bz1,bz2}
    └── tsep12/bT0/{bz0,bz1,bz2}
```

Each `bz*` leaf stores `(tau, configuration)`. The assembled output is ordered
as `(configuration, tsep, tau, z)`. The group names themselves are unrestricted;
only the `dataset` template defines the hierarchy.

### Correlator types

| Type          | Common dimensions             | Additional requirements                                                                   |
| ------------- | ----------------------------- | ----------------------------------------------------------------------------------------- |
| `two_point`   | `configuration, t`            | `current` must be `null`.                                                                 |
| `three_point` | `configuration, tsep, tau, z` | `current` is required; either provide a `tsep` dimension or set `source_sink_separation`. |
| `qda`         | `configuration, t, z`         | `current` is required.                                                                    |

Momenta are integer triples. A non-null `current` contains exactly
`kernel_operator`, `parton`, and `renormalization_scheme`. The descriptor is
authoritative for all coordinates and provenance fields. Selected records in
one job must share the same ensemble and configuration count.

See `examples/pion_pdf_cg_correlators.json` and
`examples/pion_da_gi_correlators.json` for complete descriptors.

## Development

Install the development dependencies with either uv or pip:

```bash
uv pip install -e ".[dev]"
# or
python -m pip install -e ".[dev]"
```

Architecture, file ownership, testing, and contributor workflows are documented
in [`DEVELOPMENT.md`](DEVELOPMENT.md).

## Citation

If you find this work useful in your research, you can refer to the following text "We acknowledge the use of LaMET-Agent to assist with preliminary data analysis and result validation in this work." and cite:
```bib
@article{He:2026kft,
    author = "He, Jinchen and Jiang, Xiangyu and Yao, Fei and Zhao, Dian-Jun",
    title = "{LaMET-Agent: An Agent Framework for Large-Momentum Effective Theory Analysis}",
    eprint = "2609.32225",
    archivePrefix = "arXiv",
    primaryClass = "hep-lat",
    reportNumber = "FERMILAB-PUB-26-0691-T",
    month = "9",
    year = "2026"
}
```

## Related Links

- [LQCD_Master](https://github.com/sjtu-sai-agents/LQCD_Master) ([arXiv:2607.15001](https://arxiv.org/abs/2607.15001))


### NLO threshold resummation (GI gamma-t hybrid PDF)

Set `order: "nlo"`, `resummation: "rgr_tr"` for independent NLO+RGR+TR.
The spectator scale is `2*spectator_kappa*(1-abs(x))*Pz`; `spectator_kappa`
defaults to 1 and `threshold_cut` to 0.4. Active spectator scales below
`mu_min_gev` raise an error: restrict the requested x range away from ±1.
For Pz=1.722 GeV and the default 0.6 GeV cutoff, use |x| <= 0.82.
TR turns off when its spectator scale is at least the hard scale, recovering
NLO+RGR exactly. This selector does not include LRR or NNLO TR.
See [the kernel document](lamet_agent/kernels/quark_pdf_gi_gt_hybrid_nlo_rgr_tr.md)
for the notebook prescription, analytic soft limit, and convergence limitations.


### NNLO threshold resummation

The GI gamma-t hybrid nonsinglet channel also accepts `order: "nnlo"` with
`resummation: "rgr_tr"`. This follows the supplied notebook's two-loop hard/soft
functions and NNLO DGLAP evolution. The new NNLO kernel defaults to fractional
source-cell cut weights (`cut_quadrature: "fractional"`); use `"point"` for the
historical pointwise-cut diagnostic. The NLO selector is unchanged.
The notebook's separate finite-cut factors leave an O(alpha_s^2) residual;
this is not an exact finite-cut NNLO matching prescription. See the
[NNLO TR document](lamet_agent/kernels/quark_pdf_gi_gt_hybrid_nnlo_rgr_tr.md)
for that limitation, reference conventions, and infrared/output-grid controls.


### Combined LRR and threshold resummation

GI gamma-t hybrid nonsinglet PDFs support `order: "nlo"` or `"nnlo"` with
`resummation: "rgr_lrr_tr"`. This includes notebook LRR in fixed matching,
hard modulus/phase, and soft matrices before the cut product and signed DGLAP.
Both new modes default to fractional sharp-cut cell integration; `point` is
available for reference comparisons. See the companion kernel documents for
regulator defaults, scale guards, and the finite-cut matching limitation.

### Residual GI TMD renormalization

Extract and apply a single-spacing residual `Z_O` after Wilson-loop division with
`strategy="tmd_zo"`. See [the TMD Z_O guide](docs/tmd-zo-extraction.md) for the
NLO and notebook NNLO boundary coefficients, order-matched NLL/NNLL RGR evolution,
normalization contract, correlated averaging and scale variations.

## Single-spacing collinear renormalization

The renormalization stage supports `strategy: "single_spacing_self_renormalization"`
for gauge-invariant gamma-t quark PDFs and GPDs, following arXiv:2312.10829.
Fit a zero-momentum PDF reference at one lattice spacing, then apply the
sample-bearing mass subtraction in the hybrid-ratio scheme. See
[the prescription, inputs, and manifest example](docs/single-spacing-self-renormalization.md).

### Proton GI GPD at Q200

The [Q200 example](examples/proton_gpd_gi_manifest.json) uses the standard
correlator analysis, external RI′/MOM, Backus–Gilbert, and matching stages.
Unpack the eight-case `data_proton_gpd_gi/` package at the repository root.
The [companion descriptor](examples/proton_gpd_gi_correlators.json) selects its
HDF5 records and reads the ordered configuration IDs from the local metadata.

Q200 obtains unpolarized vector quark `H` and `E` by decomposing the
projected matrix elements from the ordinary `lsqfit` NonBreit joint fit.
Fourier can carry `helicity` and `transversity` GPD polarization tags, but
the current matching kernels are unpolarized vector kernels, so those tags are
rejected before matching. Generic `lsqfit` can fit their operator matrix
elements; named helicity or transversity GPDs require separate axial or tensor
decompositions and matching kernels.

For NonBreit fits, `pt2_windows_non_forward` optionally supplies paired
initial and final two-point windows in place of the shared `pt2_windows`
candidates. `tune_z_values` selects the
separations used to rank candidates; the selected fit runs on every measured
separation. The H/E decomposition uses the `decompose_gpd` settings on the
same fit workflow.
Q200 uses `nucleon_mass_lattice` for the dispersion relation.

For archived runs, check that the input descriptor describes the bare
three-point data. Set `mu_r_lattice` and `pz_r_lattice` on the RI/MOM
`external_factor` job. Matching reads both scales from the quasi distribution.

```sh
lamet-agent validate examples/proton_gpd_gi_manifest.json
lamet-agent run examples/proton_gpd_gi_manifest.json --offline --progress stage
```

The run covers all eight cases and writes the standard stage reports and an
offline numerical Review under `runs/proton_gpd_gi/artifacts`. To use the regular
model-backed Review with a configured provider, replace `--offline` with
`--provider claude` or another supported provider. Provider-backed Review uses
the selected provider to interpret the run evidence.

To prepare a case-1 manifest, run `python scripts/prepare_proton_gpd_gi.py
--data data_proton_gpd_gi --output runs/q200-case1 --cases 1`. See the
[Q200 conventions and archival checks](notes/gpd.md#q200-proton-gi-workflow).
