# Development

This is the development reference for both human contributors and coding
agents. It starts with the system design, then defines module boundaries and
extension protocols, and ends with the expected change and verification
workflow. Installation, command-line use, manifests, and data formats are
documented in [`README.md`](README.md).

Prior configuration, model parameter lists, and correlator-specific controls
are documented in [Configurable fit priors](docs/fit-priors.md).
`stages/_priors.py` parses gvar strings and merges named Gaussian overrides independently
of the model. Stage code owns default priors, units, transformations, and
posterior transfer; missing defaults retain their original covariance, while
scalar overrides of array parameters create independent Gaussian elements.

## Contents

- Understand the system: [Architecture](#architecture),
  [Manifest and contract lifecycle](#manifest-and-contract-lifecycle),
  [Component ownership](#component-ownership), and
  [Job execution lifecycle](#job-execution-lifecycle).
- Extend the system: [Extending a stage](#extending-a-stage),
  [LLM extension points](#llm-extension-points),
  [Numerical data and parallel work](#numerical-data-and-parallel-work),
  [UI and progress](#ui-and-progress), and
  [Matching kernels](#matching-kernels).
- Make and verify changes: [Development workflow](#development-workflow),
  [Tests and packaging](#tests-and-packaging), and
  [Documentation ownership](#documentation-ownership).

## Development environment

The project supports Python 3.10 and newer. With uv:

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

The equivalent pip installation is:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Install `.[codex]` or `.[literature]` only when working on those integrations.

## Architecture

The repository has one runtime framework, extended by Plan and numerical
stages:

- `validate`, `plan`, and `run` share one manifest and contract system.
- Contracts and Python validators own hard constraints. Prompts explain the
  physical judgement required from the model.
- Numerical inspection, fitting, selection, publication, and reporting are
  deterministic workflow code, not model-callable tools.
- Every job owns its parameters, resolved inputs, state, RNG, artifact
  directory, and LLM session.
- Stage-specific code stays under its stage; reusable code moves to shared
  modules only when multiple features need it.
- All terminal output, prompts, cancellation, and progress go through `ui.py`.

### Dependency direction

```text
__main__.py
    └── agent.py
        ├── manifest.py ── contract.py
        ├── llm.py ── structured.py
        ├── ui.py
        ├── plan/ ── plan/tools/
        └── stages/<stage>/workflow.py
                ├── private job helpers
                ├── physics.py ── data.py / parallel/ / kernels/
                ├── ask/ ── LlmSession
                └── reporting.py
```

The dependency direction expresses ownership:

- `__main__.py` translates CLI arguments into framework calls; it contains no
  manifest policy or physics.
- `agent.py` schedules jobs and conversations; it does not implement stage
  algorithms or stage-specific parameter policy.
- `manifest.py` discovers contracts and resolves sources; it does not import
  stage workflows.
- `contract.py` is domain-neutral. Stage contracts may reference stage-owned
  null hooks, but the shared rule engine knows nothing about LaMET stages.
- `workflow.py` may use `ToolContext`, stage-private helpers, and shared
  numerical modules. It owns sequencing and publication, not reusable formulas.
- `physics.py` operates on explicit numerical inputs and parameters. It should
  remain callable outside the agent; renderer-neutral progress and an optional
  shared pool are the only execution-framework concerns it should accept.
- `reporting.py` consumes completed records. It never changes decisions or
  reruns numerical work.
- `parallel/` contains execution primitives and emits no terminal output.
- `ui.py` contains no stage knowledge.

The common control flow is:

```text
manifest
   │
   ▼
validate ── issues ──► Plan conversation ── acceptance ──► saved manifest
   │                                           │
   │ valid                                     └─ Run continues when it entered
   ▼                                              Plan after failed validation
ordered jobs
   │
   ▼
resolve inputs → ToolContext → recommendations → stage workflow
   │
   ▼
output + job summaries → stage report
```

Standalone Plan stops after writing the accepted manifest. It is not a second
agent framework.

## Manifest and contract lifecycle

`load_manifest()` tries YAML first and falls back to JSON5 regardless of filename.
It retains the absolute source path. Plan saves YAML for `.yaml` and `.yml` paths
and JSON otherwise. The in-memory document uses string keys and JSON-compatible values.
Relative `metadata.root_directory` values are resolved from that path;
root-relative file inputs and `artifacts_directory` are then resolved from the
resulting root directory.

Validation runs in the following order:

1. Validate the common manifest envelope and metadata.
2. Load each authored stage's `contract.py` from the filesystem.
3. Apply stage defaults independently to every job and validate its rules.
4. Run stage `CHECKS` after structural issues for that job have cleared.
5. Check global job-ID uniqueness, prior-job references, file sources, and DAG
   order.
6. Validate each stage-owned systematics declaration.
7. Expand systematic variants into a copy of the job graph and validate the
   generated graph again.

Only a fully successful validation updates `Manifest.document` with defaults
and expanded jobs. The authored `systematics` block is removed from that
resolved document, which is later written as `resolved_manifest.json`. Plan
validates a deep copy, so validation never silently normalizes the editable
candidate.

### Contract rules

Contracts are dependency graphs traversed from their root. Rules outside an
inactive branch are not evaluated.

| Rule | Meaning |
| --- | --- |
| `Depends(parent, child, ...)` | The child is required when its parent branch is active. It may carry a runtime `null_hook`. |
| `Recommends(parent, child, default=...)` | Fill a deterministic default when the child is omitted. |
| `Suggests(parent, source, target, ...)` | Shallow-copy a defaults mapping into a target mapping before target values override it. |
| `Provides(parent, child, selector, ...)` | Activate a virtual branch when a selector chooses `child`; no extra manifest object is created. |
| `List(path, item, ...)` | Declare a list and the logical item path used by descendant rules. |
| `Value(path, expected, ...)` | Validate a Python type, `Literal` choice, and optional intrinsic predicate. |
| `Source(path, ...)` | Declare allowed job, file, constant, or recursive-list input forms. |

Every rule carries a `physics` explanation. `question` is optional wording for
Plan, but it is not a substitute for the physical explanation. Cross-field
checks receive a read-only `CheckContext` containing the complete manifest,
stage/job identity, effective parameters, inputs, and unresolved null-hook
paths. They return `Issue` objects rather than raising for ordinary validation
failures.

`stage_job_rules()` scopes parameter and input rules under each item in the
stage's ordered `jobs` list. It also applies the stage `defaults` mapping before
explicit job values, supplies an empty `inputs` mapping when omitted, and
validates job IDs.

## Component ownership

| Component | Responsibility |
| --- | --- |
| `__main__.py` | CLI parsing and dispatch. |
| `agent.py` | Shared session, Plan conversation, job loop, `ToolContext`, transcripts, and report boundaries. |
| `manifest.py` | Loading, stage discovery, validation, DAG construction, source resolution, and systematics expansion. |
| `contract.py` | Declarative rules, defaults, null hooks, issues, and cross-field checks. |
| `llm.py`, `structured.py` | Provider adapters, message history, usage, and JSON schemas. |
| `ui.py`, `banner.py` | Terminal interaction, semantic output, progress, and cancellation. |
| `data.py` | `EnsembleInfo`, `EnsembleData`, resampling, and NetCDF serialization. |
| `plan/` | Reversible manifest state, controller prompt, and Plan tools. |
| `stages/` | Stage contracts, workflows, physics, recommendations, systematics, and reports. |
| `parallel/` | Shared process pool, fitting, Fourier, and Lanczos primitives. |
| `kernels/` | Renormalization and matching kernels plus formula documents. |
| `literature/` | Review catalogs and classification utilities. |
| `plotting.py`, `stages/_reporting.py` | Shared plotting and report helpers. |

The package root is reserved for framework-wide concerns. Feature code belongs
under `plan/`, `stages/`, `parallel/`, `kernels/`, or `literature/`.

When deciding where a change belongs:

- a new manifest field starts in the owning stage contract, not in Plan or the
  CLI;
- a new fit or transform starts in stage physics, then is orchestrated by the
  workflow;
- a new question to the model starts in stage `ask/`, not as a general tool;
- a model-selected action belongs in a tool package only when choosing whether
  and when to invoke it is part of the model's task;
- a reusable numerical routine moves to `parallel/` only after at least two
  execution paths need the same semantics;
- a user-visible message or progress renderer belongs in `ui.py`; callers emit
  semantic events instead of terminal escape sequences;
- files prefixed with `_` are private implementation units and must not become
  manifest or plugin identifiers.

## Job execution lifecycle

Jobs are flattened in authored stage order. Each receives an artifact directory
at `<artifacts>/<stage-index>_<stage-id>/<job-id>/`. A string input resolves to
an earlier job's in-memory output and summary; `{ "file": ... }` resolves to a
path; `{ "json": ..., "id": ... }` preserves the selected descriptor record;
lists are resolved recursively. Forward job references are rejected during
validation.

For every job, the agent constructs a `ToolContext` with:

| Field | Contents |
| --- | --- |
| `manifest`, `manifest_path` | Resolved manifest and its authored source. |
| `stage_id`, `job_id` | Stable job identity. |
| `params` | Effective stage parameters after defaults and runtime recommendations. |
| `inputs`, `input_summaries` | Resolved values and upstream job summaries. |
| `state` | Private mutable scratch state for this job only. |
| `artifact_directory` | The job-owned output directory. |
| `rng` | A reproducible NumPy generator derived from run seed and job position. |
| `workers`, `_parallel` | Run-wide concurrency limit and shared process pool. |
| `output`, `summary` | Terminal fields set once by `context.finish()`. |

The lifecycle is:

1. Resolve authored inputs from completed jobs or files.
2. Create the context, RNG, transcript, and per-job `LlmSession`.
3. Apply `Recommends` defaults and resolve any active `Depends.null_hook` in
   dependency order.
4. Run the deterministic workflow, or the Review preflight and tool loop.
5. Require `context.finish()` and verify every declared artifact exists.
6. Write the canonical job `summary.json` and retain bounded Review evidence in memory.
7. Retain output and summary for downstream source resolution.
8. At the end of the stage, pass all `StageReportRecord` objects to its reporter.

The shared summary envelope separates three concerns:

- `result`: a short result type;
- `decisions`: selected physical/numerical choices;
- `diagnostics`: quality metrics, warnings, and candidate evidence;
- `artifacts`: relative paths produced by the job.

Do not put large sample arrays in the summary. Publish sample-bearing results as
`EnsembleData`/NetCDF and keep detailed candidate tables in job artifacts.

### Artifact layout

A typical resolved run has:

```text
artifacts/
├── resolved_manifest.json
├── 01_correlator_analysis/
│   ├── <job-id>/
│   │   ├── output.nc
│   │   ├── summary.json
│   │   ├── llm_transcript.md
│   │   ├── diagnostics/
│   │   └── plots/
│   └── report.md
└── ...
```

Not every job produces every optional directory. `summary.json` is the
canonical terminal record. Review evidence is assembled from completed
in-memory job records and persisted once in the Review `review_bundle.json`.
`report.md` is owned by the stage directory; job directories do not emit
report files.
Stage reports aggregate completed records but do not replace job-level
diagnostics.

## Extending a stage

A numerical stage normally has this shape:

```text
<stage>/
├── contract.py        manifest and input authority
├── workflow.py        deterministic orchestration
├── physics.py         reusable numerical implementation
├── ask/               optional typed recommendations
├── systematics.py     optional variant expansion
├── reporting.py       optional aggregate report
└── _*.py              private inspection, fitting, selection, and publication
```

### Contract

Define `PARAM_RULES`, `INPUT_RULES`, `JOB_RULES`, and `CHECKS`. Use shared rule
types for structural constraints and `CHECKS` for relationships that cannot be
expressed declaratively. Do not duplicate these rules in prompts.

Stages with systematic variants also define `SYSTEMATICS_RULES` and
`SYSTEMATICS_CHECKS`. Their `systematics.py` exports:

```python
def expand(document: dict, config: dict, state: dict) -> None:
    ...
```

Expansion must be deterministic, preserve authored central jobs, reject ID
collisions, and record downstream mappings in `state`.

### Workflow and artifacts

The standard numerical stages are listed in `_WORKFLOW_STAGES` in
`agent.py`. Their `workflow.py` exports:

```python
def run(context: ToolContext, session: LlmSession) -> None:
    ...
```

Add a new deterministic stage to `_WORKFLOW_STAGES`; otherwise it is treated as
a model-driven tool stage. Complete a workflow exactly once with
`context.finish(output, summary)`. The summary keys are:

```text
stage_id, job_id, result, decisions, diagnostics, artifacts
```

Artifact paths are relative to the job directory and must exist before
`finish`. Reusable mathematics belongs in `physics.py`; job state and artifact
orchestration belong in the workflow or private helpers.

An optional `reporting.py` exports
`write_stage_report(*, records, artifact_directory)`. Reporting consumes
completed records and must not rerun fits or change published results.

### Adding a numerical stage

Use a lowercase identifier matching `[a-z][a-z0-9_]*`; stage discovery is based
on the directory name and requires `contract.py`. A minimal implementation
sequence is:

1. Add the stage package and contract exports.
2. Implement numerical functions independently of `ToolContext` where practical
   so they can be unit-tested directly.
3. Add `workflow.run()` and register the stage in `_WORKFLOW_STAGES`.
4. Preserve physical metadata needed by downstream stages in output attrs.
5. Publish a complete summary and declared artifacts through `context.finish()`.
6. Add `reporting.py` when more than the per-job summary is needed.
7. Add a systematics compiler only for an approved deterministic variant policy.
8. Cover contract failures, physics, workflow publication, and report rendering
   in focused tests.

The ordered keys under `manifest.stages` define execution order. No central
stage registry owns that order, and a stage must not depend on a later job.

Matching is owned by `stages/matching/` and uses `matching` consistently in
manifests, systematics, provenance, and literature stage tags. The former
`perturbative_matching` package and stage identifier have no compatibility alias.

`soft_analysis` is an executable numerical stage with CS-kernel and intrinsic-soft
job types. It consumes earlier Fourier/FF jobs, and intrinsic-soft jobs also
consume an earlier CS job in the same stage. Matching can reuse all three
branches without changes to ordered DAG scheduling. Empty soft job lists remain
valid for compatibility.

TMD conventions are owned by the relevant numerical stages. The generic target
`tmd` enables per-job `tmdwf`/`tmdpdf` routing. The shared dispatcher
`kernels/tmd/coefficients.py` selects the unchanged fixed-order `cg_nlo.py` or
tree-boundary NLL `cg_nll.py`. Soft analysis and multiplicative TMD matching use
the same validated coefficient provenance, including running coupling and
infrared prescription; mismatched soft inputs fail instead of mixing orders.
Keep transverse coordinates in fm and retain the underlying ensemble spacing:
an off-axis displacement changes the coordinate step, not a_s.

TMD Fourier jobs author their projection independently of perturbative order.
`projection="real_even"` remains the default and preserves the previous
centered-WF/valence-PDF calculation. PDF-only `projection="hermitian"` applies
the full real-even/imaginary-odd completion, producing
`Re(h) cos(x P z) + Im(h) sin(x P z)` for the declared negative Fourier phase.
It requires input `attrs.output_component="both"`; a previously projected
real-only artifact must fail rather than silently provide an absent imaginary
channel. Preserve `fourier_projection`, `source_component`, phase sign and
`sector` (`full` versus PDF `valence`) in downstream artifacts and reports.

The saved TMD packet has different PDF projections across momenta: P3/P4 use
the full Hermitian transform, whereas P5 uses the real-even projection. The
NLL example therefore sets P3/P4 correlator `component="both"` and corresponding
Fourier `projection="hermitian"`; P5 explicitly retains `real_even`. Keep those
observable/sector distinctions when comparing or grouping outputs. A common
`flavor_factor=2` does not make full-channel and valence projections identical;
do not average those three momenta as interchangeable valence determinations.
This projection choice does not change the 0.06 fm lattice spacing or the
off-axis geometry, and the original NLO manifest remains unchanged.

NLL uses the reference analytic NNLO running-coupling convention with three
flavors, one-loop noncusp and two-loop cusp anomalous dimensions for the hard
coefficient, and the Appendix A Sudakov integral. `infrared_policy="error"`
rejects a running-coupling pole before integration. `freeze` requires an explicit
`freeze_scale_gev` and floors the natural/evolution scale, including its boundary
and logarithms; it is a declared model choice. `reference_quad` preserves the
historical integration variable and QUADPACK tolerance, recording pole crossings,
warnings and estimated errors. A finite historical quadrature return does not
define a convergent infrared integral. Cache scalar Sudakov evaluations and the
deterministic double-integration kernel; do not repeat them for every replica.

Reference soft choices are explicit job parameters: `evolution_cs="quasi_ratio"`
reconstructs the uncorrected ratio from the same CS replicas and saved hard
correction; `sudakov_momentum="quasi"` chooses the source WF momentum independently
of the FF target in rapidity evolution. `endpoint_fit_points_per_window` and
`endpoint_central_points` request interpolation grids. The optional
`endpoint_covariance="reference_cs_diagonal"` retains quasi covariance and adds
the CS uncertainty diagonally **only in the fit metric**. Every fit and later
stage still propagates the aligned shared jackknife rows, preserving CS/WF/soft
cross-correlations. It does not discard correlations between correlator tsep
blocks or create independent CS replicas.

The original NLO example remains unchanged. The separate
`examples/pion_tmd_cg_nll_manifest.json` authors the reference choices with 20
points per shoulder (40 total), 100 central points, and `reference_quad`, and
contains all 516 raw-data numerical jobs without a Review stage. Numerical
order, statistical provenance, infrared diagnostics and reference-specific
choices must remain visible in reports and artifacts.

The TMD example uses the shared correlator prior controls. Priors are authored
in physical parameter units and conditioned only by the fitter. Original-mode
replica fits reuse those priors; a chained spectral posterior is a separate
input with its own width scale. Keep reference-specific choices in job parameters
and diagnostics, rather than adding a second prior API for TMD.

Review audits the complete upstream provenance graph while sending bounded
numerical evidence for the selected jobs. Each stage also exposes fit-quality
totals across every job, including unselected jobs, with bounded affected-job
lists and explicit missing-data counts. TMD evidence includes all center-fit
quality counts, soft replica quantiles, endpoint-fit quality, quadrature
convergence, and momentum consistency. The catalog classifies TMD under
`kinematic_dependence`; Review must recognize that convention when the workflow
target is `tmd`. Soft auxiliaries can join WF and PDF valence ensembles sharing
lattice geometry, but a quasi distribution must retain its own operator and
momentum through matching.

The runner passes a per-stage `state["stage_shared"]` mapping to each job. The
correlator stage uses it to prepare and cache explicit configuration-group masks
before the first fit. This cache owns preprocessing metadata, not job outputs.

## LLM extension points

The three LLM surfaces intentionally use different interfaces:

| Surface | Invocation | Purpose | Schema source | Prompt file |
| --- | --- | --- | --- | --- |
| Runtime `ask` | The deterministic workflow requests a recommendation. | Fill or revise a small typed parameter set. | `TypedDict`/annotations plus task-specific JSON-schema constraints. | `prompt.md` under the specific ask package. |
| Stage `tools` | The model chooses a tool during a bounded conversation. | Inspect selected evidence or perform an explicitly agentic action. | Keyword-only annotations on `run()`. | `prompt.md` beside the tool. |
| Plan `tools` | The model chooses a tool while editing a manifest candidate. | Read, patch, validate, undo, discover paths, save, cancel, or finish Plan. | Explicit `PARAMETERS` mapping. | `prompts.md` beside the tool. |

The distinction is semantic, not only directory naming. Use `ask` when the
program already knows that it needs a recommendation and only the returned
value is uncertain. Use a stage tool when deciding whether, when, or with what
arguments to perform an action is part of the model's task. Plan tools are a
separate controller interface because their state and safety rules differ from
numerical jobs.

### Runtime ask packages

Correlator and Fourier recommendations live under:

```text
<stage>/ask/
├── __init__.py             shared evidence, caching, initial/retry routing
└── ask_for_<task>/
    ├── __init__.py         request and response contract
    └── prompt.md           physical meaning and judgement criteria
```

The request sequence is:

1. A contract `null_hook` or workflow decides that a recommendation is needed.
2. `ask.ensure(context, session)` adds job evidence under one stable context key.
3. The task builds a request containing requested fields, fixed parameters, and
   previous candidate diagnostics when retrying.
4. A response schema is derived from the return annotation and narrowed to the
   fields requested in this turn.
5. `LlmSession.complete(..., response_schema=...)` makes a structured call with
   no model tools.
6. The decoded value is checked again with `validate_value()` and task-specific
   invariants.
7. Null-hook values are applied atomically and the complete contract/check set
   is rerun; invalid values restore the previous parameters.

An ask function does not let the model choose or execute a fit. It supplies only
parameters to the deterministic candidate workflow. Evidence added with
`session.add_context()` is sent once, while task prompts added with
`add_system_prompt()` remain in that job's history. Initial suggestions may be
cached in `context.state` so multiple null hooks do not cause duplicate calls.

`metadata.parameter_recommendation_retries` sets the number of extra structured
recommendation calls allowed after the initial request. A retry should include
the attempted parameter-to-quality mapping or numerical failure, not merely ask
the same question again.

### Stage tools

Model-driven stages have a stage `prompt.md` and immediate tool directories:

```text
<stage>/
├── prompt.md
└── tools/<name>/
    ├── __init__.py
    └── prompt.md
```

Tool directory names match `[a-z][a-z0-9_]*`. The module exports a callable
`run()` whose first argument is `context`; all model-visible arguments are
keyword-only and type-annotated. Supported annotations are converted by
`structured.annotation_schema()`, and additional properties are rejected.

A tool returns an observation mapping containing at least a string `summary`.
It may update stage-owned `context.state`, write artifacts, or call
`context.finish()` when it is the terminal publication action. The conversation
continues until the context is finished or its turn/tool budget is exhausted.

Review is the only current model-driven stage. Its deterministic preflight runs
in this order:

```text
inspect selected results and reports
    → check manifest-chain consistency
    → rank literature candidates
    → start the Review tool conversation
```

The preflight outputs, including consistency findings, are injected into the
initial Review context. Ordinary bounded Review evidence is capped to 60
plot-grid points; `read_full_resolution` lets the model request one selected
job's complete grid. All job-level Review evidence is carried in memory and
the single `review_bundle.json` snapshot. `read_papers` controls full-text literature access, and
`write_review` is the terminal tool that authors and publishes the report.
Deterministic preflight functions stay private and are never exposed as tools.

### Plan tools and state

Plan tools operate on one `PlanState` rather than `ToolContext`:

```text
plan/tools/<name>/
├── __init__.py    exports PARAMETERS and run(state, arguments)
└── prompts.md     capability, usage, and observation guidance
```

The plural filename is deliberate and distinct from stage tool prompts. Add the
module to the stable registry in `plan/tools/__init__.py`; Plan tools are not
implicitly enabled merely because a directory exists.

`PlanState` owns four related views:

- `original`: the authored document loaded at entry;
- `candidate`: the current in-memory document;
- `issues`/`packets`: validator results plus related contract subtrees;
- `revisions`: prior candidates and edit descriptions used by undo.

Issue packets include the failing path, current and parent values, physical
explanation, allowed children, and all related descendant rules. This lets the
model ask coherent questions without placing field-specific policy in the Plan
controller prompt.

Plan serializes the complete candidate and validator evidence as compact YAML
for the initial message. Equal collections share anchors within one message.
Each Issue retains its path and values, with shared guidance under `details`.
Tool responses keep their JSON envelope and place nested configuration data in
`data_yaml`. These aliases apply only to the serialized view.

Manifest mutation uses the `add`, `replace`, and `remove` subset of JSON Patch.
Patches are restricted to `/metadata`, `/stages`, and `/systematics`, applied to
a deep copy, recorded for undo, and followed immediately by a complete
validation refresh. `/edit` replaces the candidate only after parsing the
external editor result; saves use a temporary file and atomic replacement.

The LLM may interpret natural-language requests as edits or as `/show`,
`/issues`, `/undo`, `/save`, or cancellation intent. Only explicit final user
acceptance permits the planned manifest to be written as the accepted result.

### Prompt ownership

| Prompt | Owns | Must not own |
| --- | --- | --- |
| `plan/prompt.md` | General planning dialogue, sequencing questions, interpreting user intent, and acceptance behavior. | Stage-specific parameter rules or copied schemas. |
| Plan tool `prompts.md` | One manifest operation and how to interpret its observation. | Other tools' policies or direct file mutation outside `PlanState`. |
| Ask `prompt.md` | Meaning of incoming data, physical fit/range judgement, and quality interpretation for one task. | Invocation policy, deterministic candidate enumeration, or duplicated response validation. |
| Stage `prompt.md` | Goal and decision policy of a model-driven stage. | Numerical implementation details already enforced by code. |
| Stage tool `prompt.md` | Capability, appropriate use, argument meaning, and returned evidence. | Global conversation policy. |

### Sessions and providers

`LlmSession` owns message history, one-time system prompts, one-time numerical
context, call counts, recommendation budgets, and transcript recording. Calls
using `user_message` extend the retained job history; calls supplying an
explicit `messages` list are owned by the surrounding conversation loop.

Codex maps a stable prompt digest and first user request to a persistent,
read-only, ephemeral cached-login thread. Existing threads receive only the new
turn. OpenAI-compatible providers receive the accumulated message history on
each request. Both paths normalize responses into the same text, tool-call,
structured-value, and usage representation.

Registered API providers are defined in `_OPENAI_COMPATIBLE_API` in `llm.py` as
base URL, environment-variable name, and default model. Adding one requires:

1. a registry entry;
2. request/model-discovery tests;
3. README provider and environment-variable documentation.

Keep provider authentication and transport behavior inside `llm.py`. No stage
may branch on provider identity.

## Numerical data and parallel work

Numerical stages exchange `EnsembleData`, whose first dimension is `resample`:

```python
from lamet_agent.data import EnsembleData

data.to_netcdf("output.nc")
loaded = EnsembleData.from_netcdf("output.nc")
```

NetCDF uses native complex support. `gvar` values are stored as aligned mean and
standard-deviation variables and reconstructed on load.

`EnsembleData` enforces these invariants:

- physical dimensions never include the reserved `resample` name;
- every physical dimension has an explicitly sized coordinate;
- `raw`, `jackknife`, and `bootstrap` data contain a list of samples;
- `gvar` data use a length-one resample dimension around scalar/array gvars;
- ensemble metadata is either one `EnsembleInfo` record or `None`;
- stage provenance belongs in JSON-compatible attrs and must be preserved when a
  transformation does not intentionally change it.

Explicit TMD bootstrap groups derive independent seeds from the run seed and
group name. `replica_frame_id` identifies the run-wide replica frame;
`resample_lineage` maps each contributing group to its sampling-plan hash.
`merge_sample_lineage` validates overlapping plans and retains correlations when
a branch is reused. Do not redraw derived distributions or drop replicas.
Group identity is distinct from valence-ensemble identity: two valence masses
may share gauge configurations, while a smaller unknown subset is modeled as
an independent group. Existing untracked workflows retain their prior behavior.

Tracked jackknife groups retain their native delete-one rows during fitting.
`align_sample_lineage` expands independent groups into sorted contiguous blocks
only when their branches meet, holding absent groups at their native jackknife
means and appending one central evaluation row. `jackknife_groups` records bin
counts; `jackknife_layout` marks this combined representation. The central row
is propagated through nonlinear operations and excluded from the covariance.
For each group, covariance contributes `(N_g-1)/N_g` times the centered sum of
outer products in that group's block. `sample_mean`, `sample_covariance`, and
`sample_sdev` implement these conventions; downstream code must use them instead
of a single total-replica jackknife factor. No bias correction or random redraw
is applied. Review validates group counts, plan hashes and canonical block order
across expansions. Native same-group and untracked workflows retain their
existing representation. Percentile error bands are not defined for mixed
jackknife blocks.

TMD WF jobs may author `qda_windows_by_z`, a numeric-coordinate string mapping
to half-open time windows, with `qda_window` as the fallback. The fitter and
the common configuration preflight use the same resolved `(t,z)` domain.
Each coordinate's actual window is recorded in its fit diagnostics. Fixed
coordinate-specific windows do not imply per-replica adaptive window selection.

Correlators selected together are resampled with one plan and carry a shared
`resample_id`. Downstream code must not silently align unrelated replicas by
array index. When a stage intentionally changes grids, units, schemes, or sample
semantics, update attrs so Review consistency checks can distinguish a physical
transformation from lost provenance.

The agent supplies one bounded process pool for a run. Stage workflows should
pass it to shared fitting, Fourier, or Lanczos functions rather than create
nested pools. `parallel/` owns no UI; the stage that knows the logical unit of
work owns progress reporting.
The pool bounds worker lifetime by recycling processes between completed
maps. This prevents accumulated correlated gvar covariance blocks from
slowing long fits. Recycling must happen only after results have returned
to the parent; it must preserve task order, captured posterior covariance
and chained priors. Do not replace this with an in-flight reset of a gvar
factory, which can make existing GVars incompatible.

Use `FitNumericalError` for a numerically attempted candidate that failed and
may participate in an approved retry/selection policy. Use `ValueError` or
`TypeError` for invalid inputs, broken provenance, or programmer-facing contract
violations. Do not catch broad exceptions to turn structural bugs into low-fit
quality.

## UI and progress

`PlainUi` supports redirected output, tests, and terminals without the full TUI.
`TerminalUi` owns prompt-toolkit history, completion, multiline input, colors,
progress rendering, and cancellation. `create_ui()` selects between them from
terminal capabilities, while `use_ui()` binds the active instance through a
context variable.

Code outside `ui.py` should use:

- `log()` for ordinary semantic messages;
- `warning()` for user attention;
- `track()` for a renderer-neutral iterable progress unit;
- `ToolContext.state["show_job_progress"]` when a stage needs to honor the
  selected progress ownership.

Progress totals describe logical stage or physics work, not worker-process
events. Sample fits may run in parallel underneath one logical z/model/job unit.
Do not update the same progress task from child processes. Cancellation is
reported through `UiCancelled` and must unwind pools and UI contexts cleanly.

## Matching kernels

Public matching kernel IDs are filename stems in `lamet_agent/kernels/`. Each
matching kernel has a pair:

```text
<kernel_id>.py    exports kernel(...)
<kernel_id>.md    formula and provenance
```

The Python signature defines accepted `kernel_parameters`; shared private
helpers stay in `implementation.py`. Coordinate-space renormalization kernels
such as `z_msbar_*` are loaded separately and need no paired document.

### Multiplicative Sudakov coefficients

`kernels/tmd/` contains the standalone coefficients used in the intrinsic-soft
form-factor integral. `coefficients.form_factor_kernel` selects fixed-order
NLO, the paper's tree-boundary NLL convention, or NNLL with one-loop matching
from Collins–Rogers, arXiv:1705.07167. NNLL applies only to this form-factor
kernel; the separate TMDWF/TMDPDF hard factors remain NLO/NLL. These functions return
broadcast coefficient values, without integration weights, and are separate
from the top-level collinear convolution-matrix discovery. Soft Analysis
uses the same form-factor coefficient in its intrinsic-soft integral. See
[`kernels/tmd/sudakov.md`](lamet_agent/kernels/tmd/sudakov.md) for formulas,
provenance, input conventions and an example. Focused tests live in
`test_tmd_sudakov.py`, `test_tmd_nll_kernels.py`, `test_tmd_nnll_kernels.py` and `test_tmd_nnnll_kernels.py`. NNNLL adds a two-loop boundary, four-loop cusp, three-loop noncusp and numerical four-loop running for the standalone H_F API, with its own pole calculation; see `cg_nnnll.md`. Pipeline order controls remain unchanged.

### NNLO nonsinglet DGLAP building block

`kernels/implementation.py` provides `_p_nnlo_ns_minus(x, nf=4)` for the
unpolarized flavour-difference channel P_ns^(2)-. It implements the compact
parametrization in Moch, Vermaseren and Vogt, hep-ph/0403192, Eq. (4.23),
also used in `Code_Example_RGR.nb`. This is a parametrization, not the exact
harmonic-polylogarithm expression. It is not the flavour-summed valence kernel
P_ns^v = P_ns^- + P_ns^s, nor a helicity, transversity or singlet kernel.

Normalization is d f / d ln(mu^2) = (a D0 + a^2 D1 + a^3 D2) f,
where a = alpha_s/(4*pi). The function returns the off-diagonal density
on 0 < x < 1, including the ordinary 1/(1-x) singular term; it returns
zero outside that open interval. Endpoint values are implementation sentinels,
not physical limits. The existing finite-grid column subtraction supplies
the diagonal. Do not separately add the paper's delta coefficient to that
matrix: the returned density is not the full continuum distribution.

To build and evolve the matrices directly:

```python
from lamet_agent.kernels.implementation import (
    _dglap_evolution_matrices, _evolution_operator,
    _p_nlo_valence, _p_nnlo_ns_minus,
)

d0, d1, d2 = _dglap_evolution_matrices(
    x_grid, _p_nlo_valence, p_nnlo=_p_nnlo_ns_minus,
)
u = _evolution_operator(mu_initial, mu_final, d0, d1, 160, evo_nnlo=d2)
```

Supplying `evo_nnlo` selects the existing three-loop running-coupling routine;
omitting it retains two-loop running and the original two-matrix interface.
The shared independent-scale `_rgr_from_fixed_order` also accepts an optional
`p_nnlo` callable. The general nonsinglet workflow below uses the separate
coupled block path instead of this legacy helper.

The default nf=4 agrees with the existing lower-order splitting functions.
The notebook's nf=3 coefficients can be evaluated explicitly, but combining
them with unchanged nf=4 lower orders is not a consistent flavour choice.
The existing running coupling crosses heavy-flavour thresholds while the
splitting coefficients use a fixed nf; this policy has not been redesigned.
The three-loop branch also does not upgrade fixed-order matching or the MSbar
normalization factor. Public NNLO RGR uses NNLO GI hybrid matching with
three-loop coupling; legacy suffixed NLO kernels retain their prior behavior.

Reference: https://arxiv.org/html/hep-ph/0403192 (Eqs. 2.5, 2.6 and 4.23).

### Proton isovector DGLAP from To_Jinxin

The archive's `Proton_PDF.nb`, input cell 30 (zero-based), supplies both
NNLO nonsinglet channels. `_p_nnlo_ns_plus(x, nf=4)` adds its Eq. (4.22)
parametrization; `_p_nnlo_ns_minus` remains Eq. (4.23). The existing NLO
unpolarized plus/minus helpers now accept an explicit nf without changing their
default of 4. The new archive-specific matrix path defaults to nf=3 at all orders.

`_dglap_nnlo_isovector_matrices(x_grid, nf=3, y_max=100)` returns the notebook's
five matrices, in order: D0, D1qq, D1qqbar, D2qq, D2qqbar. At each higher order,
Pqq=(Pplus+Pminus)/2 and Pqqbar=(Pplus-Pminus)/2. This is flavour-difference
evolution for q=u-d and qbar=ubar-dbar, not full singlet evolution.

This separate builder follows the notebook's diagonal prescription literally:
off-diagonal entries are dx*P(x_i/x_j)/x_j for j>i; diagonal entries subtract
dx*x_i*P(x_i/y)/y^2 over the higher grid nodes and the tail y=1+dx,...,y_max.
The positive grid must be uniform and end at 1. Neither the existing column-plus
builder nor its public NLO kernels are changed. Matching the notebook matrices
does not establish the continuum accuracy of their subtraction or finite tail.

`_dglap_nnlo_isovector_blocks` embeds those matrices in the coupled basis
`[q(x_grid), qbar(x_grid)]` and returns three 2N-by-2N matrices:

```python
from lamet_agent.kernels.implementation import (
    _dglap_nnlo_isovector_blocks, _evolution_operator,
)

d0, d1, d2 = _dglap_nnlo_isovector_blocks(x_grid)  # nf=3, y_max=100
u = _evolution_operator(mu_initial, mu_final, d0, d1, 160, evo_nnlo=d2)
state_final = u @ state_initial
```

The NNLO blocks include both quark-antiquark off-diagonal sectors, so q+qbar
and q-qbar evolve with the plus and minus combinations respectively. Under the
notebook's signed-PDF convention, qbar(x)=-f(-x), hence the signed output is
`[-qbar[::-1], q]` on `[-x_grid[::-1], x_grid]`. Supply physical quark and
antiquark arrays to the block solver, not the signed negative-x values directly.

The archive's evolution loop uses sequential Euler updates: its antiquark
update reads the already-updated quark array. The Python block solver instead
uses simultaneous ordered evolution with three-loop coupling. The kernels and
matrices reproduce the archive; the finite-step trajectory and interpolation
are not claimed identical. Independent-scale matching remains the chosen policy.

### General unpolarized flavor-difference RGR

`_rgr_nonsinglet` supplies shared signed-grid validation, independent matching,
coupled evolution, and interpolation for the unsuffixed public RGR kernels.
NLO supports GI gamma-t/gamma-z hybrid and ratio, and CG gamma-t/gamma-z
hybrid, ratio and MSbar. NNLO supports GI gamma-t hybrid only. Selection accepts
source_component re/im/both for these channels without adding a parity suffix.
Existing suffixed kernels remain directly loadable for reproducibility.

The internal grid is 1/N,...,1 with N=evolution_points (default100). Matching
is first computed as a square matrix on the quasi input grid, preserving its
full plus-prescription subtraction and NNLO inverse convolution. Linear
interpolation transfers the complete matched matrix to the signed evolution
grid; the helper converts to [q,qbar], evolves, then
converts back using f(-x)=-qbar(x). It independently evaluates the full matched
state at each requested intrinsic scale 2*kappa*abs(x)*Pz, before selecting
that output row. It does not recursively assemble an intrinsic-scale PDF.
The positive and negative sectors use the same infrared cutoff. Output points
can be nonuniform; active radii below 1/N are rejected rather than extrapolated.

NLO uses P0/P1 and two-loop coupling. NNLO uses P0/P1/P2 and three-loop coupling
both in matching and evolution. Splitting nf=3 and the existing threshold-matched
coupling follow the package convention, not variable-flavor splitting evolution.
CG MSbar NLO retains the existing multiplicative Zpsi factor. No CG NNLO,
polarized general nonsinglet, singlet/gluon mixing, or total valence P_ns_v
implementation is implied. The latter differs from flavor-difference P_ns_minus
at NNLO. The supplied finite-grid diagonal/tail prescription is preserved;
production convergence and continuum sum-rule validation remain analysis tasks.

The NNLO wrapper reuses `_prepare_nnlo_rgr_matching` from the fixed NNLO module,
an explicit exception to the shared-implementation-only import pattern. This
avoids copying its two-loop formulas. It precomputes matching's polynomial in
log(mu^2/Pz^2) at three scales, then evaluates that polynomial at each mu0.
Tests compare this with the direct three-loop-coupling matching formula at
independent scales. Other public wrappers use the shared implementation module.
Tests also check charge-conjugation sectors, signed support, the no-evolution
limit, and the complete stage including real/complex NetCDF round trips.
Independent grid-transfer regression tests assemble the NLO column subtraction
without the production matching builders on the 200-point Fourier grid, check
every new kernel against square matching followed by NumPy interpolation, and
compare evolved transferred states with a separate ODE solve at both orders.

## Development workflow

This workflow applies to both human contributors and coding agents. Current
contracts, workflows, and tests are the primary authorities. Generated runs,
old artifacts, and the legacy repository may provide context, but they do not
define this repository's behavior.

### Locate the owner

| Change | Primary owner | Related work |
| --- | --- | --- |
| Manifest field or validation | Stage `contract.py` | Examples, Plan packets, contract tests. |
| Numerical method or fit policy | Stage `physics.py` and private helpers | Workflow, diagnostics, reporting, physics tests. |
| Stage sequencing | Stage `workflow.py` | Inspection, selection, publication, agent-loop tests. |
| Fit/range recommendation | Stage `ask/` | Null hook, schema, prompt, retry evidence, transcript tests. |
| Model-selected action | Stage `tools/` | Stage prompt, schema discovery, conversation tests. |
| Plan behavior | `plan/state.py`, `plan/tools/` | Controller prompt, UI, planning tests. |
| CLI or run lifecycle | `__main__.py`, `agent.py` | Manifest, UI, README, core tests. |
| Output or progress | `ui.py` and the owning stage | UI/reporting tests. |
| Provider or structured response | `llm.py`, `structured.py` | Usage display, provider tests, README. |
| Matching kernel | Kernel `.py`/`.md` pair | Contract validation and numerical tests. |
| Packaging or dependency | `pyproject.toml`, `MANIFEST.in` | Editable install and distribution build. |

### Make the change

1. Inspect `git status` and the existing diff. Preserve unrelated tracked and
   untracked work.
2. Read the owning module, its boundary modules, and focused tests before
   editing.
3. Decide whether the request changes a public contract, numerical policy, LLM
   boundary, or only an implementation detail.
4. Implement the smallest coherent change at the owning layer.
5. Add or update tests at the same abstraction level.
6. Update README for user-visible behavior and this document for architecture or
   extension changes.

Do not add unrequested fallback policy, retries, compatibility layers, or model
authority. Do not move stage code into the framework root, expose deterministic
functions as tools, create hidden random state or nested pools, or bypass the UI
with direct ANSI/progress output.

Unit tests use temporary manifests and data rather than modifying examples,
local datasets, or generated runs. `uv.lock` is intentionally untracked. Do not
commit or push unless explicitly requested; before a requested commit, inspect
the staged diff and include only approved changes.

## Tests and packaging

Run the full suite and linter from the repository root:

```bash
python -m pytest
python -m ruff check .
```

Tests should be layered with the implementation:

- contract tests exercise missing fields, wrong types/choices, defaults,
  inactive branches, and cross-field checks;
- manifest tests use temporary stage roots and files to cover discovery, DAG,
  path, and systematics behavior without coupling unit tests to examples;
- physics tests call numerical functions directly and compare stable physical
  quantities or invariants rather than incidental formatting;
- workflow tests use a temporary `ToolContext`, mock recommendations where
  needed, and verify selection, `context.finish()`, provenance, and artifacts;
- LLM tests use fake backends and assert the exact request/schema/turn behavior;
  unit tests never call external providers;
- reporting tests consume representative completed records and verify rendered
  scientific content and declared links;
- UI tests use `PlainUi` or isolated prompt-toolkit inputs and do not depend on
  the developer's terminal.

| Area | Tests |
| --- | --- |
| Manifest, contracts, agent loop | `tests/unit/test_core.py` |
| Plan | `tests/unit/test_planning.py` |
| Data and serialization | `tests/unit/test_data.py` |
| Numerical stages | `tests/unit/test_stage_physics.py`, `tests/unit/test_physics.py` |
| Review | `tests/unit/test_review.py`, `tests/unit/test_review_evidence.py` |
| Reports and UI | `tests/unit/test_reporting.py`, `tests/unit/test_ui.py` |

After contract changes, validate all bundled manifests:

```bash
for manifest in examples/*_manifest.json; do
  lamet-agent validate "$manifest" || exit 1
done
```

After changing package data, build both distributions:

```bash
uv build
```

Root documents included in source distributions are listed in `MANIFEST.in`.
Package-owned prompts, catalogs, and kernel documents are declared in
`pyproject.toml`.

Inspect the built archives when adding a new prompt, catalog, formula document,
or root Markdown file. An editable checkout can hide missing package-data rules
that only fail after installation from a wheel.

## Documentation ownership

- `README.md` is for users: installation, CLI, manifests, input files, outputs,
  and supported physics workflows.
- `DEVELOPMENT.md` is the coding-agent and contributor contract: architecture,
  ownership, extension protocols, and verification.
- Contract `physics` strings explain why a manifest field or check exists and
  are supplied to Plan as structured evidence.
- Ask/tool prompts are instructions for one model task, not general developer
  documentation.
- Kernel Markdown files document the formula paired with a public kernel ID.
- Generated reports and transcripts document one run; they do not define future
  behavior.

When behavior changes, update the narrowest authoritative source first, then any
user or developer documentation that describes that behavior. Avoid copying the
same rule into several prompts and documents.

## Combined RGR and LRR

GI gamma-t hybrid nonsinglet PDF matching accepts `order: "nlo"` or `"nnlo"` with `resummation: "rgr_lrr"`. It preserves independent matching and the signed quark/antiquark convention. Parameters are the existing RGR controls plus `eps_m` (positive, default 0.005 GeV); NNLO retains `quadrature_order`. Input grids must be uniform, nonzero and span [-1,1]. See the paired public kernel documents for subtraction formulas and the need for consistent upstream mass renormalization.


## NLO threshold resummation

GI gamma-t hybrid nonsinglet matching supports `resummation: "rgr_tr"` at
NLO only. The implementation follows the supplied To_Jinxin notebook hard/soft
factorization and cut-factor product subtraction; independent matching and
DGLAP evolution are unchanged. The soft boundary is evaluated analytically at
eta0=0 instead of finite differences at eta0=0.01. Tests cover independent
high-precision star distributions, soft derivatives, NLO double-counting,
signed reflection, switch continuity, rectangular transfer, domain rejection,
and stage publication. See the companion kernel document for controls and
scientific scope. Never infer production-grid convergence from these tests.


## NNLO notebook threshold prescription

`quark_pdf_gi_gt_hybrid_nnlo_rgr_tr` extends the public `rgr_tr` selector to NNLO.
Analytic fourth-order eta derivatives replace notebook finite differences;
fractional-cell cut weights are the NNLO default, with pointwise comparison
available. All existing NLO numerical code is unchanged. Fresh Mathematica
fixtures cover hard/soft functions, evolution, and both full cut compositions.
Tests also pin the observed finite-cut O(alpha_s^2) residual rather than
incorrectly asserting cubic onset. Resolving that matching limitation would
require a separate subtraction prescription decision, not just grid refinement.


### Combined LRR and threshold resummation

GI gamma-t hybrid nonsinglet PDFs support `order: "nlo"` or `"nnlo"` with
`resummation: "rgr_lrr_tr"`. This includes notebook LRR in fixed matching,
hard modulus/phase, and soft matrices before the cut product and signed DGLAP.
Both new modes default to fractional sharp-cut cell integration; `point` is
available for reference comparisons. See the companion kernel documents for
regulator defaults, scale guards, and the finite-cut matching limitation.

## Single-spacing mass subtraction

The `single_spacing_self_renormalization` strategy is stage-owned and independent
of the existing multi-spacing fit/remapping path. `_single_spacing_physics.py`
implements correlated replica fits and hybrid-ratio application;
`_single_spacing.py` publishes the mass artifact and diagnostics. A `parameter`
axis distinguishes the GeV-valued masses from multi-spacing `(a,z)` factors.
Application verifies the reference sample/grid fingerprint, ensemble, operator
scope and replica lineage before aligning independent jackknife groups.
The authored OPE points determine the result; the optional scan is diagnostic.
See `docs/single-spacing-self-renormalization.md` for the public contract and
`tests/unit/test_single_spacing_renormalization.py` for the physical invariants.

The single-spacing fit has no Gaussian-prior interface; its contract must not
inherit multi-spacing `priors`, `LambdaQCD_gev`, `d`, or `zR` parameters. Its
parameter-axis output is consumed only as `inputs.masses`; downstream Fourier
jobs consume the apply output. The public guide is included in the sdist by
`MANIFEST.in`, while implementation and kernel documents ship in the wheel.
The paper digitization benchmark is a repository-only research check, not a
production replica dataset or an end-to-end workflow regression.
