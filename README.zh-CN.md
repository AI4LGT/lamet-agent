# lamet-agent

<p align="right">
  <a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/lamet-agent-demo.gif" alt="lamet-agent 演示" width="800" />
</p>

`lamet-agent` 是一个 Python-first 框架，用于构建可复现的**大动量有效理论**（**La**rge **M**omentum **E**ffective **T**heory，LaMET）和格点 QCD 分析工作流。

## 快速开始

本机需要已登录的 Codex CLI。Codex 不使用
`--api-key-file`。

```bash
git clone https://github.com/AI4LGT/lamet-agent.git && cd lamet-agent
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install --upgrade pip && python3 -m pip install -e ".[codex]"
```

请使用百度网盘下载原始数据，链接为：https://pan.baidu.com/s/1I31_YJMbrkmShYgDRsXGtw?pwd=AI4L
。请自行解压缩 data_lamet_agent.zip 包，进入该目录后解压缩 data_pion_pdf_cg.zip 包。
最后将文件夹 data_pion_pdf_cg 和文件 plot_pion_pdf_compare.py 放入 lamet-agent 根目录下。
```bash
lamet-agent run examples/pion_pdf_cg_manifest.json \
  --provider codex --model gpt-5.6-luna
```

如需将本次运行结果与参考结果进行比较：

```bash
python plot_pion_pdf_compare.py
```

也可以使用 `uv` 创建环境并安装：

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[codex]"
```

### 其他提供商

API 提供商（`openai`、`anthropic`、`google`、`xai`、`deepseek`，或自定义的兼容 OpenAI 的 HTTP(S) URL）需要执行 `python3 -m pip install -e .`（不使用 `[codex]` extra），并通过 `--api-key-file` 或相应提供商的环境变量提供密钥。详情参见[提供商和模型](#提供商和模型)。

```bash
lamet-agent run examples/pion_pdf_cg_manifest.json \
  --provider openai --model gpt-5.6-luna \
  --api-key-file api.key
```

### Manifest 示例

| Manifest 或 recipe                           | 工作流                                                         | 数据参考                                                                                     |
| -------------------------------------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `examples/pion_pdf_cg_manifest.json`         | Coulomb-gauge pion PDF，使用最小二乘关联函数分析。              | [data_pion_pdf_cg.zip](https://pan.baidu.com/s/1I31_YJMbrkmShYgDRsXGtw?pwd=AI4L)[^1]         |
| `examples/pion_pdf_cg_lanczos_manifest.json` | Coulomb-gauge pion PDF，使用 nested-bootstrap Lanczos 分析。    | [data_pion_pdf_cg.zip](https://pan.baidu.com/s/1I31_YJMbrkmShYgDRsXGtw?pwd=AI4L)[^1]         |
| `examples/pion_pdf_gi_manifest.json`         | Gauge-invariant pion PDF。                                     | [data_pion_pdf_gi.zip](https://pan.baidu.com/s/1I31_YJMbrkmShYgDRsXGtw?pwd=AI4L)[^1]         |
| `examples/pion_da_gi_manifest.json`          | Gauge-invariant pion DA，包含系统学变体。                       | [data_pion_da_gi.zip](https://pan.baidu.com/s/1I31_YJMbrkmShYgDRsXGtw?pwd=AI4L)[^2]          |
| `examples/kaon_da_gi_manifest.json`          | Gauge-invariant kaon DA，包含系统学变体。                       | [data_kaon_da_gi.zip](https://pan.baidu.com/s/1I31_YJMbrkmShYgDRsXGtw?pwd=AI4L)[^2]          |
| `examples/c32p23_native_p4_p1_2_b1.json`     | C32P23 bootstrap TMDWF：关联函数、重整化和 Fourier stages。     | 外部 C32P23 数据；见 `notes/cs_kernel_gi.md`。 |
| `examples/cs_kernel.json`                    | 使用 native pipeline 和 pairwise soft analysis 的 C32P23 GI CSK recipe。 | 外部 C32P23 bootstrap HDF5。 |

这些 zip 都在[百度网盘](https://pan.baidu.com/s/1I31_YJMbrkmShYgDRsXGtw?pwd=AI4L)的 `data_lamet_agent.zip` 里。请选择与该 manifest 所使用的 `data_*` 目录相匹配的 zip 文件（`data_pion_pdf_cg`、`data_pion_pdf_gi`、`data_pion_da_gi`、`data_kaon_da_gi`）。

[^1]: Xiang Gao, Wei-Yang Liu, and Yong Zhao, [*Parton Distributions from Boosted Fields in the Coulomb Gauge*](https://arxiv.org/pdf/2306.14960), arXiv:2306.14960.
[^2]: Jun Hua et al., [*Pion and Kaon Distribution Amplitudes from Lattice QCD*](https://arxiv.org/pdf/2201.09173), arXiv:2201.09173.

## 命令行

`lamet-agent` 和 `python -m lamet_agent` 提供相同的接口：

```text
lamet-agent {validate,plan,run} ...
```

### 验证

```bash
lamet-agent validate MANIFEST
```

Validate 读取 JSON5 或 YAML manifest，并且不与 LLM 通信。它检查 manifest envelope、stage contract、systematics 声明、job DAG、路径、关联函数 descriptor 和 kernel 参数。

### 规划

```bash
lamet-agent plan MANIFEST \
  --provider PROVIDER \
  [--model MODEL] \
  [--api-key-file FILE] \
  [--output FILE | --in-place]
```

Plan 通过与 LLM 进行交互式对话来补全不完整的 manifest。它会验证提议的修改，并给出最终的自然语言摘要，供用户明确确认。

选项：

- `--provider`：已注册的提供商名称，或兼容 OpenAI 的 HTTP(S) URL；
- `--model`：模型 ID；省略或不可用时会提示选择；
- `--api-key-file`：只包含 API key 的文本文件；
- `--output`：输出路径；
- `--in-place`：在用户明确接受后覆盖源文件。

`--output` 与 `--in-place` 互斥。规划后的输出必须与源 manifest 位于同一目录，以保持相对输入路径的含义不变。
如果两者都未设置，Plan 会先询问输出文件名，并相对于源 manifest 所在目录解析。终端将该目录显示为相对于当前工作目录的固定前缀。只有文件名可以编辑，预填为 `<manifest>.planned.json`，YAML 输入则沿用源文件的 `.yaml` 或 `.yml` 后缀；
可以修改，或按 Enter 接受。清空输入即原地保存；在纯文本模式下，空输入同样选择原地保存。任何指向源文件的输出都需要单独确认是否覆盖（默认为否），包括 `--in-place`。
保存仍需要最终确认。

终端控制命令包括 `/show`、`/issues`、`/undo`、`/edit`、`/save`、`/help` 和 `/quit`。`Enter` 提交，`Shift+Enter` 插入换行，`Ctrl+C` 取消。

独立运行 Plan 时，会写入已接受的 manifest，然后退出，不会执行分析 stages。
Plan 默认不保存 LLM transcripts。向 `plan` 或 `run` 传入 `--plan-log-dir DIRECTORY` 即可启用。该目录相对于 CLI 工作目录解析；每次 Plan 会话都会得到一个以 manifest 名称和时间戳命名的子目录。
界面会打印 transcript 的相对路径。它记录 requests、responses、被拒绝的回复、失败原因和耗时，并且不会覆盖先前的会话。

### 运行

```bash
lamet-agent run MANIFEST \
  --provider PROVIDER \
  [--model MODEL] \
  [--api-key-file FILE] \
  [--progress {auto,stage,job,none}]
```

Run 在执行数值 stages 前先进行验证。如果验证失败，它会使用所选提供商进入 Plan。用户接受修复后的有效 manifest 后，数值执行将自动继续。

默认进度模式为 `auto`：

- `auto`：声明了 systematics 时显示 stage-level job progress；否则进度由各数值 job 自行管理；
- `stage`：每个 stage 显示一个 job 计数器；
- `job`：显示特定 stage 的数值进度；
- `none`：禁用进度条。

### 提供商和模型

#### Codex CLI

`codex` 提供商使用可选的 `openai-codex>=0.147` 包以及当前机器上缓存的 Codex 登录状态。它不使用 API key。`--model` 是可选项；可用模型从 Codex app server 发现。

#### 兼容 OpenAI 的 API

已注册的 API 提供商包括 `openai`、`anthropic`、`google`、`xai` 和 `deepseek`。每个提供商都从 `--api-key-file` 或相应环境变量中读取 API key：

| 提供商    | 环境变量            |
| --------- | ------------------- |
| OpenAI    | `OPENAI_API_KEY`    |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google    | `GOOGLE_API_KEY`    |
| xAI       | `XAI_API_KEY`       |
| DeepSeek  | `DEEPSEEK_API_KEY`  |

所有提供商都会在选择前发现可用模型：API 提供商使用 `/models`，Codex 使用 app-server 的 `model/list`，Claude Code 使用 SDK server 的初始化清单（包括别名和已解析的 model ID）。省略 `--model`，或提供一个不可用的 ID，即可在共用界面中按编号或名称选择模型。即使只有一个可用模型，也不会自动选定。库的调用方可以向 `create_backend` 传入 `select_model` 回调；如果没有该回调，缺失或不可用的模型会报错并列出可用选项。也可以直接把兼容 OpenAI 的 HTTP(S) base URL 作为提供商传入。

## 核心思想

manifest 包含运行元数据以及按顺序排列的 stage job 列表映射。Job id 构成一个 DAG：关联函数 jobs 选择原始记录，后续 jobs 通过 `target`、`denominator`、`input` 和 `quasi` 等按角色命名的 inputs 使用先前输出。

预期的 agent 行为：

- 在执行数值计算前验证完整的已编写工作流。
- 参数确定后，以确定性方式运行数值 stages。
- 仅在工作流需要 fit 或区间建议时咨询 LLM。
- 写出中间 NetCDF 数据、诊断信息、图和 stage reports，使完整分析路径可以检查。
- 基于数值证据、一致性检查和选定文献完成最终 Review。

已实现的 stage families 通常按以下顺序编写：

1. `correlator_analysis`
2. `renormalization`
3. `fourier_transform`
4. `soft_analysis`（TMD）
5. `matching`
6. `extrapolation`
7. `review`

部分工作流可以省略不需要的 stages。`stages` 下各键的顺序就是执行顺序；不存在单独的 `metadata.stages` 列表。

Matching 的 Python 包、manifest 和 systematics key，以及新运行的产物目录均使用 `matching`。
已有 manifest 需要将 `perturbative_matching` 改为 `matching`；旧标识不再受支持。

Soft Analysis 支持从 quasi-TMDWF 和四夸克 form factor 提取 CS kernel 与 intrinsic
soft function；matching 再结合这些结果输出 TMDWF 和 TMDPDF。混合分析使用
`target_observable: "tmd"`，由每个 job 声明具体 observable。空的
`soft_analysis.jobs` 仍可用于占位，不生成产物。

`examples/pion_tmd_cg_manifest.json` 从 `data_pion_tmd_cg` 的原始 correlator 出发，
定义使用 NLL 系数、包含 **516 个数值 jobs** 的完整链路及最终 Review，输出统计误差。
PDF 的 P3/P4/P5 均显式设置 Fourier `projection="real_even"`，
只让矩阵元实部通过 `Re(h) cos(x P z)` 贡献到 Fourier，统一输出 valence sector。
数据包中的 quasi、matching 的 x 分布、横向 PDF 曲线及论文导出结果采用一致的实部约定。
参考 x 分布由原分析仓库输入计算，中心值与误差均通过 153 个横向参考点的核对。
NLL 的 soft 显式采用参考的未做 hard 修正的比值 CS 演化、源 WF 动量的
Sudakov kernel、40 个端点肩部拟合点、100 个中央插值点，以及
`reference_cs_diagonal` 拟合权重。该选项只改变端点拟合的协方差度量，
最终误差仍逐 replica 传播原始关联，不重新生成独立 CS 样本。
NLL 示例显式选择 `infrared_policy="reference_quad"`，用于复现并诊断历史积分；
穿越耦合 pole 的数值返回会记录警告，不能据此宣称红外积分受控。
另可显式选择带尺度下限的 `freeze`，默认 `error` 会拒绝穿越 pole。
示例通过[统一 prior 接口](docs/fit-priors.md)显式指定 Gaussian prior，
每个 jackknife 拟合复用原始 prior，并显式指定与数据包中间结果对应的历史逐 z WF 时间窗。
所有 ensemble 格距保持 `0.06 fm`；off-axis 信息由动量向量和分离方向描述。
配置组内共享 leave-one-out 样本，独立组以分块 jackknife 传播误差，保留共享因子的关联。
此前固定阶 NLO 原始数据验证已完成全部 516 个数值 jobs 和科学 Review，
并补做锁定本地 v5 论文的审查。
FF 低 Q、soft 动量依赖和大横向距离误差仍是明确保留的限制。
此前 bootstrap 在 `bT/a=18` 的对数定义域问题作为历史诊断保留。
归一化约定、输出范围及逐 stage 调试方法见 [TMD 分析说明](notes/tmd-analysis.md)。
与 `data_pion_tmd_cg` 原始保存结果的逐阶段对照及 NLL 限制见
[参考结果比较](docs/tmd-reference-comparison.md)。

架构、文件所有权和贡献者工作流记录在 [`DEVELOPMENT.md`](DEVELOPMENT.md) 中。

### Intrinsic soft function 的 Sudakov kernel

可直接调用 `lamet_agent.kernels.tmd.coefficients.form_factor_kernel` 计算
双变量系数 `H_F(x1, x2)`，支持 `order="nlo"` 和论文树级边界约定的
`order="nll"` 重求和，以及包含一圈匹配边界的 `order="nnll"`
（Collins–Rogers，arXiv:1705.07167）。输入采用 NumPy 广播规则，二维网格传入
`x[:, None]` 和 `y[None, :]`。公式、调用示例和 NLL/NNLL 低尺度选项见
[Sudakov kernel 说明](lamet_agent/kernels/tmd/sudakov.md)。该数值接口可独立使用，
Soft Analysis 的 intrinsic-soft 积分也使用同一系数。

## 中间数据（NetCDF）

stage 之间传递的数值 artifacts 存储为 NetCDF 文件。每个 array 都具有：

- 最前面的 `resample` 维度；
- 一种采样模式：`raw`、`jackknife`、`bootstrap` 或 `gvar`；
- `t`、`tsep`、`tau`、`z`、`x`、`a` 或 momentum 等物理维度和坐标；
- 以 attributes 形式存储的 ensemble 和 stage provenance。

Job 也可以使用外部 `{ "file": ".../output.nc" }` artifact 作为输入。

典型的每个 job 文件包括：

| 文件                  | 用途                                             |
| --------------------- | ------------------------------------------------ |
| `output.nc`           | 携带 samples 的主要数值结果。                    |
| `summary.json`        | 决策、诊断信息和已声明的 artifacts。             |
| `llm_transcript.md`   | 适用时记录 LLM requests 和 responses。           |
| `diagnostics/*`       | 候选表和数值诊断。                               |
| `plots/*`             | PDF/SVG 结果和 fit-quality 图。                  |

stage 目录还会获得汇总的 `report.md`；job 目录不写 report 文件。Review 会写出最终的 `review.md`、`review_bundle.json` 以及一致性/文献证据。

### 不依赖 lamet-agent 检查或读取数据

NetCDF 是自描述格式，可以使用 `ncdump`、Panoply 或 xarray 检查：

```python
import xarray as xr

array = xr.load_dataarray("output.nc", auto_complex=True)
print(array.dims)
print(array.coords)
print(array.attrs)
```

第一维始终是 `resample`；其余维度描述相应 stage report 中记录的物理布局。

## Manifest 示例

Manifest、分析配方、关联函数 descriptor 和自定义文献目录都优先按 YAML 读取，解析失败时回退到 JSON5，读取格式与文件后缀无关。JSON5 支持 `//` 行注释、`/* … */` 块注释和尾逗号。内置文献库及其维护脚本使用标准 JSON。

Plan 向模型发送完整的紧凑 YAML manifest，自动用锚点和别名压缩重复的配置和校验规则。

Plan 按输出文件名选择编辑和保存格式。`.yaml` 和 `.yml` 输出 YAML，其他后缀输出 JSON。例如，即使输入为 JSON，指定 `--output pion.planned.yaml` 也会写出 YAML。保存时会重新排版并移除注释。YAML 中可以用锚点让多个 job 共享配置，如下方片段所示。数字键（如 `"0"`）和日期形式的字符串要加引号。

```yaml
jobs:
  - id: ca_p0
    pt2_windows: &windows [{tmin: 4, tmax: 12}]
  - id: ca_p5
    pt2_windows: *windows
```

下面用 JSON 展示 manifest 的整体结构。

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

三个顶层 objects 分别是：

- `metadata`：全局运行路径、target identity、重采样、误差、seed 和 worker 数量；
- `stages`：有序的 stage/job graph；
- `systematics`：可选的、由 stage 所有的变体声明。

每个 stage 包含共享的 `defaults` 和有序的 `jobs` 列表。一个 job 包含全局 `id`、按角色命名的 `inputs`，以及直接写在 job 上的参数覆盖。Stage defaults 填充 job 中省略的字段；显式 job 值仍具有最高优先级。

输入值可以是：

- 先前 job 的 id；
- `{ "file": "path/to/output.nc" }`；
- `{ "json": "descriptor.json", "id": "correlator_record" }`；
- receiving contract 允许的数值常量；
- receiving role 允许多个来源时使用的有序列表。

对于使用 descriptor 记录的关联函数输入，请参阅[标准关联函数 HDF5 格式](#标准关联函数-hdf5-格式)中的输入文件约定。

关联函数拟合、自重整化拟合和外推拟合支持按参数名配置 gvar 字符串先验（如 `"priors": {"E0": "0.3(0.1)"}`）。缺项沿用原有默认值，多余项忽略。各模型的参数名、单位、重采样先验模式和完整两点拟合示例见[可配置拟合先验](docs/fit-priors.md)。

未知字段、无效选项、损坏的 input roles、重复 id、向前 job 引用、缺失路径以及跨参数不一致都会被拒绝。

全局运行 metadata 字段包括：

- 必填：`run_id`、`root_directory`、`artifacts_directory`、`random_seed`、`workers`、`target_observable`、`resample_mode`、`sample_error_mode` 和 `bin_size`；
- `parton`，当前为 `quark`，默认值也是该值；
- `samples`，仅在 bootstrap 模式下必填；
- `parameter_recommendation_retries`，默认为每个 job 额外尝试一次。

`target_observable` 接受 `pdf`、`da`、`gpd` 和 `tmd`。`sample_error_mode` 接受 `covariance`、`variance` 以及仅用于 bootstrap 的 `one_sigma`。

目前 Fourier、matching 和 extrapolation 支持系统学变体。这些变体会在执行前展开为具体 jobs，并保存到 `resolved_manifest.json`。

## 标准关联函数 HDF5 格式

关联函数 jobs 按 ID 从 descriptor 中选择记录。YAML 和 JSON5 格式的 descriptor 都通过 `json` 字段指定路径。

```json
{"json": "examples/pion_pdf_cg_correlators.json", "id": "p5_3pt"}
```

### Descriptor 示例

下面这个完整示例定义了一个两点关联函数：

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

`path` 给出相对于 descriptor 文件的 HDF5 文件位置；`dataset` 给出其中 array 的位置：

```text
pion_2pt.h5
└── g5
    └── g5
        └── PX5PY0PZ0     dataset, shape (4, 109)
```

叶节点 axes 为 `(t, configuration)`，与 `dataset_dims` 的声明一致。

### Dataset 路径和维度

`dims` 以 `configuration` 开头，而 `coords` 提供其他所有 axes。`dataset_dims` 给出每个 HDF5 叶节点中存储的 axis 顺序。`dataset` template 可以将 coordinate values 放入 HDF5 路径：

```json
{
  "dataset": "g5/g5/gT_nonlocal/PX5PY0PZ0/tsep{tsep}/bT0/bz{z}",
  "dataset_dims": ["tau", "configuration"],
  "dims": ["configuration", "tsep", "tau", "z"],
  "coords": {"tsep": [8, 10, 12], "tau": [0, 1, 2, 3], "z": [0, 1, 2]}
}
```

它会将 `tsep` 和 `z` 展开到不同的叶节点：

```text
pion_3pt.h5
└── g5/g5/gT_nonlocal/PX5PY0PZ0
    ├── tsep8/bT0/{bz0,bz1,bz2}
    ├── tsep10/bT0/{bz0,bz1,bz2}
    └── tsep12/bT0/{bz0,bz1,bz2}
```

每个 `bz*` 叶节点存储 `(tau, configuration)`。组装后的输出顺序为 `(configuration, tsep, tau, z)`。group 名称本身不受限制；只有 `dataset` template 定义层级结构。

### 关联函数类型

| 类型          | 常见维度                      | 附加要求                                                                                  |
| ------------- | ----------------------------- | ----------------------------------------------------------------------------------------- |
| `two_point`   | `configuration, t`            | `current` 必须为 `null`。                                                                 |
| `three_point` | `configuration, tsep, tau, z` | 必须提供 `current`；应提供 `tsep` 维度或设置 `source_sink_separation`。                    |
| `qda`         | `configuration, t, z`         | 必须提供 `current`。                                                                      |

动量是整数三元组。非 null 的 `current` 恰好包含 `kernel_operator`、`parton` 和 `renormalization_scheme`。descriptor 是所有 coordinates 和 provenance fields 的权威来源。同一 job 中选定的 records 必须具有相同的 ensemble 和 configuration count。

完整 descriptors 参见 `examples/pion_pdf_cg_correlators.json` 和 `examples/pion_da_gi_correlators.json`。

## 开发

使用 uv 或 pip 安装开发依赖：

```bash
uv pip install -e ".[dev]"
# or
python -m pip install -e ".[dev]"
```

架构、文件所有权、测试和贡献者工作流记录在 [`DEVELOPMENT.md`](DEVELOPMENT.md) 中。

## 引用

如果本工作对你的研究有帮助，请参考以下文本致谢 “We acknowledge the use of LaMET-Agent to assist with preliminary data analysis and result validation in this work.” 并引用：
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

## 相关链接

- [LQCD_Master](https://github.com/sjtu-sai-agents/LQCD_Master)（[arXiv:2607.15001](https://arxiv.org/abs/2607.15001)）
