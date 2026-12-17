# GPD Analysis Note

> 本文区分通用 GPD 工作流与 Q200 proton GI 示例。Q200 correlator analysis 使用公共 NonBreit `lsqfit` 并在拟合后做未极化 H/E 分解；示例和字段以当前仓库为准。
>
> 状态：**S0** 端到端完整；**S1** 通用接口可承载但缺专用实现/校验；**S2** 专用代码路径存在但缺数据/示例/集成测试；**S3** 未实现或被 contract/runtime 拒绝。
>
> 结论先行：GPD matching 仍受 kernel 范围和端到端物理验证限制。仓库有 Q200 proton GI 数据描述符和 manifest 示例；其 correlator analysis 使用公共 NonBreit 拟合，并在保留全部投影矩阵元后做 $\xi=0$ 的未极化 H/E 分解。

## 1. 结论与范围

### 1.1 本文范围

- observable：未极化的**夸克 GPD** $H(x,\xi,t)$，以及它在有限 $P_z$ 下的 quasi-GPD；
- 强子：当前 FT/tail 代码支持 **pion** 和 **nucleon 类**（`nucleon/proton/lambda/xi0`）；**kaon GPD 未实现**；
- 不包含：gluon GPD、极化 GPD 的专用 matching、$t$ 或 $\xi$ 的外推、多 $(\xi,t)$ 联合拟合、GPD sum rule 拟合。

### 1.2 一句话状态

| stage | 状态 | 一句话原因 |
|---|---|---|
| `correlator_analysis` | **S1** | 公共 NonBreit 拟合可结合 Q200 未极化 H/E 分解；一般多 $(\xi,t)$ GPD 拟合仍未实现 |
| `renormalization` | **S1** | Pion 使用 hybrid 分母，Q200 使用外部 RI/MOM 因子；单格距自重整化可使用零动量 PDF 参考 |
| `fourier_transform` | **S2** | Pion 使用 signed-z 和渐近尾部，Q200 使用 Backus–Gilbert |
| `matching` | **有限** | 未极化 GI $\gamma^t$：有限斜度 hybrid NLO、零斜度 hybrid PDF 系数、Q200 RI/MOM NLO |
| `extrapolation` | **S1** | 通用 $h_0(x)+\sum c_t(x)B_t$；固定 $(\xi,t)$，不能外推 $t/\xi$ |
| data | **有限** | 有 pion GI 和 Q200 proton GI descriptor/manifest 示例；覆盖范围不代表一般 GPD 数据集 |

> 这里的 S2 只表示“有代码路径但缺数据/端到端验证”，不表示 GPD matching 的物理完整性。

## 2. 输入、输出与跨 stage 契约

### 2.1 全局字段

```jsonc
"metadata": {
  "target_observable": "gpd",
  "parton": "quark"
}
```

- `target_observable` 是 **manifest 全局量**，不能在同一 manifest 混 GPD/PDF/DA。
- 当前 `metadata.parton` 只允许 `"quark"`；`gluon` 会在 validate 阶段被拒绝。
- 一般非前向拟合以 source/sink 动量各一条两点函数及三点函数为输入；Q200 descriptor 将多个 projector/current/flavor/direction 记录组合成拟合所需通道。
- `decompose_gpd` 要求 GI、未极化夸克和 `gt` 算符；普通矩阵元由 descriptor 传递极化、强子和规范信息。

### 2.2 数据流

```text
descriptor (2pt + 3pt)
  → correlator_analysis: h_B(z; P_i,P_f)
  → renormalization:      h_R(z; P_i,P_f)
  → fourier_transform:    F̃(x,ξ,t;P_z)
  → matching:             H(x,ξ,t;μ)
  → extrapolation:        H_0(x,ξ,t)
```

| 接口 | 写入者 | 读取者 | 关键内容 |
|---|---|---|---|
| `z` | descriptor / correlator | renorm / FT | 坐标空间分离；renorm 后单位为 fm |
| `source_momentum`,`sink_momentum` | descriptor | correlator/FT | 整数三元组；用于非前向与 $\xi,t$ |
| `current` | descriptor | correlator | 恰好 `kernel_operator,parton,renormalization_scheme` 三键 |
| `gfix`,`polarization`,`hadron` | descriptor selectors | FT | `GI/CG`、极化、强子类型 |
| `xi`,`t_gev2` | correlator analysis / FT | matching/extrap | CA 为拟合矩阵元写入非前向 GPD 运动学；FT 根据 descriptor 动量推导其输出运动学。 |
| `momentum_gev` | correlator | renorm/FT | 记录 longitudinal average momentum 约定；FT 会依 source/sink 动量重新推导 |
| `x` | FT | matching/extrap | 无量纲动量分数；FT 输出 `dims=["x"]` |
| `kernel_id` | matching | extrap | matching provenance；extrap 要求所有输入一致 |
| `resample` | 全链 | 全链 | leading 维；FT partner 只检查 ensemble/resample，不检查逐样本配对 |

### 2.3 descriptor 最低字段

3pt：

```jsonc
{
  "correlator_type": "three_point",
  "dims": ["configuration", "tsep", "tau", "z"],
  "coords": {"tsep": [...], "tau": [...], "z": [...]},
  "source_momentum": [0, 0, ni],
  "sink_momentum":   [0, 0, nf],
  "current": {
    "kernel_operator": "gt",
    "parton": "quark",
    "renormalization_scheme": "hybrid"
  },
  "selectors": {
    "gfix": "GI",
    "polarization": "unpolarized",
    "current_operator": "gt"
  },
  "source_sink_separation": null
}
```

2pt：`correlator_type="two_point"`、`dims=["configuration","t"]`、`current=null`，source/sink 分别匹配 3pt 的 $P_i,P_f$。

**关键限制：**

- 通用三点拟合输入使用 `tsep,tau,z`；Q200 descriptor 的多个 projector/current/flavor/direction 记录会在现有输入适配层组成拟合通道。
- 一般多 $(\xi,t)$ 或多 flow 数据仍按 job 分开处理；Q200 的多个通道记录对应同一组非前向运动学。
- `3pt_over_3pt`/`normalization` 要求 z 网格中**唯一**的 $z=0$。
- Q200 proton GI 有 descriptor 和 manifest 示例；本地合成/离线工作流测试不替代真实生产数值验证。

## 3. Correlator analysis

### 3.1 物理量与公式

GPD 定义（leading twist，$\Gamma=\gamma^+$）：

$$
F_\Gamma(x,\xi,t)
=\frac{1}{2}\int\frac{dz^-}{2\pi}\,
e^{ixP^+z^-}
\langle P_f|\bar\psi(-z^-/2)\Gamma\mathcal W_{z^-}\psi(z^-/2)|P_i\rangle .
$$

quasi-GPD：

$$
\widetilde F_\Gamma(x,\xi,t,P_z)
=\int\frac{dz}{2\pi}\,
e^{ixP_zz}
\langle P_f|\bar\psi(-z/2)\Gamma W_z\psi(z/2)|P_i\rangle .
$$

代码采用的运动学约定（`fourier_transform/_inspection.py`）：

$$
\xi=\frac{P_i^z-P_f^z}{P_i^z+P_f^z},\qquad
t=(E_f-E_i)^2-(\vec p_f-\vec p_i)^2,
$$

`t_energy_source="fit"` 使用拟合基态能量，`"pion_dispersion"` 用 $E^2=m_\pi^2+|\vec p|^2$ 标记运动学，Q200 用 `nucleon_mass_lattice` 给出的 $a m_N$。FT 优先沿用上游 `xi`、`t_gev2`。

> $\Delta=P_f-P_i$，因此纵向 quasi-skewness 为 $\xi_z=-\Delta_z/(2\bar P_z)$。横向转移动量可使 $\xi_z=0$ 时仍有 $Q^2=-t>0$。

2pt 谱模型：

$$
C_2^P(t)=\sum_n\frac{|z_n^P|^2}{2E_n^P}
\left(e^{-E_n^Pt}+e^{-E_n^P(T-t)}\right).
$$

非前向 3pt（`NonBreit`）：

$$
C_3^{P_iP_f}(t,\tau,z)=
\sum_{m,n}
\frac{z_n^f z_m^i}{4E_n^fE_m^i}
O^{fi}_{nm}(z)
e^{-E_n^f(t-\tau)}e^{-E_m^i\tau}.
$$

`NonBreit` 比值（代码 `physics.py`）：

$$
R(t,\tau,z)=
\frac{C_3^{P_iP_f}(t,\tau,z)}{C_2^{P_f}(t)}
\sqrt{
\frac{C_2^{P_i}(t-\tau)C_2^{P_f}(\tau)C_2^{P_f}(t)}
{C_2^{P_f}(t-\tau)C_2^{P_i}(\tau)C_2^{P_i}(t)}
}.
$$

发布的 bare matrix element 为

$$
h_B(z)=\frac{O^{fi}_{00}(z)}{2\sqrt{E_0^iE_0^f}}
\quad(\text{NonBreit}).
$$

`3pt_over_3pt` 的似然是

$$
R(z)=\frac{C_3(z)}{C_3(0)},\qquad h_B(0)\equiv1,
$$

它要求唯一 $z=0$，分母只取实部；输出是 $h_B(z)/h_B(0)$，不是完整的 GPD 归一化。

### 3.2 输入与输出

- 通用输入：source/sink 各一条 2pt 与一条 3pt；`fit_scope` 推荐 `["2pt+3pt_over_2pt"]` 或 `["2pt+3pt"]`；`fitting_form="NonBreit"`；`component="both"`。Q200 使用成组通道记录。
- 通用输出：`EnsembleData(dims=["z"], name="bare_matrix_element")`；GPD 的 `decompose_gpd` 输出保留 H/E、flavor、z 维度和对应运动学 attrs。
- GPD 拟合输出写入 `xi`/`t_gev2`；FT 按动量和自身能量约定重新计算输出运动学。
- GPD H/E 输出的 `momentum_gev` 按初末纵向动量的平均约定记录；FT 仍依据输入 source/sink 动量重算。

### 3.3 支持/拒绝

**支持：**

- `NonBreit` 双谱 + 两条 2pt 匹配；
- `2pt+3pt`、`2pt+3pt_over_2pt`、`3pt_over_3pt`；
- `component="both"` 的复矩阵元；
- 通用 `tune_z`/`nstate`/窗口扫描。

**缺口/限制：**

- Q200 的非前向投影矩阵元由公共 NonBreit `lsqfit` 拟合；`decompose_gpd` 在拟合后保留并分解通道样本。一般多 $(\xi,t)$ GPD 模型仍未实现。
- Q200 同一运动学点的多个通道由一个 correlator-analysis job 共同处理；不同 $(\xi,t)$ 或 flow 仍需拆 job。
- 通用三点拟合对象的维度是 `["tsep","tau","z"]`；Q200 原始通道 descriptor 使用其专用布局，并在输入适配层归一化。
- Q200 proton GI 有 descriptor 和 manifest；本地合成/离线工作流测试不替代真实生产数值验证。

**Owner：** GPD data **@Greyyy-HJC**；GPD analysis markdown **@DianjunZhao @faith1-lx**；通用 CA 代码没有单独 GPD owner。

### 3.4 最小验证

数据到位后：

- 用两条 2pt + 一条非前向 3pt，`fit_scope=["2pt+3pt_over_2pt"]`、`fitting_form="NonBreit"`、`component="both"`；
- 断言输出 `dims=["z"]`，且 attrs 的 source/sink 与 $P_i,P_f$ 一致；
- 用 `3pt_over_3pt` 时需要唯一 $z=0$，并检查 $h_B(0)=1$。

## 4. Renormalization

### 4.1 公式

external constant/ratio：

$$
h^R(z)=\frac{h^B(z)}{D(z)},\qquad
h^R(z)=\frac{h^B(z)}{h^B(0)}
\quad(\text{origin normalization}).
$$

external hybrid：

$$
h^R(z)=
\begin{cases}
h^B(z)/D(z), & |z|\le z_s,\\[1mm]
h^B(z)\big/\left[D(\pm z_s)\,
e^{(\Delta m+m_0)(|z|-z_s)/(\hbar c)}\right], & |z|>z_s.
\end{cases}
$$

self-renormalization（1D $z$）：

$$
\log M(z,a)=
k\frac{z/a}{\log(a\Lambda)}
+\frac{3C_F}{b_0}\log\frac{\log(1/(a\Lambda))}{\log(\mu/\Lambda)}
+\log\left(1+\frac{d}{\log(a\Lambda)}\right),
$$

$$
Z_R(z,a)=\exp\left[\log M(z,a)+f_1(z)\frac{a}{\hbar c}+m_0z\right],\qquad
h^R(z)=\frac{h^B(z)}{Z_R(z,a)}.
$$

### 4.2 现状

**可用：**

- external constant/ratio：对 1D $z$ 结果逐点相除；
- external hybrid：1D $z$，要求 $z_s$ 精确落在 z 网格；
- self-renorm fit/apply：1D $z$ 的坐标空间因子；
- `scheme="msbar"` 的 external 路径仍只是除外部给的因子并记录 `mu`，不调用 $Z_{\overline{\rm MS}}$ kernel，也不做 running。

**关键限制：**

- **没有 GPD 专用的 `z_msbar_gpd_*` kernel**；现有 renorm kernel 只有 `z_msbar_pdf_nlo`、`z_msbar_da_nlo`。
- `quark_gpd_gi_gt_hybrid_nlo` 是 **matching kernel**，签名 `kernel(x_out,x_in,*,momentum_gev,scale_gev,zs_fm,skewness,eps)`，不能当 renorm kernel 用。
- self-renorm 的 apply 只支持 `(sample,z)`；如果 target 带 $t,\xi,b_T$ 额外维度，会切错轴。
- self-renorm 的因子是 center fit，`n_sample=1`，不传播因子不确定度。
- `normalization=true` 要求唯一 $z=0$；`3pt_over_3pt` 已经把 $h(0)$ 设为 1，不能再重复归一化。

**Owner：** renorm 输出 `.nc` 结构 **@DianjunZhao**；self-renorm 扩展 **@YushanSu2022 @TheMillionTan**；GPD 专用因子/验证 **TBD**（issue #2 未指派）。

### 4.3 最小验证

- external constant/ratio，1D $z$，检查 `coord_unit="fm"` 与 `dims=["z"]`；
- hybrid：$z_s$ 在网格上、正负分支正确；
- self-renorm：只用 1D $z$ target，检查 factor provenance 和 `n_sample`。

## 5. Fourier transform

### 5.1 公式

GPD 的离散 FT：

$$
\widetilde F(y,\xi,t;P_z)=
\frac{P_z}{2\pi\hbar c}
\sum_z w_z\,e^{+iyP_zz/\hbar c}
H(z,\xi,t;P_z),
$$

均匀 z 网格取矩形全权重 $w_z=\Delta z$；非均匀网格取梯形权重。

非前向 GPD 的 phase transfer：

- `mid_at_0`：正、负流带相反相位，$h_\pm(z)\to e^{\pm i\Delta P_z z/(2\hbar c)}h_\pm(z)$；
- `barpsi_at_0`：不做相位转移，$h_\pm(z)\to h_\pm(z)$；
- `psi_at_0`：共轭并交换端点排序，$h_\pm(z)\to h^*_\mp(z)$（端点顺序由代码约定）。

显式传入 partner 并完成上述相位变换后，使用目标分支的共轭反射：

$$
H(-z)=H^*(z),
$$

在 $z=0$ 处组合两条流并取实部。若输入已测得正负 $z$，则直接使用测量值。Q200 的 BG 直接使用非负 $z$ 数据。

sector 投影（FT 之后）：

$$
F_{\rm sea}(x)=sF(-x),\quad
F_{\rm val}(x)=F(x)-sF(-x),\quad
F_{\rm sing}(x)=F(x)+sF(-x),
$$

其中 $s=+1$（helicity），否则 $s=-1$。

### 5.2 输入/输出

- 输入：以 fm 表示的 `z`，可以携带 `gpd` 和 `flavor` 维。普通非前向单边数据需要 source/sink 互换的 `hermitian_partner`。
- 输出：`z` 换成 `x`，保留分量、味道和运动学。`gpd_component="all"`、`gpd_flavor="all"` 保留输入中已有的分量，不创建新分量。
- `sector=full` 保留 signed $x$ 和复数；`sea/valence/singlet` 只保留请求的正 $x$ 网格。

### 5.3 支持/限制

**GPD 专用支持：**

- `target_observable="gpd"`、`phase_transfer_gpd`、`hermitian_partner`；
- signed-z completion、sector 投影；
- pion/nucleon GPD tail（LA/NLA）；
- issue #12 的 GPD asymptotics 已关闭，负 $z$ 的 $h(-z)=h^*(z)$ 约定已有测试。

**限制/风险：**

- `derive_conventions` 明确要求 `parton="quark"`；gluon GPD 不支持。
- 已测正负 $z$ 及满足对称条件的 Q200 H/E 输入有各自的处理路径。`gpd_min_zmin_fm` 只控制渐近尾部拟合，BG 不使用它。
- Q200 的 `q200_bg` 是 matching 引用的任务 ID。RI/MOM 已按 `conjugate=true` 对裸矩阵元取共轭；BG 的 `input_imag_sign=1` 保留重整化结果的虚部，正弦权重本身在 $x\geq0$ 取负号、在 $x<0$ 取正号。
- 使用 partner 时，负半轴由相位变换后的目标分支共轭得到。这一约定不能直接外推为任意运动学下的 crossing 关系。
- `xi` 和 $t$ 的约定见第 2 节；`xi` 的分子是 $p_i^z-p_f^z$。
- GPD tail 只支持 pion/nucleon 类；kaon 会 raise。
- `sector=sea/valence/singlet` 的 FT 投影可用，但把负 $x$ 丢掉后，后续 matching 不是完整卷积；matching 应优先 `sector=full`。

**Owner：** FT 结构与 completely leachable **@DianjunZhao**；GPD asymptotics **@YushanSu2022**（#12）；GPD 相位/partner 物理约定 **@DianjunZhao @faith1-lx**。

### 5.4 最小验证

- 非前向 GPD 提供 partner；检查 input/partner 的 source/sink 互换；
- 检查 `H(-z)=H^*(z)`、$z=0$ 对称化、`phase_transfer_gpd` 三种相位；
- 检查输出 `x` 网格、`gpd_completion_mode`、`xi/t_gev2` attrs；
- 用 `sector=full` 做 matching 前的默认安全路径。

## 6. Perturbative matching

### 6.1 公式

因子化：

$$
F(x,\xi,t,\mu)=
\int dy\,
C^{-1}\!\left(x,y,\xi,\frac{\mu}{P_z},z_sP_z\right)
\widetilde F(y,\xi,t,P_z)
+O(\alpha_s^2).
$$

有限斜度使用的 GPD kernel 是

```text
quark_gpd_gi_gt_hybrid_nlo
```

即 GI、$\gamma^t$、未极化夸克 GPD、hybrid、NLO。其 kernel 文档给出

$$
x_1=\xi+x,\quad x_2=\xi-x,\quad
y_1=\xi+y,\quad y_2=\xi-y,
$$

以及 $\mathrm{Si}[(x-y)z_sP_z]$ 的 hybrid 项和 column-wise plus prescription；完整系数见 `lamet_agent/kernels/quark_gpd_gi_gt_hybrid_nlo.md`。

### 6.2 输入/输出

- 输入：FT 的 `x` 网格、`momentum_gev`、`xi`、`mu`、`lc_x_ls` 以及方案参数（hybrid 使用 `zs_fm`）。
- 输出：matched distribution 保留 `x` 以及存在的 H/E、flavor 维；`kernel_id` 写入 attrs。
- 有限斜度 hybrid NLO 路径的选择条件：

```text
parton=quark, target_observable=gpd, gfix=gi,
kernel_operator=gt, renormalization_scheme=hybrid,
order=nlo, resummation=""
```

### 6.3 支持/限制

**支持：**

- `quark_gpd_gi_gt_hybrid_nlo.{py,md}` 存在，可被 `matching_kernel_id` 选中；
- `skewness`、`zs_fm` 可作为 kernel 参数；
- 通用 x 网格/矩阵应用框架。

**限制：**

- 只有有限斜度公式要求 $\xi\ne0$。当 $\xi=0$ 时，GI 未极化夸克 $\gamma^t$ 的 hybrid 任务调用同阶 PDF 系数，例如 `quark_pdf_gi_gt_hybrid_nlo`。这不改变输入 GPD 的 $t$ 或分量。
- `matching` 从上游读取 `xi`，若另传 `kernel_parameters.skewness` 则核对一致性。`id` 只标记任务，不选择 kernel。
- Q200 的 RI/MOM 路径要求 $\xi=0$、NLO、无重求和，使用 `quark_gpd_gi_gt_ri_mom_nlo`。输入为未做价夸克投影的 `u-d`，均匀网格须同时覆盖正负 $x$ 且不含零点。先在完整网格构造矩阵，再按 `lc_x_ls` 取输出行。
- RI/MOM 的 $P_z$ 和格距取自上游，目标尺度取自 `mu`；不要在 `kernel_parameters` 重设这些量。
- 这些 GPD kernel 只适用于未极化矢量输入。
- `sector=valence` 是投影后的价夸克通道，不能当作完整 signed-$x$ 分布。`u-d` 则是味组合，两者含义不同。
- 有限斜度 kernel 接受严格递增的非均匀输入网格，输入节点可包含 $\pm\xi$。输出网格须避开 $\pm\xi$，并满足 `epsilon2` 的距离约束。

**Owner：** GPD matching kernel **@YushanSu2022 @faith1-lx**（issue #5）；GPD `skewness`/符号约定由 kernel owner 与分析组确认。

### 6.4 最小验证

- 用 `sector=full` 的 FT 输出做 matching；
- 按 scheme、$\xi$、阶数核对 `kernel_id`；同输入、同网格的零斜度 hybrid NLO 两个任务应逐样本相等；
- 对有限斜度检查 `skewness == xi`、`x_in` 严格递增、`x_out` 避开 $\pm\xi$ 并满足 `epsilon2` 的距离约束；
- 检查输出 `x`/`kernel_id`/`mu`/`zs_fm` provenance。

## 7. Extrapolation 与 systematics

### 7.1 公式

代码是**联合线性拟合**，不是先拟合 $P_z$ 序列再取极限：

$$
h_i(x)=h_0(x)
+\sum_{t\in\text{x-independent}} c_tB_t(i)
+\sum_{t\in\text{x-dependent}} c_t(x)B_t(i).
$$

可用 basis：

$$
a,a^2,a^4,(aP_z)^2,(aP_z)^4,
e^{-m_\pi L},e^{-\sqrt2m_\pi L},
m_\pi^2-m_{\pi,\rm phys}^2,
m_\pi^4\log m_\pi^2-\dots,
P_z^{-2},P_z^{-4}.
$$

系统误差预算：

$$
\sigma_{\rm sys}^2=\sum_g\sigma_g^2,\qquad
\sigma_{\rm tot}^2=\sigma_{\rm stat}^2+\sigma_{\rm sys}^2.
$$

### 7.2 输入/输出

- 输入：多个固定 $(\xi,t)$ 的 matched `x` distribution；所有输入的 `x` 必须一致、`kernel_id` 相同；
- 输出：`h0(x)`（`dims=["x"]`），`physical_point` 标签由代码写死；
- 只拟合实部；若输入虚部不是数值零，会拒绝。

### 7.3 支持/限制

**支持：**

- 固定 $(\xi,t)$ 的 $x$ 依赖和 $P_z\to\infty$；
- $a\to0$、$m_\pi$、有限体积等 basis；
- x-independent/x-dependent 系数、`pdep_gev` 诊断、systematics budget。

**限制：**

- **没有 $\xi$ 或 $t$ 轴/basis**；每个 $(\xi,t)$ 必须单独 job；不能做 $t$-slope、$\xi$ 插值或 $t/\xi$ 外推。
- GPD paired-flow 的复数输出可能被 `atol=1e-12` 的实部检查拒绝；建议用前向单流或显式投影。
- `physical_point="continuum,infinite_momentum"` 无条件写入，即使没有选 $a$/$P_z$ 项；报告会过度声明。
- 自动 systematics 只覆盖 FT tail 和 matching scale；`zs` 组为空，没有 GPD 专用 $\xi,t$、$z_s$、极化分组。
- 没有 GPD extrapolation 的端到端数据/测试。

**Owner：** GPD extrapolation 的物理方案 **@DianjunZhao @faith1-lx**；通用 extrapolation 代码没有 GPD-specific owner；验证/正式审稿未指派。

### 7.4 最小验证

- 固定 $(\xi,t)$，至少 3 个 $P_z$；
- 所有输入 `x` 完全一致、`kernel_id` 一致；
- 检查输出 `h0(x)`、`physical_point` 是否与实际 basis 相符；
- 不把 $t$ 或 $\xi$ 当作本 stage 的外推轴。

## 8. 支持矩阵、最小验收与风险

### 8.1 支持矩阵

| 工作 | 状态 | 代码/数据证据 | Owner |
|---|---|---|---|
| GPD analysis markdown | ✅ 本文 | `notes/gpd.md` | @DianjunZhao @faith1-lx |
| GPD data | 有限 | pion GI 和 Q200 proton GI descriptor 与 manifest | @Greyyy-HJC |
| CA 非前向 quark 3pt | S1 | 公共 NonBreit `lsqfit`；Q200 `decompose_gpd` 后处理 | 分析组 |
| CA 多 $(\xi,t)$/双 flow | S3 | Q200 多通道单运动学已处理；一般多运动学仍缺 | 需扩展；TBD |
| renorm external constant/ratio | S1（1D z） | `renormalization/_apply.py` | TBD；输出结构 @DianjunZhao |
| renorm external hybrid | S1（1D z） | `renormalization/physics.py` | TBD |
| renorm MSbar | S1/名义 | 只除外部因子，无 running/kernel | TBD |
| renorm self GPD | 有限 | `single_spacing_self_renormalization` 可作用于同算符的未极化 GPD | @YushanSu2022 @TheMillionTan（扩展）；GPD 专用 TBD |
| FT GPD | S2 | `fourier_transform` GPD 分支/partner/phase/sector/tail；#12 | @DianjunZhao；asymptotics @YushanSu2022 |
| matching GPD | 有限 | 有限斜度 hybrid NLO、零斜度 hybrid PDF 系数和 RI/MOM NLO | @YushanSu2022 @faith1-lx |
| matching 其他方案/极化/阶数 | S3 | 不将零斜度 hybrid 的 PDF 阶数选项外推到有限斜度或其他极化 | @YushanSu2022 @faith1-lx（需扩展） |
| extrapolation GPD | S1 | 通用 `h0(x)+...`；固定 $(\xi,t)$ | 分析组；TBD |
| 验证/正式审稿 | 未指派 | 无 GPD 端到端测试 | TBD |

### 8.2 一般有限斜度数据的验收示例

1. 两条 2pt + 一条非前向 3pt，CA `fit_scope=["2pt+3pt_over_2pt"]`、`NonBreit`、`component="both"`；输出 `dims=["z"]`。
2. 做 forward/reverse 两条 flow，分别 renorm；external denominator 优先。
3. FT：`target_observable="gpd"`、`phase_transfer_gpd`、`sector="full"`；forward 作 `input`、reverse 作 `hermitian_partner`；输出 `dims=["x"]`。
4. matching：`order=nlo`、`mu`、`lc_x_ls`、`kernel_parameters={"skewness": xi}`；有限斜度下检查 `kernel_id == quark_gpd_gi_gt_hybrid_nlo`。
5. extrapolation：固定 `(xi,t)`，至少 3 个 $P_z$，所有输入 `x`/`kernel_id` 一致；输出 `h0(x)`。
6. 检查 `resample` 首维、z 的 fm 单位、`xi`/`t_gev2`/`kernel_id` provenance。

### 8.3 高风险点

1. **区分转移动量和斜度**：$\xi=0$ 可以同时有 $Q^2>0$。
2. **区分匹配方案**：零斜度的 hybrid PDF 系数不适用于 RI/MOM。
3. **检查相位和负半轴**：区分已测 signed-$z$、partner 补全与 BG，见第 5 节。
4. **检查能量来源**：Pion 的显示运动学可使用色散关系；Q200 使用 $am_N$。
5. **非 full sector matching 不完整**：先投影后丢负 $x$，不能直接做完整卷积；优先 `sector=full`。
6. **validate 通过 ≠ 能跑**：partner、gfix、polarization、kernel 参数、x 网格均匀性、$\pm\xi$ 冲突都在 runtime 才报。
7. **覆盖范围**：Pion 和 Q200 单系综示例不能证明多系综或任意 $\xi$ 的结果。

### 8.4 代码/公式索引

- `lamet_agent/manifest.py`：`target_observable`/`parton`
- `lamet_agent/stages/correlator_analysis/{contract.py,physics.py,_input.py,_scope.py}`
- `lamet_agent/stages/renormalization/{contract.py,_apply.py,physics.py,_plotting.py}`
- `lamet_agent/stages/fourier_transform/{contract.py,_inspection.py,physics.py}`
- `lamet_agent/stages/perturbative_matching/{contract.py,_inspection.py,physics.py}`
- `lamet_agent/kernels/quark_gpd_gi_gt_hybrid_nlo.{py,md}`
- `lamet_agent/stages/extrapolation/{contract.py,physics.py}`
- issue #2: <https://github.com/AI4LGT/lamet-agent/issues/2>
- issue #5: <https://github.com/AI4LGT/lamet-agent/issues/5>
- issue #12: <https://github.com/AI4LGT/lamet-agent/issues/12>

## Q200 proton GI workflow

The Q200 example uses `analysis_method: lsqfit` with a one-state NonBreit
joint fit of the two-point correlators and projected three-point ratios in
`correlator_analysis`. Its `decompose_gpd` option retains all projected
channels until forming the isovector H/E combinations, checks that they are
identifiable in each of the eight selected cases, and averages the equivalent
cases for each bootstrap replica. The phase settings are explicit in the
manifest and the coordinate-space output. This route supports the zero-skewness
asymmetric frame with $P_f^\perp=0$ and a longitudinal sink. Symmetric-frame
and general nonzero-$\xi$ H/E projections are not implemented. In the shared
fitter, `fitting_form: Breit` means $P_i=P_f$; it is not the equal-energy
nonforward Breit frame. The generic hybrid GPD path above has its own
conventions.

The raw Q200 descriptor identifies each vector current with its `gamma`
selector (`g0` through `g3`). Its `current.kernel_operator` may be null.
The H/E decomposition sets `kernel_operator="gt"` on the combined output
so matching can select the gamma-t kernel. An explicit incompatible operator
is rejected before fitting.

For every measured separation `n=z/a`, the projected-channel matrix and the
H/E weights use that same Wilson-line coordinate. Terms linear in `z` scale as
`n*a_s/hbar_c`; terms quadratic in `z` scale as `(n*a_s/hbar_c)^2`. In the
zero-skewness Lorentz-invariant definition, `H=A1` and
`E=-A1+2*A5+2*n*(a_s*Pz/hbar_c)*A6`; the `A6` weight is zero at `z=0` and grows with
the measured separation. The `standard` gamma0 projection also applies its
explicit `z` factors to the `A4`, `A6`, and `A8` terms.

After solving at both signed separations, combine the amplitudes as
$\bar A_k(z)=[A_k(+z)+s_k A_k(-z)^*]/2$, where $s=(+,-,+,-,+,-,+,-)$
(arXiv:2209.05373, Eq. B22). For example, the coefficient of $A_6$ in
$E$ reverses sign with $z$. Projecting $E$ separately at $+z$ and $-z$
and then conjugate averaging gives the same result. This check needs
nonzero separations; at the origin the term vanishes.

External RI′/MOM renormalization multiplies the optionally conjugated bare H/E
by the supplied complex Z. The example uses measured bare z/a through 20,
Z coverage through 18, and BG input through 9. The published matched artifact
records the incoming slash-p prescription, subtraction parameters in lattice
units, and the outgoing MS-bar scale in GeV. The BG default grid is even and
uniform. The example requests 300 nodes from -1.5 to 1.5. Output-window
selection leaves the full quasi-grid matching operator intact.

The standard manifest authors `zmax=9`, `xc_bg=1.505` and `rho=0.001`.
In a model-backed run, an unset `zmax` enables the Backus–Gilbert prompt,
which recommends one measured positive separation from aggregate
signal-to-error evidence. `xc_bg` and `rho` can be authored independently.
The final Review collects the four standard stage reports and the bounded
decomposition diagnostics. `lamet-agent run ... --offline` writes the
numerical Review using the same evidence and consistency checks.

Candidate reports retain the public `lsqfit` fit-quality diagnostics.
When specified, `pt2_windows_non_forward` supplies paired initial/final
two-point windows instead of the common `pt2_windows` candidates.
Candidate tuning uses `tune_z_values`; the selected fit is applied
across the full measured z grid before H/E decomposition.

The archived draw plan is the actual 100 × 269 integer matrix under
`bootstrap_index.indices` in `correlators/metadata.json`, applied to the
ordered `selections.Q200.configuration_ids`. The preparation script selects
each case's declared source and sink momenta from `selections.Q200.cases`,
keeps stout level 5, and labels both line directions by increasing |z|/a.
Pass `--use-archived-draws` to use the archived plan. The runner checks that
the retained IDs agree with the archived plan in order. The digest hashes the zero-based
draws as little-endian int64 in row order and travels with the artifacts.
A new seeded bootstrap and an archived bootstrap represent distinct plans.

For archival comparisons check the bare reference
`bare_matrix_elements/ETMC_L32T64_m260_Q200_bare_matrix_elements.h5` and the
five-column summaries under `x_dependence/`. Confirm selected cases, operator
and amplitude phases, conjugation, and summary column semantics first.
The archived x summaries use 301 nodes from -1.505 to 1.495. At the support
endpoint the BG interpolation retains the zero-padded row from the reference
coefficient grid.
