# GI CSK Extraction Workflow

**Inputs:** nonlocal and local two-point correlators at several $P^z$, rectangular Wilson loops, and the perturbative hard kernel $H$.

## How the CS kernel recipe builds a run

In [the CS kernel example](../examples/cs_kernel.json), `native_template` supplies
the run metadata, correlator fit defaults, Wilson-loop fit and application
settings, and Fourier defaults. When given a JSON file path, the builder
resolves it relative to the recipe.

For each requested transverse separation, the [CS kernel builder](../lamet_agent/cs_kernel.py)
creates one Wilson-loop fit and reuses it across momenta. It builds the
correlator, renormalization, and Fourier jobs once per distinct momentum at
that separation, then adds a soft-analysis job for each requested momentum
pair. For example, pairs `[[4, 5], [4, 6]]` share the same result at momentum 4.

This expansion is specific to `analysis="CS_kernel"`. Ordinary stage manifests
declare their jobs directly and can share settings through stage defaults.

## 1. Bare matrix element: one-/two-state fit

Form the correlator ratio $R(t)=C_2^{\mathrm{nonlocal}}(t)/C_2^{\mathrm{local}}(t)$ and fit it using

$$
\begin{aligned}
\text{One state:}\quad &R(t)=\Phi^0,\\
\text{Two states:}\quad &R(t)=\Phi^0\bigl(1+c\,e^{-\Delta E\,t}\bigr).
\end{aligned}
$$

The fitted $\Phi^0(z,b_\perp,P^z,L)$ is the bare ground-state matrix element.
The checked-in native example uses `wf_over_2pt` with one state; the two-state expression above describes an available fit form, not that example's default.

## 2. Wilson-loop fit and subtraction

For each transverse size $n_\perp=b_\perp/a$, fit the Wilson loop versus its longitudinal size $n_z$:

$$
W(n_\perp,n_z)=c_0\,e^{-E n_z}\bigl(1+c_1e^{-\Delta E_W n_z}\bigr).
$$

Evaluate the fit at $n_z=(2L+|z|)/a$ and subtract the Wilson-line divergence:

$$
\Phi^{\mathrm{WL}}(z,b_\perp,P^z,L)=
\frac{\Phi^0(z,b_\perp,P^z,L)}{\sqrt{W_{\mathrm{fit}}(b_\perp/a,(2L+|z|)/a)}}.
$$

Check large-$L$ saturation using a constant fit, $\Phi^{\mathrm{WL}}(L)=\Phi_\infty$; use the plateau value or a stable $L$. This is a physics check, not an automated step in the checked-in workflow, which uses its configured $L$. The current Wilson workflow applies $Z_O\sqrt{W_{\mathrm{fit}}}$ as one fixed central denominator. Its fit uncertainty is not propagated. The momentum-independent $Z_O$ factor cancels in a ratio at fixed $b_\perp$.

## 3. Large-$\lambda$ fit and extrapolation

In natural units, $\lambda=zP^z$. The code stores $z$ in fm and $P^z$ in GeV, so it evaluates $\lambda=z_{\rm fm}P^z_{\rm GeV}/(\hbar c)$ using the shared `HBAR_C_GEV_FM` in GeV fm. Fit the reliable positive-$\lambda$ tail ($\lambda\geq\lambda_L$) to

$$
\Phi_{\mathrm{tail}}(\lambda)=
\left[\frac{d_1}{(-i\lambda)^{n_1}}+
 e^{i\lambda}\frac{d_2}{(i\lambda)^{n_2}}\right]
 e^{-\lambda/\lambda_0},\qquad \lambda>0.
$$

**Our TMDWF convention:** both parts are even under $\lambda\to-\lambda$:

$$
\mathrm{Re}\Phi(-\lambda)=\mathrm{Re}\Phi(\lambda),\qquad
\mathrm{Im}\Phi(-\lambda)=\mathrm{Im}\Phi(\lambda).
$$

Extend the negative-$\lambda$ region by **even reflection of both parts**, not complex conjugation.
This is an explicit TMDWF convention. The native example selects `tmdwf_profile="pion_da_components"` for its tail model; that model choice does not identify a TMDWF with a DA and does not apply DA matching.

## 4. Fourier transform

Combine lattice points and the fitted tail to obtain

$$
\widetilde\Psi(x,b_\perp,P^z)
=\int_{-\infty}^{\infty}\frac{d\lambda}{2\pi}
 e^{i(x-1/2)\lambda}\Phi(\lambda,b_\perp,P^z)
=\frac{1}{\pi}\int_0^\infty d\lambda\,
 \cos\!\bigl[(x-1/2)\lambda\bigr]\Phi(\lambda,b_\perp,P^z).
$$

Keep the complex-valued result.

## 5. CSK with hard matching

For two hadron momenta $P_1^z$ and $P_2^z$, the current pair analysis computes, replica by replica,

$$
K(x,b_\perp,\mu;P_1^z,P_2^z)
=\frac{\ln|\widetilde\Psi_1|-\ln|\widetilde\Psi_2|
+i\,\operatorname{Arg}_{(-\pi,\pi]}(\widetilde\Psi_1\widetilde\Psi_2^*)}
{\ln(P_1^z/P_2^z)}
+\delta\gamma_{\rm uNLO}^{\rm GI}(x,b_\perp,\mu;P_1^z,P_2^z),
$$

Here $\widetilde\Psi_i=\widetilde\Psi(x,b_\perp,P_i^z)$. The data phase uses the principal argument independently for each replica; it is not unwrapped. The additive hard correction is the current `tmdwf_gi_unlo` prescription, not an arbitrary NLO hard kernel. Its `logarithm="expanded"` default and `logarithm="principal"` option apply to the hard coefficient and are distinct from the data-phase branch above. Equivalently, when $H_i$ denotes the multiplicative hard factor acting on the quasi distribution, this correction represents $\ln(H_2/H_1)/\ln(P_1^z/P_2^z)$ under the selected prescription.

Bootstrap statistical uncertainty propagates through paired quasi replicas. The Wilson-loop factor and $Z_O$ are fixed central values; their fit uncertainty is not propagated. Further physical-limit extrapolations and systematic variations are not included.
