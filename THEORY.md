# Geometry vs. Competence Threshold — Formal Framework

This document fixes precise definitions and proves the statements that the
experiments in `REPORT.md` test. Everything here is self-contained; the only
background is Kantorovich–Rubinstein duality on $\mathbb{R}^d$.

---

## 1. Setup

**Objects.** Input space $\mathcal X=\mathbb R^d$, output space $\mathbb R^m$.
Expert $f:\mathcal X\to\mathbb R^m$, target $y:\mathcal X\to\mathbb R^m$, static
fallback $s:\mathcal X\to\mathbb R^m$. Errors
$$e(x):=\|f(x)-y(x)\|_2,\qquad e_s(x):=\|s(x)-y(x)\|_2 .$$

**Data.** Reference (calibration) measure $\mu_{\rm ref}\in\mathcal P_1(\mathcal X)$
with i.i.d. *labelled* sample $(X_i,Y_i)_{i\le n}$, $Y_i=y(X_i)$. Stream measures
$\mu\in\mathcal P_1(\mathcal X)$ observed *unlabelled*. Write
$\bar e_{\rm ref}:=\mathbb E_{\mu_{\rm ref}}[e]$.

**Gate.** A (per-sample) gate is $g:\mathcal X\to\{0,1\}$; the gated predictor is
$\hat y_g(x)=g(x)f(x)+(1-g(x))s(x)$. A per-stream gate is the special case
$g\equiv D\in\{0,1\}$. Coverage $c_g:=\mathbb E_\mu[g]$.

**Utility and advantage.** $u(e):=e^{-\alpha e}$, $\alpha>0$. Define
$e_{\rm active},e_{\rm static}$ as the *utility-equivalent* errors on the covered
region, i.e. $e^{-\alpha e_{\rm active}}:=\mathbb E_\mu[u(e)\mid g=1]$ and likewise
for $e_{\rm static}$ with $e_s$. Then the gated system's utility minus the static
baseline's utility is exactly
$$\boxed{\;\Delta_g \;=\; c_g\big(e^{-\alpha e_{\rm active}}-e^{-\alpha e_{\rm static}}\big)
\;=\;\mathbb E_\mu\!\big[(u(e)-u(e_s))\,g\big].\;}$$
(The prompt's surface $c_{\rm ReLo}e^{-\alpha e_{\rm active}}-e^{-\alpha e_{\rm static}}$
differs by the term $(1-c_g)e^{-\alpha e_{\rm static}}$; all conclusions below concern
$e_{\rm active}$, $c_g$ and the false-positive/false-negative structure of $g$, which
are convention-independent. We use the fallback form because it has a clean oracle.)

**Oracle and gap.** $g^\star(x):=\mathbb 1[e(x)\le e_s(x)]$ maximises $\Delta_g$;
$\Delta^\star:=\mathbb E_\mu[(u(e)-u(e_s))^+]\ge0$. The **gap** of policy $\pi$ is
$G_\pi:=\Delta^\star-\Delta_\pi\ge0$.

**$\varepsilon$-competence.** A stream is $\varepsilon$-competent iff
$\mathbb E_\mu[e]\le\bar e_{\rm ref}+\varepsilon$. A gate that outputs $D=1$ on an
incompetent stream commits a **false negative (FN)**; $D=0$ on a competent stream
is a **false positive (FP)**.

**Distances.** $W_1(\mu,\nu)$ = Euclidean Wasserstein-1. For a ground cost
$c:\mathcal X\times\mathcal X\to\mathbb R_{\ge0}$,
$\mathcal W_c(\mu,\nu):=\inf_{\pi\in\Pi(\mu,\nu)}\mathbb E_\pi[c(X,X')]$.
Two sensitivity costs are studied:
$$c^{\rm sec}_f(x,x'):=\|f(x)-f(x')\|_2 \quad(\text{secant}),\qquad
c^{\rm loc}_f(x,x'):=\|J_f(x)(x-x')\|_2 \quad(\text{local linearisation}).$$

**Gating policies.** With thresholds $\tau_W,\tau_c,\tau_e$ and trigger level $K^\star$:

| policy | decision |
|---|---|
| Euclid | $D=\mathbb 1[W_1(\mu,\mu_{\rm ref})\le\tau_W]$ |
| Sens | $D=\mathbb 1[\mathcal W_{c_f}(\mu,\mu_{\rm ref})\le\tau_c]$ |
| Hybrid | $D=\mathbb 1[W_1\le\tau_W]$, then per sample $g(x)=\mathbb 1[\hat K(x)\le K^\star\ \text{or}\ \hat e(x)\le\tau_e]$ |
| Oracle | $g=g^\star$ |

Here $\hat K(x):=\|\nabla f(x)\|_2$ (operator norm of the Jacobian) and $\hat e(x)$ is
the residual obtained from a functional check (costs one label-equivalent query).

---

## 2. The geometric certificate and its sharp constant

**Theorem 1 (KR certificate; sharp).** *Let $e$ be $K$-Lipschitz on a convex set
containing $\mathrm{supp}\,\mu\cup\mathrm{supp}\,\mu_{\rm ref}$. Then*
$|\mathbb E_\mu[e]-\bar e_{\rm ref}|\le K\,W_1(\mu,\mu_{\rm ref})$. *Consequently
$W_1\le\tau_W$ and $K\tau_W\le\varepsilon$ imply $\varepsilon$-competence. The constant
is sharp: if $K$ is the Lipschitz constant of $e$ on that set then for every
$K'<K$ there is $\mu$ with $\mathbb E_\mu[e]-\bar e_{\rm ref}>K'W_1(\mu,\mu_{\rm ref})$.*

*Proof.* Coupling proof: for any $\pi\in\Pi(\mu,\mu_{\rm ref})$,
$\mathbb E_\mu[e]-\bar e_{\rm ref}=\mathbb E_\pi[e(X)-e(X')]\le K\,\mathbb E_\pi\|X-X'\|$;
take the infimum. Sharpness: pick $x,x'$ where the local ratio is within $\delta$ of $K$,
$\mu_{\rm ref}=\delta_x$, $\mu=\delta_{x'}$. $\square$

For non-Lipschitz $e$ the right object is a stream-class-dependent constant.

**Proposition 1.1 (sharp constant depends on the stream class).** *For a family
$\mathcal M\ni\mu_{\rm ref}$ define*
$$K^\star(\mathcal M):=\sup_{\mu\in\mathcal M}\frac{(\mathbb E_\mu[e]-\bar e_{\rm ref})^+}{W_1(\mu,\mu_{\rm ref})}\in[0,\infty].$$
*Then $\tau_W=\varepsilon/K^\star(\mathcal M)$ is the largest threshold for which the
Euclid gate has no FN on $\mathcal M$.* (Immediate from the definition.)

**Proposition 1.2 (jump modulus).** *Let $e$ have a jump of height $J$ across a
codimension-1 hypersurface $\Gamma$ and otherwise be $K_0$-Lipschitz; let $\mu_{\rm ref}$
have density $p$ with $p_\Gamma:=\int_\Gamma p\,\mathrm d\sigma>0$.*
*(a) Translation class $\mathcal M_{\rm tr}=\{\mu_{\rm ref}(\cdot-\rho v)\}$:*
$K^\star(\mathcal M_{\rm tr})\le K_0+J\,p_\Gamma\,|v_\perp|<\infty$.
*(b) Full class $\mathcal P_1$:*
$\sup_{W_1\le r}(\mathbb E_\mu[e]-\bar e_{\rm ref})\;\asymp\;\sqrt{2}\,J\sqrt{p_\Gamma\,r}$ *as
$r\downarrow0$, hence $K^\star(\mathcal P_1)=\infty$.*

*Proof sketch.* (a) Shifting mass by $\rho$ moves at most $p_\Gamma\rho|v_\perp|+o(\rho)$
mass across $\Gamma$; each unit gains $\le J$. (b) Move the mass inside the one-sided competent slab
$\{0\le d(\cdot,\Gamma)\le R\}$ straight across $\Gamma$; this has mass $p_\Gamma R+o(R)$, average transport distance $R/2$, so total transport cost is $\int_0^R t\,p_\Gamma\,\mathrm dt = \frac{1}{2}p_\Gamma R^2 + o(R^2)$ and gain is $J\,p_\Gamma R$. Equating $\frac{1}{2}p_\Gamma R^2=r$ gives
$R=\sqrt{2r/p_\Gamma}$ and gain $=\sqrt{2p_\Gamma r}\,J$. The matching upper bound uses
that any coupling with $\mathbb E\|X-X'\|\le r$ moves mass $m$ across $\Gamma$ at minimum transport cost $\ge m^2/(2p_\Gamma)+o(m^2)$, so $m\le\sqrt{2p_\Gamma r}+o(\sqrt{r})$. *(Erratum fixed in audit: original statement had $2J$ instead of $\sqrt{2}J$.)* $\square$

So a jump makes the Euclid gate unsafe for every $\tau_W$ with
$\sqrt{2}\,J\sqrt{p_\Gamma\tau_W}>\varepsilon$, and the danger scale is $\tau_W\propto\varepsilon^2$,
not $\varepsilon$.

---

## 3. When are residual checks necessary?

### 3.1 Target-side switches: an information-theoretic impossibility

**Theorem 2 (no unlabelled certification under target switches).** *Let $\mathcal G$ be any
rule that outputs $D\in\{0,1\}$ from $(f,\,(X_i,Y_i)_{i\le n},\,X'_j{}_{j\le n'})$ only.
Let $A$ be a measurable set with $\mu(A)>0$ and $X_i\notin A$ for all $i$. Then for every
$J>0$ there is a target $y'$ with $y'(X_i)=y(X_i)$ for all $i$, such that
$\mathcal G$ outputs the same $D$, while $\mathbb E_\mu[\|f-y'\|]\ge J\,\mu(A)$.*

*Proof.* $y' := y$ off $A$, $y' := f+J\,v$ on $A$ ($v$ a unit vector). $\mathcal G$'s input
is unchanged; on $A$ the new error is $J$. $\square$

**Corollary 2.1.** *Without a structural prior on $y$, no gate — Euclid, Sens, Hybrid with
gradient trigger, or anything else computable from $(f,\mu,\text{calibration data})$ — can
certify $\varepsilon$-competence against target-side regime switches. In particular the
"false negative" regime of the prompt ($W_1\approx0$, $K\to\infty$) is exactly a
target-side switch and is unfixable by unsupervised geometry.*

### 3.2 The Lipschitz prior repairs it — and gives a computable per-sample certificate

Assume from now on that $y$ is $L_y$-Lipschitz on $\mathbb R^d$ and $f\in C^1$.

**Lemma 3.1 (path bound).** *For any $x,x'\in\mathbb R^d$ and any $C^1$ path $\gamma$ from
$x'$ to $x$,*
$$e(x)\;\le\;e(x')+\Big(\sup_{z\in\gamma}\|\nabla f(z)\|_2+L_y\Big)\,\mathrm{len}(\gamma).$$

*Proof.* $\|f(x)-f(x')\|\le\int_\gamma\|\nabla f\|\,\mathrm dl\le\sup_\gamma\|\nabla f\|\cdot\mathrm{len}(\gamma)$
(fundamental theorem of calculus along $\gamma$); same for $y$ with constant $L_y$; combine
with $e(x)\le\|f(x)-f(x')\|+\|y(x')-y(x)\|+e(x')$. $\square$

**Definition (Local Lipschitz Certificate).** Given the labelled reference sample, let
$i^\star(x):=\arg\min_i\|x-X_i\|$, $\gamma_x$ the segment $[X_{i^\star(x)},x]$, and
$$\mathrm{LLC}(x)\;:=\;e(X_{i^\star(x)})+\Big(\sup_{z\in\gamma_x}\|\nabla f(z)\|_2+L_y\Big)\,\|x-X_{i^\star(x)}\|.$$
By Lemma 3.1, $e(x)\le\mathrm{LLC}(x)$ for **every** $x$ — this is a deterministic,
computable (only $f$, the reference sample and $L_y$ are needed) upper bound on the error
at an unlabelled point.

**Definition (path-sup Hybrid gate).** $D=\mathbb 1[W_1\le\tau_W]$; then
$g(x)=\mathbb 1[\mathrm{LLC}(x)\le\bar e_{\rm ref}+\varepsilon\ \text{or}\ \hat e(x)\le\tau_e]$.
The vanilla Hybrid is the special case where the path sup is replaced by the endpoint
gradient $\hat K(x)$ and $\|x-X_{i^\star}\|$ by a constant resolution $\rho_0$.

### 3.3 The sharp threshold $K^\star$ (Answer to Q1)

**Theorem 3 (sharp threshold).** *Assume $y$ is $L_y$-Lipschitz, $f\in C^1$, $e(X_i)\le\bar e_{\rm ref}$
on the reference sample. Fix $\varepsilon>0$ and a resolution $\rho_0>0$ and define*
$$K^\star:=\frac{\varepsilon}{\rho_0}-L_y .$$
*(i) Sufficiency. If $\sup_{z\in\gamma_x}\|\nabla f(z)\|\le K^\star$ and $\|x-X_{i^\star(x)}\|\le\rho_0$,
then $e(x)\le\bar e_{\rm ref}+\varepsilon$; the unsupervised certificate is valid at $x$ and
no residual check is needed.*
*(ii) Sharpness. For every $K'>K^\star$ there are $f,y$ ($y$ $L_y$-Lipschitz, $f\in C^1$,
$e(0)=0$) and $x$ with $\|x\|=\rho_0$, $\sup_{[0,x]}\|\nabla f\|=K'$ and $e(x)=(K'+L_y)\rho_0>\varepsilon$.*
*(iii) Necessity [ERRATUM — see §7 for counterexample and exact Kirszbraun–McShane replacement].* The original statement claimed that $\mathrm{LLC}(x)>\bar e_{\rm ref}+\varepsilon$ implies existence of an $L_y$-Lipschitz target $y'$ consistent with $\mathcal D_{\rm ref}$ having $e'(x)>\bar e_{\rm ref}+\varepsilon$. **This is false for fixed $f$** (explicit counterexample in §7.1: $f$ oscillates steeply on $(0.4,0.6)$ and returns to $0$ at $x=1$, giving $\mathrm{LLC}(1)=79.03\gg\varepsilon=1$ while $\sup_{y'} e'(1)=0.50<\varepsilon$). Necessity for fixed $f$ holds **if and only if** $\mathrm{LLC}(x)$ is replaced by the exact Kirszbraun–McShane certificate $\mathrm{KMC}(x)$ (Theorem 3', §7.2); Theorem 3(ii) remains valid as a worst-case sharpness statement over *pairs* $(f,y)$.
*(iv) Target-side switch. If $L_y=\infty$ then $K^\star=-\infty$: no finite trigger level
works, and $\hat K$ is uninformative about where the error is large.*

*Proof.* (i) Lemma 3.1 with $e(X_{i^\star})\le\bar e_{\rm ref}$. (ii) $d=1$, $y(x)=-L_yx$,
$f(x)=\int_0^x\varphi$, $\varphi$ a smooth ramp with $\varphi\equiv K'$ near $\rho_0$ and
$\varphi(0)=0$; then $e(x)=(K'+L_y)x$ along the ramp. (iii) Retracted; replaced by Theorem 3' in §7.2. (iv) Immediate from Corollary 2.1. $\square$

**Reading of Theorem 3.** $K^\star=\varepsilon/\rho_0-L_y$ is the local slope above which
the path from the nearest calibration point can no longer certify $\varepsilon$-competence.
It is *not* a free parameter: it is fixed by $(\varepsilon,\rho_0,L_y)$. The prompt's
"unsupervised geometry ceases to bound competence" happens exactly at $\mathrm{LLC}(x)>\bar e_{\rm ref}+\varepsilon$.

### 3.4 Blind spots of the gradient proxy

Three failure modes of $\hat K=\|\nabla f\|$ follow directly and are tested empirically:

* **B1 — target-side switch** ($y$ jumps, $f$ smooth): $\hat K$ bounded, error jumps. Theorem 2.
* **B2 — offset switch** (expert has a constant output offset on a region disconnected from the
  reference support, connected only through an unsampled high-gradient band): $\hat K$ is small
  *on the stream samples*, so the vanilla Hybrid never triggers; LLC catches it through the path sup
  (Theorem 3(i) requires the sup along the whole path, not at the endpoint).
* **B3 — nullspace drift with misaligned target**: see §4(b).

The one thing $\hat K$ detects reliably is an **expert-side slope discontinuity**
(extrapolation, kinks, ReLU boundaries), because there $\|\nabla f\|$ spikes exactly where $e$ grows.

---

## 4. What the sensitivity-weighted metric closes (Answer to Q2)

**Theorem 4 (pushforward identity).** *For the secant cost,
$\mathcal W_{c^{\rm sec}_f}(\mu,\nu)=W_1(f_\#\mu,f_\#\nu)$ for all $\mu,\nu$.*

*Proof.* ($\ge$) Pushing any $\pi\in\Pi(\mu,\nu)$ through $f$ gives a coupling of the
pushforwards with the same cost. ($\le$) Disintegrate $\mu,\nu$ over $f$ into kernels
$(\mu^y)_{y},(\nu^{y'})_{y'}$ (standard Borel), take an optimal coupling $\kappa$ of
$(f_\#\mu,f_\#\nu)$ and set $\pi=\int\kappa(\mathrm dy,\mathrm dy')\,\mu^y\otimes\nu^{y'}$;
its marginals are $\mu,\nu$ and $f_\#\pi=\kappa$. $\square$

So "sensitivity-weighted OT" *is* optimal transport in the expert's output space. In
particular it is a pseudo-metric with kernel $\{(\mu,\nu):f_\#\mu=f_\#\nu\}$, and it is
blind to exactly those input displacements that $f$ does not see.

**Proposition 4.1 (local cost).** *$c^{\rm loc}_f(x,x')=c^{\rm sec}_f(x,x')+O(\|x-x'\|^2)$
as $x'\to x$ (if $f\in C^2$ near $x$); equality holds for affine $f$. $c^{\rm loc}_f$ is
neither symmetric nor a metric, so $\mathcal W_{c^{\rm loc}}$ has no pushforward form in general.*

**Theorem 5 (gap-closure dichotomy).** *Let $G_{\rm E},G_{\rm S}$ be the gaps of the Euclid
and Sens gates on a stream class $\mathcal M$, and $\mathrm{GC}:=(G_{\rm E}-G_{\rm S})/G_{\rm E}$
(defined when $G_{\rm E}>0$).*

**(a) Aligned target: $e=\psi\circ f$ for some $L_\psi$-Lipschitz $\psi$.** Then
$|\mathbb E_\mu[e]-\bar e_{\rm ref}|\le L_\psi\,\mathcal W_{c^{\rm sec}_f}(\mu,\mu_{\rm ref})$,
sharp. On the nullspace class
$\mathcal M_\perp:=\{\mu: f_\#\mu=f_\#\mu_{\rm ref}\}$ we have $\mathbb E_\mu[e]=\bar e_{\rm ref}$
exactly, so every $\mu\in\mathcal M_\perp$ is as competent as the reference. The Euclid gate rejects
$\mu\in\mathcal M_\perp$ iff $W_1(\mu,\mu_{\rm ref})>\tau_W$ — a false positive — whereas the Sens
gate rejects none of them ($\mathcal W_{c^{\rm sec}_f}=0\le\tau_c$). Hence on $\mathcal M_\perp$
alone, $G_{\rm S}=0$ and the Sens gate removes **100 % of the Euclid gate's false positives**;
$\mathrm{GC}(\mathcal M_\perp)=1$ whenever $G_{\rm E}(\mathcal M_\perp)>0$ (if the Euclid gate has no
FP there, e.g. because every stream is competent and the threshold was calibrated to accept them all,
both gates are optimal and the ratio is undefined — this is scenario E1).

**(b) Misaligned target: $\exists\,x_0,x_1$ with $f(x_0)=f(x_1)$, $e(x_0)\ne e(x_1)$.** With
$\mu_{\rm ref}=\delta_{x_0}$, $\mu=\delta_{x_1}$: $\mathcal W_{c^{\rm sec}_f}=0$ (Sens certifies) yet
$\mathbb E_\mu[e]-\bar e_{\rm ref}=e(x_1)-e(x_0)$. The Sens gate acquires **FNs that the Euclid
gate does not have** ($W_1=\|x_1-x_0\|$), and $\mathrm{GC}$ can be arbitrarily negative.

**(c) Decomposition (remark).** Write $e=\psi\circ f+r$ with $\mathbb E_{\mu_{\rm ref}}[r\mid f]=0$. Then
$\mathbb E_\mu[e]-\bar e_{\rm ref}=\big(\mathbb E_\mu[\psi\circ f]-\mathbb E_{\mu_{\rm ref}}[\psi\circ f]\big)+\mathbb E_\mu[r]$,
where the bracket is $\le L_\psi\,\mathcal W_{c_f}$ and the remainder is controlled only by
$\mathrm{Lip}(r)\,W_1$. This identifies the two channels — the pushforward-visible part and the
nullspace residual — but *which one dominates is a property of the drift*, not of the reference
distribution: a reference-distribution "alignment coefficient" such as
$\mathrm{Var}_{\mu_{\rm ref}}(\psi\circ f)/\mathrm{Var}_{\mu_{\rm ref}}(e)$ does not predict
$\mathrm{GC}$ (in E2 it is 0.40–0.94 while $\mathrm{GC}=-1.45$), so we do not state it as a result.

*Proof.* (a) KR duality in output space with Theorem 4; (b) direct computation; (c) is the
definition of conditional expectation plus Theorem 1 applied to $r$. $\square$

**Reading of Theorem 5.** The metric $c_i(x,x')=\|J_i(x)(x-x')\|$ closes the Euclid→Hybrid gap
**if and only if the target's variation is visible to the expert** (aligned target). It removes
false positives caused by nullspace drift — the prompt's second failure mode — *completely*,
but it does nothing against false negatives at regime boundaries (both metrics are blind to
target-side jumps) and it *creates* false negatives when the target varies along $\ker J_f$.

---

## 5. Summary of answers

* **Q1 — sharp $K^\star$.** $K^\star=\varepsilon/\rho_0-L_y$ (Theorem 3). Below it, the
  unsupervised certificate (either $K^\star W_1\le\varepsilon$ globally or
  $\mathrm{LLC}(x)\le\bar e_{\rm ref}+\varepsilon$ locally) is valid and residual checks are
  unnecessary; above it they are strictly necessary (Theorem 3(iii)). With no Lipschitz prior
  on $y$ (target-side switch) $K^\star=-\infty$: residual checks are necessary everywhere and
  the gradient trigger cannot localise them (Theorem 2).
* **Q2 — gap closed by $c_i$ alone.** On nullspace drift with an aligned target the Sens gate
  removes 100 % of the Euclid gate's false positives (Theorem 5a); for misaligned targets
  $\mathrm{GC}<0$ (it creates false negatives, Theorem 5b); for regime boundaries $\mathrm{GC}=0$
  (both blind). Which regime applies is a property of the *drift*, not of the reference
  distribution. The residual gap $G_{\rm S}-G_{\rm H}$ is exactly the regime-boundary part, which no
  ground metric built from $f$ can see.

---

## 6. Refinements discovered empirically (see REPORT.md)

**R1 — Known kink vs. surprise.** The trigger level $K^\star_{\rm th}=\sup_{\rm ref}\|\nabla f\|$ (what
Theorem 3 reduces to for $\tau_W=\varepsilon/K_{\rm cert}$) is the right level for *surprises*: slopes the
calibration never exhibited. A regime switch that lives *inside* the calibration support (E7) has its
slope in $\sup_{\rm ref}\|\nabla f\|$ by construction; there the right signal is the calibration error
itself — the $e(X_{i^\star})$ term of LLC — and the useful trigger level is a lower quantile of
$\|\nabla f\|$ under $\mu_{\rm ref}$, not the supremum. The LLC unifies both cases.

**R2 — ReLU experts have flat gradients outside the support.** A piecewise-linear (ReLU) expert
extrapolates *linearly*: the error grows in the escape distance while $\|\nabla f\|$ does not change
(E4: AUC of $\hat K$ on escape samples 0.50; N1: 99 %-quantile of $\|\nabla f\|$ on 1.6×-scaled inputs
1.33 vs 1.43 in-distribution). The prompt's trigger $\hat K_i(x_t)>K^\star$ therefore cannot detect
extrapolation; the path certificate (LLC) does (AUC 0.98–1.0). Gradient triggers detect *boundaries*
of regime regions, not their *interiors*.

**R3 — The local cost $c^{\rm loc}_f(x,x')=\|J_f(x)(x-x')\|$ is blind on ReLU experts.** On the trained
N1 network: $\mathcal W_{c^{\rm loc}}$ stays constant (0.005–0.011) under every drift, including
extrapolation under which the secant distance grows 4×; the pointwise correlation between $c^{\rm loc}$
and $c^{\rm sec}$ is 0.05. Reason: the nullspace of $J_f$ *at the source point* does not persist along
the transport path across ReLU pieces, so the asymmetric first-order cost admits cheap couplings whose
true output displacement is large. $c^{\rm loc}$ agrees with $c^{\rm sec}$ only as $\|x-x'\|\to0$
(Prop. 4.1) and is not a metric. **Recommendation: use the secant cost** — symmetric, a pseudo-metric,
exactly the pushforward distance (Theorem 4).

**R4 — $\varepsilon$-incompetence $\neq$ oracle overturn.** If $\bar e_{\rm ref}+\varepsilon<e(x)<e_s(x)$
the stream is not certifiable yet the expert is still the better choice; the oracle keeps it. A residual
check should therefore compare against the fallback ($e\le e_s$), not against an absolute $\tau_e$.

**R5 — Asymmetric FP/FN economy of per-stream binary gates.** Turning a competent stream off costs the
full $\Delta$; keeping an incompetent stream on costs at most $\mathbb E[(u(e_s)-u(e))^+]\le u(e_s)$.
Unless the expert is catastrophically worse than the fallback, a calibrated per-stream gate prefers
"always on", and no ground metric can change that — only per-sample gating can.

**R6 — High-dimensional $W_1$ floor.** With 500 samples in $d=16$ the empirical $W_1$ between two draws
from the same Gaussian is 3.25; nullspace shifts of $\|\delta\|\le4$ are barely visible. Per-stream
Euclid gating is information-starved in high dimension for reasons unrelated to competence.

**R7 — Output-space folding.** For non-injective experts the pushforward distance can be non-monotone
in the drift (E7, $\kappa\ge2$), making Sens slightly worse than Euclid (−0.04). Theorem 5(a) is a
statement about the *nullspace* class $\mathcal M_\perp$; it does not assert monotonicity elsewhere.

---

## 7. The separation line: what Wasserstein certifies vs. what only residual tests can

Everything above collapses into one statement. The line is **not** "Wasserstein vs. other unlabelled
statistics" — every unlabelled statistic (Euclid $W_1$, pushforward $W_{1,c}$, kernel MMD, gradient
norms, persistent homology, …) is a measurable function of the *same* information
$\mathcal I=(f,\;\text{calibration labels},\;\text{unlabelled stream})$ and therefore sits on the *same*
side. The line is the **prior on the target $y$ between calibration and deployment**.

**Information available to any unlabelled gate.** $\mathcal I=\big(f,\;(X_i,Y_i)_{i\le n},\;(X'_j)_{j\le n'}\big)$.
An *unlabelled statistic* is any $T(\mathcal I)$; a *residual check* is a label query $y(X'_j)$.

### Tier 1 — prior "$y_{\rm test}=y_{\rm cal}$ is $L_y$-Lipschitz, $L_y$ known" (Wasserstein is optimal)

**Proposition 7.1 (minimax optimality — Wasserstein cannot be beaten).** *Let $\mathcal T$ be the class of
unlabelled statistics. Call $T\in\mathcal T$ a valid $K$-bound if
$|\mathbb E_\mu e-\mathbb E_\nu e|\le T(\mu,\nu)$ for **all** $K$-Lipschitz $e:\mathbb R^d\to\mathbb R$ and
all $\mu,\nu\in\mathcal P_1$. Then every valid $K$-bound satisfies $T(\mu,\nu)\ge K\,W_1(\mu,\nu)$, and
$T=K\,W_1$ is itself valid. Hence $K\,W_1$ is the pointwise infimum of all valid unlabelled bounds.*

*Proof.* Fix $\mu,\nu$. Kantorovich–Rubinstein duality gives
$K\,W_1(\mu,\nu)=\sup_{\mathrm{Lip}(\phi)\le K}\big(\mathbb E_\mu\phi-\mathbb E_\nu\phi\big)$ (for
$K$-Lipschitz $\phi$; scale the 1-Lipschitz potential). Any valid $T$ dominates the supremum over the
adversarial $e$, so $T(\mu,\nu)\ge K\,W_1(\mu,\nu)$. Validity of $KW_1$ is Theorem 1. $\square$

Consequences. (i) *No hack exists on this tier:* a stream with $\mathbb E_\mu e>\bar e_{\rm ref}+\varepsilon$
forces $W_1(\mu,\mu_{\rm ref})>(\varepsilon-\text{(cal. error)})/K$ — a small $W_1$ with a large error is
impossible (Theorem 1, sharp). (ii) *Nothing unlabelled is tighter*: any improvement over $KW_1$ needs a
**stronger** prior (e.g. $e=\psi\circ f$ gives $L_\psi W_{1,c}$, Theorem 5(a) — that is extra information,
not a better metric). (iii) The per-sample version is the LLC (Lemma 3.1); it is exact (an equality for
$e$) and uses only $\mathcal I$ plus $L_y$.

### Tier 2 — prior "Lipschitz on the calibration support; the stream may escape" (checks become *necessary*, and the trigger is computable)

Here the unlabelled bound is the path bound $e(x)\le(\sup_{[X_{i^\star},x]}\|\nabla f\|+L_y)\,\|x-X_{i^\star}\|$,
which **degrades linearly in the escape distance**. Residual checks are necessary exactly at the samples
where this exceeds tolerance — and that set is a function of $\mathcal I$ and $L_y$ alone. So on this tier
the necessity is *quantitative and localisable*: $\mathrm{LLC}(x)>\bar e_{\rm ref}+\varepsilon$ (Theorem 3).
The gradient-only trigger $\|\nabla f(x)\|>K^\star$ is a *coarser* localisation that misses offset-type
switches (R2); the path version is the hack-proof one given the prior.

### Tier 3 — no prior on $y$ (target may switch) (impossibility; checks are a budget question)

**Theorem 2 restated.** *For any $T(\mathcal I)\in\{0,1\}$ with $T=1$ on some input, and any $J>0$, there
is a target $y'$ agreeing with all calibration labels such that the same input has
$\mathbb E_\mu[\|f-y'\|]\ge J\,\mu(A)$ on a set $A$ off the calibration sample. Hence $T=1$ certifies
nothing.* This is information-theoretic: $y$ and $y'$ induce the **same distribution of $\mathcal I$**, so
no measurable function of $\mathcal I$ distinguishes them. The only way out is label queries, and their
value is purely additive: with check rate $c$ the guaranteed false-negative mass is $\le p(1-c)$, where
$p$ is the mass of the stream that is off-prior.

### The line, in one sentence

> **Wasserstein certifies exactly what the target's Lipschitz prior covers — and on that set it is the
> tightest unlabelled certificate that exists. Residual tests cover exactly what the prior does not; how
> many you need is a budget question, not a geometry question.**

Where the experiments sit: E1–E3, E7, S1–S2 are Tier 1/2 (priors hold, certificates valid, the
question is tightness/FP–FN trade-off); E4, E5, S3 are Tier 2 (the necessity is driven by escape
distance, LLC localises it, the gradient trigger does not); E6, S4 are Tier 3 (impossibility; only
checking recovers anything).

### What is *not* settled

* **Intermediate priors.** "Lipschitz except on a set of measure $p$" or "$y_{\rm test}=y_{\rm cal}+\delta$,
  $\|\delta\|_\infty\le\eta$" interpolate between the tiers; the certifiable fraction should be a function
  of $(p,\eta)$, but we have not proved the sharp form — only the endpoints (Tiers 1 and 3) are sharp.
* **Estimating $L_y$.** On Tiers 1–2 the guarantee is relative to a *known* $L_y$. A streaming estimate
  (e.g. conformal) with finite-sample validity is open here.
* **Check budget under a cost model.** The $p(1-c)$ bound is for uniform random checks; whether a
  *targeted* check policy can beat it on Tier 3 is exactly the question Theorem 2 answers negatively
  (no unlabelled information ⟹ no targeting), but with *side information* (e.g. a prior over switch
  times) targeted checking is possible and unanalysed.

---

## 7. Phase 2 Theory — Exact Minimax Certification (Kirszbraun–McShane Theorem)

### 7.1 Counterexample to Theorem 3(iii) (Why Path-Sup LLC is Not Necessary)

Fix $d=m=1$, $\mathcal D_{\rm ref}=\{(0,0)\}$, $L_y=0.5$, $\varepsilon=1.0$, and consider the known expert
$$f(x) = \begin{cases} 5\sin\!\big(\pi(x-0.4)/0.2\big), & x\in(0.4,0.6), \\ 0, & \text{otherwise.} \end{cases}$$
At $x=1$: $f(0)=f(1)=0$, $e(0)=0$, $\sup_{z\in[0,1]}|f'(z)| = 25\pi \approx 78.54$, so
$$\mathrm{LLC}(1) = 0 + (25\pi + 0.5)\cdot 1 \approx 79.04 \gg \varepsilon = 1.0.$$
Yet for **every** $L_y$-Lipschitz target $y'$ with $y'(0)=0$, we have $|y'(1)| \le L_y\cdot 1 = 0.5$, hence
$$e'(1) = |f(1) - y'(1)| = |y'(1)| \le 0.5 < \varepsilon = 1.0.$$
Thus $\mathrm{LLC}(x)>\bar e_{\rm ref}+\varepsilon$ does **not** imply necessity of a residual check when $f$ is fixed. The error in Phase 1's proof of 3(iii) was treating $\nabla f$ as if it could be integrated without cancellation, discarding the known evaluation $f(x)$ and all non-nearest calibration points $X_j$.

### 7.2 Exact Kirszbraun–McShane Certificate (Theorem 3')

Let $\mathcal D_{\rm ref}=\{(X_i,Y_i)\}_{i=1}^n$ be $L_y$-consistent ($\|Y_i-Y_j\|_2\le L_y\|X_i-X_j\|_2$ for all $i,j$), and define the feasible target set at $x\in\mathbb R^d$:
$$\mathcal Y(x) := \bigcap_{i=1}^n \overline{B}\big(Y_i,\; L_y\|x-X_i\|_2\big) \subset \mathbb R^m, \qquad \mathrm{KMC}(x) := \sup_{z\in\mathcal Y(x)} \|f(x)-z\|_2.$$
For $m=1$, $\mathcal Y(x)=[y_{\rm lo}(x), y_{\rm hi}(x)]$ with $y_{\rm lo}(x)=\max_i(Y_i-L_y\|x-X_i\|)$ and $y_{\rm hi}(x)=\min_i(Y_i+L_y\|x-X_i\|)$, giving $\mathrm{KMC}(x)=\max(|f(x)-y_{\rm lo}(x)|,|f(x)-y_{\rm hi}(x)|)$ in $O(n)$ with zero gradient evaluations.

**Theorem 3' (Exact Minimax Certificate & 4-Level Tightness Hierarchy).** *Let $\mathcal F(L_y,\mathcal D_{\rm ref})$ be the set of all $L_y$-Lipschitz maps $y':\mathbb R^d\to\mathbb R^m$ with $y'(X_i)=Y_i$ for all $i=1,\dots,n$. For every fixed $f:\mathbb R^d\to\mathbb R^m$ and every $x\in\mathbb R^d$:*
1. *(Exactness — Soundness & Pointwise Necessity).*
   $$\sup_{y'\in\mathcal F(L_y,\mathcal D_{\rm ref})} \|f(x)-y'(x)\|_2 \;=\; \mathrm{KMC}(x).$$
   *In particular, for any $\tau>0$, there exists $y'\in\mathcal F(L_y,\mathcal D_{\rm ref})$ with $e'(x)>\tau$ **if and only if** $\mathrm{KMC}(x)>\tau$.*
2. *(Strict 4-Level Dominance over LLC).* *With $i^\star=\arg\min_i\|x-X_i\|$ and segment $\gamma_x=[X_{i^\star},x]$,*
   $$e(x) \;\le\; \mathrm{KMC}(x) \;\le\; \min_{1\le i\le n}\!\big(\|f(x)-Y_i\|+L_y\|x-X_i\|\big) \;\le\; \|f(x)-Y_{i^\star}\|+L_y\|x-X_{i^\star}\| \;\le\; e(X_{i^\star})+\|f(x)-f(X_{i^\star})\|+L_y\|x-X_{i^\star}\| \;\le\; \mathrm{LLC}(x).$$
   *Every inequality can be strict; in particular $\mathrm{LLC}(x)/\mathrm{KMC}(x)$ can be arbitrarily large.*

*Proof.* (1) ($\le$): Any $y'\in\mathcal F(L_y,\mathcal D_{\rm ref})$ satisfies $\|y'(x)-Y_i\|_2\le L_y\|x-X_i\|_2$ for all $i$, so $y'(x)\in\mathcal Y(x)$ and $\|f(x)-y'(x)\|_2\le\mathrm{KMC}(x)$. ($\ge$): Conversely, for any $z\in\mathcal Y(x)$, the map $\tilde y$ on $\{X_1,\dots,X_n,x\}$ setting $\tilde y(X_i)=Y_i$ and $\tilde y(x)=z$ is $L_y$-Lipschitz on that finite subset (using $L_y$-consistency of $\mathcal D_{\rm ref}$ and $z\in\mathcal Y(x)$). Since $(\mathbb R^d,\|\cdot\|_2)$ and $(\mathbb R^m,\|\cdot\|_2)$ are Hilbert spaces, **Kirszbraun's Extension Theorem** (and McShane–Whitney for $m=1$) yields an $L_y$-Lipschitz extension $y':\mathbb R^d\to\mathbb R^m$ with $y'(X_i)=Y_i$ and $y'(x)=z$. Taking $\sup_{z\in\mathcal Y(x)}$ gives equality.
(2) For any $z\in\mathcal Y(x)$ and any $j$, $\|f(x)-z\|\le\|f(x)-Y_j\|+\|Y_j-z\|\le\|f(x)-Y_j\|+L_y\|x-X_j\|$; take $\sup_z$ then $\min_j$. The remaining three inequalities follow from $\min_j\le\text{eval at }i^\star$, the triangle inequality $\|f(x)-Y_{i^\star}\|\le\|f(x)-f(X_{i^\star})\|+e(X_{i^\star})$, and the fundamental theorem of calculus along $\gamma_x$. $\square$

**Remark (Role of $\|\nabla f\|$).** Because $f$ is known to the gate, $\|\nabla f\|$ **does not enter** the minimax pointwise certificate $\mathrm{KMC}(x)$. The Phase 1 threshold $K^\star=\varepsilon/\rho_0-L_y$ (Theorem 3(ii)) governs *distributional* ($W_1$-only) guarantees over worst-case pairs $(f,y)$, not fixed-$f$ per-sample certification. Under bounded calibration noise $|\eta_i|\le\sigma$, $\mathcal Y(x)$ simply widens to $\bigcap_i \overline{B}(Y_i, \sigma+L_y\|x-X_i\|_2)$.

---

## 8. Exact 3-Way Minimax-Regret Gating (Theorem 6)

Bridging Finding R4 ($\varepsilon$-incompetence $\neq$ oracle overturn), define the pointwise utility advantage $\delta(x;z):=u(\|f(x)-z\|_2)-u(\|s(x)-z\|_2)$ and its exact extrema over $\mathcal Y(x)$:
$$M^+(x) := \sup_{z\in\mathcal Y(x)} \delta(x;z), \qquad M^-(x) := \inf_{z\in\mathcal Y(x)} \delta(x;z).$$
For any deterministic action $a\in\{\text{use }f,\;\text{use }s,\;\text{check}\}$ with check cost $\lambda\ge 0$, define the worst-case regret against the pointwise oracle $g^\star(x;z)=\mathbb 1[\delta(x;z)\ge 0]$:
$$R(a;x) := \sup_{y'\in\mathcal F(L_y,\mathcal D_{\rm ref})}\Big[\delta(x;y'(x))^+ - \big(\text{net utility of }a\text{ at }y'(x)\big)\Big].$$

**Theorem 6 (Minimax-Regret-Optimal 3-Way Gate & Closed-Form Reductions).**
1. *(Zero-Tuning 3-Way Minimax Rule).* *The exact worst-case regrets are $R(f;x)=(-M^-(x))^+$, $R(s;x)=(M^+(x))^+$, and $R(\text{check};x)=\lambda$. Hence the minimax-regret-optimal action at $x$ is*
   $$\boxed{\;a^\star(x) \;=\; \arg\min\Big\{\underbrace{(-M^-(x))^+}_{\text{accept }f\text{ (free)}},\;\; \underbrace{(M^+(x))^+}_{\text{reject to }s\text{ (free)}},\;\; \underbrace{\lambda}_{\text{residual check}}\Big\}.\;} $$
   *In particular, when $M^+(x)\le 0$, action $s$ incurs **zero regret and zero check cost** (certifiable rejection).*
2. *(Exact 4-Point Formula for $m=1$).* *On any interval $[a,b]\subset\mathbb R$, both $M^+(x)$ and $M^-(x)$ are attained within the finite set $\{a,b\}\cup(\{f(x),s(x)\}\cap[a,b])$.*
3. *(Exact 1D-Circle Reduction for $m\ge 2$).* *On any Euclidean ball $\overline{B}(c,R)\subset\mathbb R^m$, both $\sup_{z\in\overline{B}(c,R)}\delta(x;z)$ and $\inf_{z\in\overline{B}(c,R)}\delta(x;z)$ are attained on the 1D circle $\{c+R(\cos\theta\,u_1+\sin\theta\,u_2):\theta\in[0,2\pi)\}\cup(\{f(x),s(x)\}\cap\overline{B}(c,R))$, where $\{u_1,u_2\}$ is an orthonormal basis of $\mathrm{span}\{f(x)-c,s(x)-c\}$.*
4. *(Noisy Check Extension).* *If a residual check flips the oracle comparison with probability $\eta\in[0,1/2)$, its worst-case expected regret is $R^{(\eta)}(\text{check};x)=\lambda + \eta\max(|M^+(x)|,|M^-(x)|)$.*

*Proof.* (1) By Theorem 3', as $y'$ ranges over $\mathcal F(L_y,\mathcal D_{\rm ref})$, $z=y'(x)$ ranges over $\mathcal Y(x)$. Regret of $f$ at $z$ is $\delta^+ - \delta = (-\delta)^+$, whose sup is $(-M^-)^+$; regret of $s$ is $\delta^+$, whose sup is $(M^+)^+$; a perfect check achieves $\delta^+-\lambda$, incurring constant regret $\lambda$.
(2) Assume $f<s$ without loss of generality. For $z<f$, $\delta(z)=e^{\alpha z}(e^{-\alpha f}-e^{-\alpha s})>0$ is strictly increasing; for $z>s$, $\delta(z)=e^{-\alpha z}(e^{\alpha f}-e^{\alpha s})<0$ is strictly increasing; for $f<z<s$, $\delta'(z)=-\alpha(e^{-\alpha(z-f)}+e^{-\alpha(s-z)})<0$ is strictly decreasing. Thus $\delta$ is piecewise strictly monotone on $(-\infty,f]$, $[f,s]$, $[s,\infty)$, so extrema on $[a,b]$ lie in $\{a,b\}\cup(\{f,s\}\cap[a,b])$.
(3) Write $z=c+v+w$ with $v\in\mathrm{span}\{f-c,s-c\}$ and $w\perp\mathrm{span}\{f-c,s-c\}$, $h=\|w\|$. Then $g(t):=e^{-\alpha\sqrt{d_f^2+t}}-e^{-\alpha\sqrt{d_s^2+t}}$ ($t=h^2$) has derivative $g'(t)=-\frac{\alpha}{2}\big(\phi(\sqrt{d_f^2+t})-\phi(\sqrt{d_s^2+t})\big)$ where $\phi(r)=e^{-\alpha r}/r$ is strictly decreasing on $(0,\infty)$. Hence $|g(h)|$ is strictly maximized at $h=0$ (so extrema lie in the 2D disk). Moreover, for $z\notin\{f,s\}$, $\nabla\delta(z)=0$ requires $(z-f)/\|z-f\|$ and $(z-s)/\|z-s\|$ to be collinear with equal sign AND $\|z-f\|=\|z-s\|$, impossible when $f\neq s$. Thus no interior critical points exist outside $\{f,s\}$, forcing extrema onto the boundary circle $\cup\{f,s\}$.
(4) At target $z$, a check with flip probability $\eta$ achieves expected regret $\lambda+\eta|\delta(x;z)|$; taking $\sup_{z\in\mathcal Y(x)}$ yields $\lambda+\eta\max(|M^+(x)|,|M^-(x)|)$. $\square$

---

## 9. Universal Collapse of Local Sensitivity OT (Theorem 7)

Phase 1 (R3) attributed the collapse of $\mathcal W_{c^{\rm loc}}$ on N1 to ReLU piecewise-linearity. In fact, the collapse is a **universal geometric pathology of first-order tangent costs on smooth ($C^\infty$) and piecewise-linear experts alike**, driven by two mechanisms:

**Theorem 7 (Active Tangent-Plane Collapse & Saturation Asymmetry of $\mathcal W_{c^{\rm loc}}$).**
1. *(Mechanism A — Active Tangent-Plane Collapse).* *Let $f\in C^1(\mathbb R^d,\mathbb R^m)$ have active subspace $V_{\rm act}=\mathrm{ran}(\mathbb E_\mu[J_f^\top J_f])$ of rank $r$. Whenever the active codimension $r-m\ge 1$, any tangential coupling $X'=X+Z(X)$ with $Z(X)\in\ker J_f(X)\cap V_{\rm act}$ induces $\nu=\mathrm{Law}(X')$ satisfying*
   $$\mathcal W_{c^{\rm loc}}(\mu,\nu) = 0 \quad\text{identically,}$$
   *while $W_1(f_\#\mu,f_\#\nu)>0$ whenever $f$ has nonzero curvature along $\ker J_f\cap V_{\rm act}$.*
2. *(Explicit Smooth Analytic Witness & Unbounded Asymmetry).* *Let $d\ge 2$, $m=1$, $f(x)=\|x\|_2^2$ ($C^\infty$, $r=d$), $\mu=\mathcal N(0,I_d)$, and $\nu=\mathcal N(0,\sigma^2 I_d)$ with $\sigma>1$. Then:*
   - *Forward local OT vanishes identically:* $\mathcal W_{c^{\rm loc}}(\mu,\nu) = 0$ *for every $\sigma>1$;*
   - *Pushforward distance diverges:* $W_1(f_\#\mu, f_\#\nu) = (\sigma^2 - 1)\,d \to \infty$;
   - *Reverse local OT is strictly positive:* $\mathcal W_{c^{\rm loc}}(\nu,\mu) \ge 2\sigma(\sigma-1)\,d > 0$.
3. *(Mechanism B — Jacobian Saturation Collapse).* *If $\|J_f(x')\|_2\to 0$ as $\|x'\|\to\infty$ (e.g., saturating Tanh/Sigmoid networks), then evaluating the Jacobian on extrapolated streams collapses the reverse cost $\mathcal W_{c^{\rm loc}}(\nu,\mu)\to 0$ even when $r=m$.*

*Proof.* (1) Directly $c^{\rm loc}(X,X+Z)=\|J_f(X)Z(X)\|_2=0$ a.s., so the coupling achieves cost $0$.
(2) Let $X\sim\mathcal N(0,I_d)$ and draw $U\sim\mathrm{Unif}(S^{d-1}\cap X^\perp)$ independently of $\|X\|$. Set $X':=X+\sqrt{\sigma^2-1}\,\|X\|\,U$. Then $\|X'\|^2=\|X\|^2+(\sigma^2-1)\|X\|^2=\sigma^2\|X\|^2$ has the exact $\sigma^2\chi_d^2$ law, and by orthogonal invariance $X'/\|X'\|$ is uniform on $S^{d-1}$ independent of $\|X'\|$; hence $X'\sim\mathcal N(0,\sigma^2 I_d)=\nu$. Since $J_f(X)=2X^\top$ and $X^\top U=0$, we have $c^{\rm loc}(X,X')=|2X^\top(X-X')|=0$ a.s., proving $\mathcal W_{c^{\rm loc}}(\mu,\nu)=0$. Conversely, for $W_1(f_\#\mu,f_\#\nu)$, since $\|X'\|^2\ge_{\rm st}\|X\|^2$, $W_1=\mathbb E[\|X'\|^2]-\mathbb E[\|X\|^2]=(\sigma^2-1)d$. For the reverse direction, for any coupling $(X',X)\in\Pi(\nu,\mu)$, Cauchy–Schwarz gives $|2{X'}^\top(X'-X)|\ge 2(\|X'\|^2-\|X'\|\|X\|)$, and by Hardy–Littlewood–Pólya the comonotone radial coupling maximizes $\mathbb E[\|X'\|\|X\|]=\sigma\,\mathbb E[\|X\|^2]=\sigma d$, yielding $\mathcal W_{c^{\rm loc}}(\nu,\mu)\ge 2(\sigma^2 d - \sigma d)=2\sigma(\sigma-1)d$.
(3) Immediate from $c^{\rm loc}(x',x)\le\|J_f(x')\|_2\|x'-x\|_2$. $\square$

---

## 10. Overcoming Target-Side Impossibility via Anytime-Valid Auditing & Prior Falsification (Theorem 8)

Theorem 2 shows that $m=0$ stream labels yield zero certification against target-side switches. In a stream of size $n$, querying a tiny adaptive probe of $m\ll n$ labels breaks this barrier with vanishing per-sample overhead:

**Theorem 8 (Anytime-Valid Ville Betting Audit & Active Prior Falsification).** *Let $Z_t:=u(e(X_t))-u(e_s(X_t))\in[-1,1]$ be i.i.d. on a stream of size $n$ with mean $\Delta=\mathbb E_\mu[Z_t]$, and let $\lambda_t^+,\lambda_t^-\in[0,1)$ be any $\mathcal F_{t-1}$-predictable bets. Define the wealth processes*
$$K_t^+ := \prod_{s=1}^t (1 + \lambda_s^+ Z_s), \qquad K_t^- := \prod_{s=1}^t (1 - \lambda_s^- Z_s).$$
1. *(Exact Non-Asymptotic Anytime Validity).* *Under $\Delta\le 0$, $(K_t^+)_{t\ge 0}$ is a nonnegative supermartingale with $K_0^+=1$; hence by Ville's inequality $\mathbb P(\exists\,t\ge 1: K_t^+\ge 2/\delta)\le\delta/2$. Symmetrically, under $\Delta\ge 0$, $\mathbb P(\exists\,t\ge 1: K_t^-\ge 2/\delta)\le\delta/2$. Stopping at $\tau=\inf\{t\ge 1: \max(K_t^+,K_t^-)\ge 2/\delta\}\wedge n$ and applying $D=\mathbb 1[K_\tau^+>K_\tau^-]$ to the remaining $n-\tau$ points guarantees error probability $\le\delta/2$ uniformly over all stopping times.*
2. *(Dimension-Free Sample Complexity & $O(1/n)$ Vanishing Regret).* *When $|\Delta|=\gamma>0$ (e.g., global target-side switch), the expected stopping time satisfies $\mathbb E[\tau]=O(\gamma^{-2}\log(1/\delta))$ — independent of both stream size $n$ and input dimension $d$ — and the per-sample regret against the best stream-level decision vanishes as*
   $$\mathrm{Regret}_{\rm audit}(n) \;=\; \frac{\lambda\,\mathbb E[\tau]}{n} + O(\delta) \;=\; O\!\left(\frac{\lambda\log(1/\delta)}{n\,\gamma^2}\right) \;\xrightarrow{\;n\to\infty\;}\; 0.$$
3. *(Zero-False-Alarm Active Prior Falsification).* *Under noiseless $L_y$-Lipschitz stationarity ($y\in\mathcal F(L_y,\mathcal D_{\rm ref})$), every probed sample $(X_t,Y_t)$ satisfies $Y_t\in\mathcal Y(X_t)$ deterministically. Hence observing $\max_i(\|Y_t-Y_i\|_2-L_y\|X_t-X_i\|_2)>0$ on a single probe sample **provably falsifies** the $(L_y,V)$-prior with zero false-alarm rate, triggering immediate fallback to the betting audit (or probe-localized gate).*

*Proof.* (1) Since $Z_t\in[-1,1]$ and $\lambda_t^+\in[0,1)$, $1+\lambda_t^+ Z_t>0$. Under $\Delta\le 0$, $\mathbb E[K_t^+\mid\mathcal F_{t-1}]=K_{t-1}^+(1+\lambda_t^+\Delta)\le K_{t-1}^+$. Apply Ville's maximal inequality for nonnegative supermartingales. (2) With Kelly-type predictable bets $\lambda_t\approx\hat\mu_{t-1}/\hat s_{t-1}^2$, $\mathbb E[\log(1+\lambda Z)]=\Theta(\gamma^2)$, so $\mathbb E[\tau]=O(\gamma^{-2}\log(2/\delta))$ by Wald's identity, giving check rate $\mathbb E[\tau]/n=O(\gamma^{-2}\log(1/\delta)/n)$. (3) Immediate contrapositive of Theorem 3'(1). $\square$

---

## 11. Intrinsic-Dimension Packing Barrier (Theorem 9)

While active-subspace projection $P_{V_{\rm act}}$ removes the $d-r$ ambient nullspace dimensions, pointwise Lipschitz certificates still obey an exponential sample-size barrier in the **intrinsic** target dimension $r$:

**Theorem 9 (Intrinsic-Dimension Packing Barrier for Pointwise Certificates).** *Let $\mu_{\rm ref}$ have bounded density $\le p_{\max}$ on a domain of volume $\mathrm{Vol}$ in an $r$-dimensional active subspace $V_{\rm act}$, and let $|f(x)-s(x)|\approx\Delta_s$ on an in-distribution region. For any pointwise sound Lipschitz certificate (KMC or LLC) to certify $e(x)\le e_s(x)$ without checking at a typical point $x\sim\mu_{\rm ref}$, the nearest-neighbor distance $\rho_0(x)=\min_i\|P_{V_{\rm act}}(x-X_i)\|_2$ must satisfy $L_y\rho_0(x)\le\Delta_s/2$. Because $\mathbb E[\rho_0(x)]=\Omega(c_r n_{\rm ref}^{-1/r})$, certifying a constant fraction of in-distribution points requires*
$$n_{\rm ref} \;=\; \Omega\!\left(\Big(\frac{L_y}{\Delta_s}\Big)^r\right)$$
*labelled calibration points.*

*Proof sketch.* The $n_{\rm ref}$ balls of radius $\rho^\star=\Delta_s/(2L_y)$ centered at $P_{V_{\rm act}}X_i$ cover total volume at most $n_{\rm ref}\omega_r(\rho^\star)^r$; covering a constant fraction of $\mathrm{supp}(P_{V_{\rm act}}\mu_{\rm ref})$ requires $n_{\rm ref}\omega_r(\Delta_s/(2L_y))^r=\Omega(1)$, giving $n_{\rm ref}=\Omega((2L_y/\Delta_s)^r/\omega_r)$. $\square$

**Consequence (Self-Diagnosing Regime Routing).** The packing barrier is **directly observable strictly from $\mathcal D_{\rm ref}$** via the leave-one-out in-distribution KMC check rate $p_{\rm LOO}$ (zero test peeking!). When $p_{\rm LOO}$ is small ($r\le 2\text{–}3$), pointwise `Audited-KMC-3Way` is razor-sharp and captures per-sample heterogeneity (E4, E5, E7, Duffing ODE); when $p_{\rm LOO}$ is large ($r\ge 4$ or high label noise $\sigma$), pointwise Lipschitz geometry is vacuous and routing to the dimension-free Ville Betting E-Process (`SeqAudit`, Theorem 8) or a probe-trained local gate avoids paying $O(1)$ worst-case check rates.

---

## 12. Foundational Hardening: Certified $m\ge 2$ Outer Bounds, Post-Selection Martingale Safety (Theorem 10), and Taxonomy of Silent Errors

A line-by-line audit of `THEORY.md`, `src/gates.py`, `src/benchmarks.py`, and `src/kmc.py` uncovered three foundational mathematical gaps in the practical implementation of Theorems 3', 6, and 8. Each is resolved formally below.

### 12.1 Certified Multi-Output Discretization Outer Bound (Theorem 6(3'))

In Theorem 6(3), the extrema of $\delta(x;z)=e^{-\alpha\|f-z\|}-e^{-\alpha\|s-z\|}$ over a ball $\overline B(c,R)\subset\mathbb R^m$ ($m\ge 2$) reduce to the 1D circle $\Gamma=\{c+R(\cos\theta\,u_1+\sin\theta\,u_2):\theta\in[0,2\pi)\}$ plus $\{f,s\}\cap\overline B(c,R)$. Evaluating $\delta$ on a finite uniform grid $\{\theta_k\}_{k=0}^{A-1}$ with spacing $\Delta\theta=2\pi/A$ produces an *inner* approximation ($M^+_{\rm grid}\le M^+$, $M^-_{\rm grid}\ge M^-$), which can **silently underestimate** worst-case regret when $f$ or $s$ lies near the sphere boundary between grid points.

**Proposition 12.1 (Certified Circle Outer Bound).** *Let $\delta_{\rm arc}:=2R\sin(\Delta\theta/4)$. Then every $z\in\Gamma$ lies within Euclidean distance $\le \delta_{\rm arc}$ of some grid point $z_k\in\Gamma$. Writing $d_{f,k}:=\|f-z_k\|_2$ and $d_{s,k}:=\|s-z_k\|_2$,*
$$M^+ \;\le\; \min\!\Big(1-e^{-\alpha\|f-s\|},\; \max_{k}\big[e^{-\alpha(d_{f,k}-\delta_{\rm arc})^+} - e^{-\alpha(d_{s,k}+\delta_{\rm arc})}\big]\Big),$$
$$M^- \;\ge\; \max\!\Big(e^{-\alpha\|f-s\|}-1,\; \min_{k}\big[e^{-\alpha(d_{f,k}+\delta_{\rm arc})} - e^{-\alpha(d_{s,k}-\delta_{\rm arc})^+}\big]\Big).$$
*Proof.* The nearest grid point $z_k$ to any $z\in\Gamma$ has angular separation $|\theta-\theta_k|\le\Delta\theta/2$, hence chord length $\|z-z_k\|_2 = 2R\sin(|\theta-\theta_k|/2) \le 2R\sin(\Delta\theta/4)=\delta_{\rm arc}$. By the reverse and standard triangle inequalities, $\|f-z\|\ge(d_{f,k}-\delta_{\rm arc})^+$ and $\|s-z\|\le d_{s,k}+\delta_{\rm arc}$; monotonicity of $r\mapsto e^{-\alpha r}$ yields the $M^+$ bound (and symmetrically for $M^-$). $\square$

### 12.2 Noisy-Oracle Minimax Threshold & Lipschitz Misspecification Tightness (Z3-Verified)

1. *(Imperfect Oracle Check with Bounded Error $|\hat y - y|\le\eta$).* Choosing $\arg\min(|\hat y-f|,|\hat y-s|)$ incurs true error $\le \min(|y-f|,|y-s|) + 2\eta$ universally (tight: equality achieved). Consequently, a noisy check of cost $\lambda$ strictly improves 3-Way minimax regret over blind 2-Way gating **if and only if** $\min(R_{\rm acc},R_{\rm rej}) > \lambda + 2\eta$.
2. *(Lipschitz Underestimation $\hat L_y = (1-\delta)L_y$, $\delta\in[0,1)$).* If a single anchor $y_0$ at distance $\rho_0$ certifies Accept under $\hat L_y$, then for every true $L_y$-Lipschitz target $y$, the worst-case excess error $|y-f|-|y-s|$ is bounded tightly by **$2\delta L_y \rho_0$** (equality achieved).

### 12.3 Post-Selection Martingale Leakage & Sample-Split Repair (Theorem 10)

In `gate_audited_kmc_3way` and `gate_auto_audited_kmc_v2`, a probe subset $P\subset\{1,\dots,n\}$ of size $m_0$ is inspected first to decide whether the $(L_y,\sigma)$-prior is falsified (Event $E_{\rm fals}(P)$) or whether the stream is heterogeneous ($\hat H(P)>1.25\lambda$).

**Theorem 10 (Post-Selection Martingale Bias & Exact Sample-Split Repair).** *Under noisy stationary streams ($\Delta=\mathbb E[Z_t]\ge 0$, $\sigma>0$) where $\mathbb P(E_{\rm fals}(P))>0$:*
1. *(Post-Selection Bias).* *Conditioned on $E_{\rm fals}(P)$, the probe labels $\{Z_t\}_{t\in P}$ are **no longer mean-$\Delta$ independent draws**: because prior falsification selects probes with large target residuals $|Y_t - Y_i|$, the conditional expectation $\mathbb E[Z_t\mid E_{\rm fals}(P)]$ can become strictly negative even when $\Delta \ge 0$. Reusing $P$ inside the Ville wealth process $K_t^-$ violates the supermartingale condition and inflates the conditional Type-I false-rejection rate above $\delta/2$.*
2. *(Exact Sample-Split Repair).* *Retaining the already-paid oracle decisions on $P$ ($g_i=\mathbb 1[e_i\le e_{s,i}]$ for $i\in P$) while initializing a fresh Ville betting martingale $K_0^\pm=1$ strictly on the disjoint unseen complement $P^c=\{1,\dots,n\}\setminus P$ restores exact conditional anytime validity:*
   $$\mathbb P\!\left(\exists\,t\ge 1: K_t^-(P^c)\ge \frac{2}{\delta}\;\Big|\; E_{\rm fals}(P)\right) \;\le\; \frac{\delta}{2} \qquad \text{whenever } \Delta\ge 0.$$
*Proof.* Since the stream samples are i.i.d. and $P$ is chosen independently of the labels, the unseen complement $\{Z_j\}_{j\in P^c}$ is independent of the event $E_{\rm fals}(P)\in\sigma((X_i,Y_i)_{i\in P})$. Thus the conditional law of $(Z_j)_{j\in P^c}$ given $E_{\rm fals}(P)$ equals its unconditional law with mean $\Delta\ge 0$, so $(K_t^-(P^c))_{t\ge 0}$ is a valid nonnegative supermartingale conditionally on $E_{\rm fals}(P)$; Ville's inequality yields $\le\delta/2$. $\square$

### 12.4 Complete 6-Class Taxonomy of Silent Errors

| Class | Silent-Error Mechanism | Why Standard Detectors Fail | Exact Guard Mechanism & Limit |
|---|---|---|---|
| **SE-1** | Nullspace misalignment ($x'\in x+\ker J_f$, target varies along $\ker J_f$) | `Sens-sec` ($W_{1,c}=0$), `Sens-loc`, and $\hat K$ are 100% blind (Thm. 5b) | Active Prior Falsification + `SilentErrorGuard` (`SeqAudit` / `KMC`) |
| **SE-2** | Flat-gradient ReLU extrapolation ($x\notin\mathrm{supp}\,\mu_{\rm ref}$, constant $\nabla f$) | Gradient trigger $\hat K$ has AUC $\approx 0.50$ (Finding R2) | `KMC-3Way` (no $\nabla f$ needed; radius grows with $\rho_0$) |
| **SE-3** | Disconnected offset switch (high-gradient bridge unsampled) | Endpoint $\hat K$ blind on stream points (Blind Spot B2) | `KMC-3Way` certifies Reject for free via anchor envelope (Thm. 3', 6) |
| **SE-4** | Global target-side switch / bifurcation ($p(x)$ unchanged, $y$ changes) | **Every** unlabelled detector ($W_1=W_{1,c}=0$) is provably blind (Thm. 2) | Active Prior Falsification + Post-Selection-Safe Ville E-Process (Thm. 8, 10) |
| **SE-5** | Localized target island ($y$ breaks only on small $w$-mass region $A$) | Global `SeqAudit` misses if $w\ll 1$; unprobed KMC misses if $L_y$ holds elsewhere | Detection probability by $m_0$ random probes is $1-(1-w)^{m_0}$ (fundamental $\Omega(1/w)$ sample limit!) |
| **SE-6** | Gate-internal silent errors ($\hat L_y$ underestimation, noisy oracle $\eta$, $m>1$ grid loophole, post-selection martingale bias) | Naive KMC/Ville silently violates soundness bounds | Certified `delta_arc` outer bound (Prop. 12.1), noisy check threshold $\lambda+2\eta$, sample-split martingale (Thm. 10) |
