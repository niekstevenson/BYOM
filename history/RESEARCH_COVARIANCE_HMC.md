# Collapsed Gaussian-auxiliary covariance trajectories

This derivation precedes implementation or paid evaluation. The proposed change
is one coherent covariance/effect transport through a cheap collapsed Gaussian
law. It changes the proposal for the full covariance; it does not differentiate
the black-box likelihood or replace the target with a Gaussian approximation.

## Measured job and the remaining uncertainty

After diagonal discovery and independent chart jumps, both fresh LNR seeds
represent the earlier low-shift `rt2t`/`kd9t` regions in their warm-up charts and
leave those regions before retention. Seed two remains limited by local-cloud
correlations involving `t0_Eaccuracy`: maximum Rhat 1.176, minimum ESS 18.87.
The worst individual-coordinate Rhat is 1.074. Removing any one site from the
descriptive cloud correlation leaves Rhat at least 1.170. Most remaining local
states have ordinary radii under at least one chart. These are the recorded
facts in [the zero-query diagnosis](../output/lmm-lnr-study/jump-residual-diagnosis.md).

The raw cloud correlation depends on the effects themselves. Updating only
the covariance cannot change it immediately. A joint covariance/effect move
can. This does not yet establish that a collapsed covariance trajectory will
move the relevant orientation efficiently: auxiliary conditioning or the final
true-likelihood correction might still prevent that movement.

## Target, augmentation and deterministic transport

Hold the fixed effects and all other random terms fixed. For one random term,
write its n level effects as u_i in R^d, with u_i|Sigma independently N(0,Sigma).
Let Lambda(U) be the product of its incident true factor likelihoods, each
factor appearing once. Crossed factors may depend on several of these effects;
Lambda need not factor over i. The Huang–Wand augmentation is

\[
 a_j\sim IG(1/2,1/A_j^2),\qquad
 \Sigma\mid a\sim IW_d(\kappa,\Psi),\qquad
 \kappa=\nu+d-1,\quad \Psi=2\nu\operatorname{diag}(1/a_j).
\]

Here IG uses shape and inverse-scale-in-the-exponent parameters. At the
incumbent draw

\[
 a_j\mid\Sigma\sim IG((\nu+d)/2,\nu(\Sigma^{-1})_{jj}+A_j^{-2}).
\]

This is the existing exact HW auxiliary conditional, not a new covariance
proposal. Independently draw b_i|u_i ~ N(H_i u_i,H_i), using the frozen PSD
level curvature H_i already used by scalar transport. When H_i is singular,
this law is on its fixed range, with the same fixed-range reference measure
throughout the move. The augmented target is

\[
 \pi(\Sigma,U,a,b)\propto
 p(a)p_{IW}(\Sigma\mid a)\Lambda(U)
 \prod_i N(u_i;0,\Sigma)\,p(b_i\mid u_i).
\]

Set P=Sigma^-1, Q_i=P+H_i=C_i C_i^T, V_i=Q_i^-1 and m_i=V_i b_i. Completing
the square yields

\[
 N(u_i;0,\Sigma)p(b_i\mid u_i)
 =Z_i(\Sigma,b_i)N(u_i;m_i,V_i),
\]

\[
 \log Z_i=\tfrac12[\log|P|-\log|Q_i|+b_i^TV_i b_i]
            +c(H_i,b_i).
\]

The constant is independent of Sigma; no pseudodeterminant needs evaluating
inside the trajectory. Define the actual incumbent residual
z_i=C_i^T(u_i-m_i). Changing from U to z gives

\[
 \pi(\Sigma,a,b,z)\propto p(a)\,
 \underbrace{p_{IW}(\Sigma\mid a)\prod_i Z_i(\Sigma,b_i)}_{
 \rho(\Sigma\mid a,b)}
 \prod_i\phi(z_i)\,\Lambda(U(\Sigma,b,z)).
\]

During a covariance proposal hold **a, b, z and every H_i fixed**. Reconstruct
the actual endpoint using u_i'=m_i'+(C_i')^-T z_i. The effects used for a
trajectory gradient are conditional moments, not resampled actual effects.
The Gaussian effect density and transport Jacobian are already contained in
rho and phi(z); they must not be added a second time at acceptance.

## Analytic gradient of the cheap collapsed law

Use the symmetric-matrix differential convention df=tr(G_Sigma^T dSigma).
Fisher's identity gives

\[
 \nabla_\Sigma\sum_i\log Z_i
 =\tfrac12P\left[\sum_i(V_i+m_i m_i^T)-n\Sigma\right]P.
\]

This follows by taking the conditional expectation of the Gaussian prior
score (P u_i u_i^T P-P)/2 under u_i|b_i,Sigma. The auxiliary observation law
contains no additional Sigma derivative. The IW score is

\[
 \nabla_\Sigma\log p_{IW}(\Sigma\mid a)
 =\tfrac12P\Psi P-\tfrac12(\kappa+d+1)P
 =\tfrac12P\Psi P-\tfrac12(\nu+2d)P.
\]

Their sum is the required G_Sigma. It is a derivative of a fully available
Gaussian marginal, not an estimated derivative of Lambda.

A more stable implementation can avoid an explicit P and cancellation against
n Sigma. Let Sigma=L L^T, K_i=I+L^T H_i L, c_i=L^T b_i and t_i=K_i^-1 c_i.
Then

\[
 \log Z_i=\tfrac12[-\log|K_i|+c_i^Tt_i]+c(H_i,b_i),
\]

\[
 \nabla_L\log Z_i
 =b_i t_i^T-H_i L(K_i^{-1}+t_i t_i^T).
\]

The latter equals 2 G_{Sigma,i} L. For B=L^-1 Psi^(1/2), the IW part is

\[
 \log p_{IW}=-(\nu+2d)\sum_i\log L_{ii}-\tfrac12\|B\|_F^2+\mathrm{const},
 \qquad
 \nabla_L\log p_{IW}=L^{-T}[BB^T-(\nu+2d)I].
\]

Cholesky solves give K_i^-1 and t_i. All K_i are positive definite even when
H_i is singular. At H_i=0, b_i=0 and this likelihood-free gradient contribution
is exactly zero in the displayed formula. Use the same canonical PSD H_i
for the auxiliary draw and every evaluation; do not change its rank mid-path.

An equivalent rank-r expression is available if the frozen noise factor is
H_i=F_i F_i^T with F_i full column rank and b_i=F_i y_i. Define
S_i=I+F_i^T Sigma F_i and w_i=S_i^-1 y_i. Then
log Z_i=-(log|S_i|+y_i^T w_i)/2+constant and its covariance gradient is
F_i(w_i w_i^T-S_i^-1)F_i^T/2. The fixed-range change of measure is constant in
Sigma. This can reduce solves to rank r, but full-rank factors have no
asymptotic saving. It is a second algebraic check, not a requirement to add
another production path.

This inner value/gradient formula does not require changing the existing
endpoint precision-Cholesky transport. The alternative square root
L chol(K_i)^-T also has covariance V_i, but preserving residuals in that root
would define a different covariance-dependent rotation of the actual effects.
It may be exact, but should not be introduced silently in the first comparison.

## Unconstrained coordinates and Jacobian

Use zero-based indices 0<=j<=i<d and fixed calibration D_A=diag(A):

\[
 L=D_A T,\qquad T_{ii}=e^{x_{ii}},\qquad T_{ij}=x_{ij}\ (i>j).
\]

The parameter dimension is d(d+1)/2. The covariance-Cholesky Jacobian is
2^d product_i L_ii^(d-i); the diagonal logarithm contributes another L_ii.
The fixed off-diagonal calibration contributes a constant product_i A_i^i.
Consequently the unconstrained cheap density is

\[
 h(x)=\log\rho(L L^T\mid a,b)
      +\sum_{i=0}^{d-1}(d+1-i)\log L_{ii}+\mathrm{const}.
\]

For D=partial log rho/partial L=2G_Sigma L, its gradient is

\[
 (\nabla_x h)_{ii}=L_{ii}D_{ii}+d+1-i,
 \qquad (\nabla_x h)_{ij}=A_iD_{ij}\quad(i>j).
\]

The final diagonal exponent is d+2-i under one-based indexing. In d=1 it is
2, a useful boundary check. The HW density is here a density with respect to
the independent entries of Sigma. Do not substitute the existing density in
log-scale/partial-correlation coordinates and then add this Jacobian: that
would count two incompatible coordinate transformations.

## Two exact endpoint acceptance routes

**A cheap reversible proposal followed by true-likelihood correction.** Let K
be a kernel reversible with respect to exp(h(x)) at fixed a,b. MALA with its
ordinary Gaussian proposal-density MH correction is one example. A fixed
length leapfrog HMC trajectory with Gaussian momentum, momentum flip and its
cheap Hamiltonian MH correction is another. After obtaining x' from K,
reconstruct U' from the original z and accept the outer move with

\[
 \alpha_{outer}=1\wedge\exp[\log\Lambda(U')-\log\Lambda(U)].
\]

Detailed balance follows because K's reverse/forward ratio is exp(h(x)-h(x')).
There is no remaining IW, log Z, Cholesky Jacobian or kinetic term. If the
cheap stage returns the incumbent, reuse its cache and perform no likelihood
call. A fixed number of repetitions of the *same* reversible K remains
reversible. An arbitrary sequence of distinct noncommuting kernels need not;
neither does an uncorrected, state-dependent trajectory stopping rule.

For explicit MALA with fixed positive definite displacement metric C,

\[
 x'=x+\tfrac{\epsilon^2}{2}C\nabla h(x)
        +\epsilon C^{1/2}\xi,\qquad\xi\sim N(0,I).
\]

Its inner log ratio is h(x')-h(x)+log q(x|x')-log q(x'|x), evaluating both
drifts. Repeating unadjusted Langevin steps would not supply this cancellation.

**One corrected Hamiltonian endpoint.** Alternatively, use a reversible,
volume-preserving leapfrog map under the cheap force, but omit the inner
acceptance. With fixed momentum covariance M and kinetic energy
k(r)=r^T M^-1 r/2, score the transported endpoint and accept once using

\[
 \log\alpha_{single}=\min\{0,
 h(x')-h(x)-k(r')+k(r)+\log\Lambda(U')-\log\Lambda(U)\}.
\]

This preserves the exact augmented target even though the path ignored the
true likelihood. The cheap-energy defect remains in this formula. A separate
cheap acceptance followed by the same combined ratio would be incorrect.
The two-stage version can reject an unstable cheap trajectory without a real
query, but its product of two acceptance probabilities can be smaller than
the single combined acceptance. This is a concrete row-versus-movement tradeoff,
not a target distinction.

Refresh/discard a,b and momentum using their specified conditional laws. Upon
outer rejection retain the original actual Sigma,U,predictors and true caches
atomically. An accepted cheap intermediate Sigma is not itself a retained
state unless its true correction also accepts.

## Metric, cost and smallest discriminator

The first choice should be one fixed-length HMC trajectory, not a new suite
of MALA, NUTS and step-selection alternatives. A dimensionless Cholesky
coordinate system supplies a defined starting scale. A regularized empirical
covariance C_x of these x coordinates from already-paid discarded warm-up can
precondition the trajectory without adding likelihood rows. Freeze its
centering, covariance, trajectory length and step size before retention.
Learning a proposal metric from a posterior cloud does not double-count its
prior: the metric changes the proposal equations, not h or the target density.
An unrepresentative warm-up cloud can nevertheless produce a poor metric.

One transparent implementation uses whitened positions
x=c+chol(C_x)v and identity-mass HMC in v; the transformed force is
chol(C_x)^T grad_x h. Equivalently, in x the momentum covariance is C_x^-1,
not C_x. A covariance estimate must be regularized to be finite and strictly
positive definite. A diagonal scale-only metric is smaller but may miss the
measured correlation among covariance coordinates. The exact regularization
and trajectory length should be declared before a paid comparison, rather
than searched until a five-thousand-draw diagnostic looks favorable.

A metric depending only on held a,b is also fixed under the conditional
proposal. A metric recalculated from the current x is position dependent;
ordinary fixed-mass HMC equations and the displayed acceptance do not apply.
Updating metric or trajectory choices from retained states is a separate
adaptation problem. NUTS requires its actual path-selection construction;
stopping a path when proxy energy or likelihood looks favorable is not enough.

Each cheap force/value evaluation costs O(n d^3) dense algebra, with no new
black-box rows and no surrogate training. A trajectory with J steps costs
O(C J n d^3), plus endpoint reconstructions and auxiliary draws. A nontrivial
endpoint evaluates exactly C times the number of incident factors when all
C chains need correction. Within-factor chain rows remain grouped. With a
cheap rejection screen, evaluate only the chains needing true correction;
grouping may then vary and must be measured. Charge every rejected true
endpoint, construction row, adaptation row and numerical probe. Report dense
algebra wall time as well as callback time: many cheap solves need not be
cheap compared with the already-vectorized LNR callback.

The first consequential checks are: (1) cheap value/gradient in d=1 and a
correlated d=3 case with singular H, including the log-diagonal Jacobian;
(2) leapfrog reversibility and its correct cheap energy sign; (3) direct
augmented density plus transport Jacobian versus the final MH formula;
(4) constant-Lambda invariance, endpoint cache accounting and continuation.
Cheap finite differences of h require zero black-box calls. A later paid
comparison must distinguish cheap covariance displacement, outer acceptance,
accepted local-cloud correlation displacement and likelihood rows. Longer
proxy travel with collapsed outer acceptance would reject the efficiency
hypothesis even if the proxy trajectory itself mixes well.

## Why this is different, and when it will still fail

The removed Bartlett move was reversible for the conditional IW prior; its
endpoint had to pay changes in the informative auxiliary marginal as well as
the true likelihood. This trajectory follows that marginal along the path.
The removed virtual-Gaussian/conjugate-IW move already targeted **the same
collapsed rho** as proposed here, but used one data-augmentation sweep. HMC
does not change its target or transport. It tests whether correlated
data-augmentation motion, rather than the outer likelihood penalty, was the
restriction. Prior negative results do not identify which of those restrictions
dominated, so improvement cannot be claimed from the derivation alone.

There are sharp counterexamples. If all H_i are very large in the observed
directions, b pins the effects and rho is sharply informed by the current
cloud. Even perfect exploration of rho may change Sigma while barely rotating
the actual cloud. If H_i is too small, rho can be diffuse while the transported
effects leave a narrow true likelihood region, and the outer correction rejects
long moves. Curved likelihood ridges need not be preserved by a fixed Gaussian
transport. Near-singular covariances can create difficult log-Cholesky geometry
despite the fixed A scaling. Equal H_i and effectively pinned data can also
make the conjugate proposal already efficient; a longer Hamiltonian path then
adds algebra without useful displacement.

Even an exactly Gaussian true likelihood does not generally make the outer
acceptance one: b is an extra incumbent-centered observation, while Lambda is
still present in the target. Conversely, constant Lambda makes the outer
correction one, which isolates the proxy kernel in a cheap mathematical test.
No covariance trajectory can supply absent local likelihood modes merely by
altering covariance. The current proposal addresses collective orientation
after the separate discovery improvement; that empirical ordering is part of
the scope.

## Primary-source context checked for this decision

[Bérešová et al. (June 2026)](https://arxiv.org/abs/2606.14743) construct a
Hamiltonian subchain under a neural surrogate, followed by exact delayed
acceptance with a frozen production surrogate. Their expensive oracle is a
black-box forward model; surrogate derivatives and training are additional
work. They use parallel chains and optimize computational efficiency for a
random-field inverse problem. This supports the surrogate-reversible-kernel
correction pattern, not the efficiency of this particular analytic Gaussian
auxiliary law or its within-factor row batching.

[Deveney et al. (2023)](https://doi.org/10.1137/22M1513113) study surrogate
delayed-acceptance HMC for a heat-flux inverse problem, with cheap neural
surrogate derivatives, an expensive numerical forward model and an exact
secondary correction. Their comparison also reports poor secondary acceptance
under a badly matched general surrogate. The relevant lesson is the possible
endpoint mismatch despite good cheap dynamics; their training and wall-time
results do not establish lower likelihood-row cost here.

[Magee et al. (2024)](https://academic.oup.com/sysbio/article/73/3/562/7665881) use
approximate forces in reversible volume-preserving Hamiltonian trajectories
and correct their endpoints with the true target. Their oracle includes
model-specific gradient approximations for phylogenetic likelihoods, unlike
the present value-only site boundary. This supplies the separate one-stage
Hamiltonian correction context; no true force is required by the mathematical
reversibility argument. The equations above derive the present augmented
covariance law independently rather than importing their model assumptions.

[Lai, Domke and Sheldon (NeurIPS 2024)](https://arxiv.org/abs/2410.24079)
perform exact Gaussian random-effect marginalization before HMC and recover
conditional effects analytically. They use the conjugate linear-Gaussian
structure and matrix/derivative computations to improve sampling efficiency;
that does not marginalize the present non-Gaussian black-box likelihood.
Here only the auxiliary Gaussian law is integrated exactly. Its HMC endpoint
still requires the explicit true-likelihood correction above.

## Selected smaller discriminator: reuse packed covariance coordinates

Before implementation, replace the optional log-Cholesky/empirical-metric
construction with the existing coordinates theta=(q_i,eta_ij), q_i=log tau_i.
This avoids a new coordinate representation, covariance history or metric-fit
phase. Let p_ij=tanh eta_ij and s_ij=sech eta_ij. In the existing lower factor,

\[
 L_{ij}=\tau_i p_{ij}\prod_{k<j}s_{ik}\quad(j<i),\qquad
 L_{ii}=\tau_i\prod_{k<i}s_{ik}.
\]

The transformation from partial correlations to the correlation matrix has
Jacobian product_(i>j)(1-p_ij^2)^((d-j-2)/2), using zero-based j. Tanh adds one
power of (1-p_ij^2), and the scale plus log-scale transformations contribute
2^d product_i tau_i^(d+1). Thus the complete log Jacobian is

\[
 J(\theta)=d\log2+(d+1)\sum_iq_i
 +\tfrac12\sum_{i>j}(d-j)\log(1-p_{ij}^2).
\]

This is a density transformation from the independent entries of Sigma, not
from Cholesky coordinates. In d=1 it is 2 tau^2; in d=2 it is
4 tau_1^3 tau_2^3 (1-rho^2), which also follows by directly differentiating
(Sigma_11,Sigma_22,Sigma_12).

Let D be the full matrix derivative of log rho with respect to L, as derived
above. The packed-coordinate cheap potential F=log rho+J has derivatives

\[
 \frac{\partial F}{\partial q_i}
 =\sum_{k\le i}D_{ik}L_{ik}+d+1,
\]

\[
 \frac{\partial F}{\partial\eta_{ij}}
 =D_{ij}\tau_i\!\prod_{k<j}s_{ik}\,(1-p_{ij}^2)
 -p_{ij}\sum_{k>j}D_{ik}L_{ik}-(d-j)p_{ij}.
\]

The downstream sum includes the diagonal k=i. Omitting it gives a wrong
force. Although only the lower entries of L are free, D is the full matrix
derivative restricted to those entries; the symmetric-Sigma factor of two has
already been included in D. No additional duplication factor belongs here.

Numerically compute log s=log2-logaddexp(eta,-eta), log(1-p^2)=2 log s, and
(1-p^2)=exp(2 log s). This agrees with `_unpack_covariance`'s stable remainder
and avoids obtaining zero by subtracting a rounded tanh square. Maintain
prefix products in log space, as the existing unpacker does. Do not clamp
eta or tau inside a leapfrog path: clipping is not the stated reversible,
volume-preserving proposal. A nonfinite or numerically singular trajectory
must reject coherently, retaining its incumbent state and caches.

The declared first trajectory has **identity momentum covariance**, initial
step size **0.05** and **three fixed leapfrog steps**. Only its step size is
adapted in discarded warm-up and then frozen. It uses the single endpoint
correction

\[
 \log\alpha=\min\{0,\Delta\log\Lambda+\Delta F
                         -\tfrac12(\|r'\|^2-\|r\|^2)\}.
\]

Keep the existing precision-Cholesky residual z and its transport unchanged.
There is no preceding proxy acceptance and no second Jacobian. All Gaussian
auxiliaries, momenta and cheap gradients are query-free. Normal finite
trajectories require one true incident-factor pass, grouped across the four
chains. An invalid path has no new endpoint that needs scoring; if an
implementation nevertheless scores its incumbent to maintain a full panel,
that repeated row must be charged. Actual grouping, including such cases,
must be reported rather than inferred from the intended panel size.

Alternate scalar transport and this full-covariance trajectory on deterministic
complete-sweep parity. Each individually preserves the same posterior, so
the periodic scan does too; its two-step skeleton is a homogeneous invariant
kernel. The composition need not itself be reversible. Use an absolute
transition index preserved by checkpoints so an interrupted continuation
does not restart the alternating pattern. Preserve the HMC step adaptation
state across warm-up resumes and freeze it before retention. A diagonal
warm-up hold must gate HMC covariance changes just as it gates every existing
covariance update. After release, parity and adaptation must not depend on
whether the previous endpoint accepted.

This is a controlled compromise, not a claim that the coordinates have equal
curvature. Log scales and transformed partial correlations are dimensionless,
but the conditional HW prior and Gaussian auxiliary observations can create
very different stiffness and correlations among them. Identity mass can force
a small common step size. Three steps with that size may behave much like a
short local proposal and fail to rotate the cloud far enough. Its outcome
would test this specified short trajectory, not rule out a better-preconditioned
or longer collapsed trajectory. The alternation also halves scalar-move
frequency, so an aggregate diagnostic change is not attributable solely to
full-covariance motion. Record the cheap Hamiltonian defect and actual accepted
cloud displacement if the implementation exposes them; final acceptance alone
cannot distinguish poor integration from a poor true-likelihood endpoint.

Independent zero-query numerical checks before implementation compared the
packed covariance Jacobian with a direct finite-difference determinant in
d=1,2,3 (absolute log-Jacobian errors below 1.1e-10). The full conditional-IW
plus collapsed-normalizer plus packed-Jacobian gradient agreed with central
differences within 6.9e-10 for nu=3.7 with singular and zero-curvature levels.
A separate |eta|=8 pullback check had maximum absolute error 1.8e-9 using the
stable sech expression. The existing HW auxiliary helper also replayed its
seeded conditional draw exactly. These are algebra checks, not sampler or
likelihood-efficiency evidence; no real likelihood was evaluated.

A concrete prior-only metric check illustrates the identity-mass limitation.
With H=0, R=I and the conditional scale mode Psi_ii/tau_i^2=kappa, the
negative q_i curvature is 2 kappa, while the negative eta_ij curvature is
kappa-j-1=nu+d-j-2. For d=13 and nu=2 these are 28 versus 2 through 13,
before adding any auxiliary-data stiffness. Dimensionless coordinates thus
already differ in curvature under this simple conditional prior. One
identity-mass leapfrog step generates exactly the proxy-gradient MALA position
proposal; its final momentum supplies the same reverse Gaussian-density
correction. The declared three steps are a trajectory-length choice, not a
separate target construction or reason to add another public proposal option.

## Next structural hypothesis: integrate the frozen likelihood quadratic

This section is a derivation only, written while the incumbent-auxiliary HMC
comparison runs. It removes the artificial Gaussian observation b and
analytically integrates the HW scale auxiliaries a. The proposal then follows
the covariance marginal of the **existing frozen likelihood quadratic**. The
true likelihood is retained through an explicit residual correction. This is
a materially different reference, not just a longer trajectory under the same
incumbent-conditioned auxiliary law.

### Held complement and term-level quadratic

Choose one fixed chart, initially component zero. For a factor incident to
level i of the updated term, write eta_f=c_f+D_f u_i. The contribution c_f
contains the fixed effects and every other random term and remains fixed
throughout the move. The frozen factor quadratic is

\[
 \widehat\ell_f(\eta)
 =g_f^T(\eta-a_f)-\tfrac12(\eta-a_f)^T W_f(\eta-a_f).
\]

Expanding it gives

\[
 \widehat\ell(U)=\mathrm{const}(c)+
 \sum_i[t_i^Tu_i-\tfrac12u_i^TH_i u_i],
 \quad
 H_i=\sum_{f\in i}D_f^TW_fD_f,
 \quad
 t_i=\sum_{f\in i}D_f^T[g_f-W_f(c_f-a_f)].
\]

This is the same live-complement conditional geometry used by the existing
quadratic coefficient kernel. Computing c_f as eta_f-D_f u_i at the incumbent
does not make it a function of the proposed u_i: hold the result fixed during
the complete path. Recompute it only for a subsequent conditional update
after other blocks may have changed. Every ordinary factor here references
at most one level of this term, which makes H block diagonal over levels.
Crossed effects in different terms are allowed because their contributions
are held in c_f. Multiple membership within one term would introduce
off-diagonal level blocks and require the corresponding joint Gaussian solve;
the displayed product of level normalizers would then be wrong.

This reference must also be identical in the trajectory, endpoint transport
and residual correction. If numerical canonicalization changes H_i, define
the term reference using that same canonical H_i and the held t_i. Do not
evaluate its residual through a separate W_f-based function that represents
a slightly different quadratic. A stable endpoint difference is

\[
 \Delta\widehat\ell
 =\sum_i\left[t_i^T(u_i'-u_i)
 -\tfrac12(u_i'-u_i)^TH_i(u_i'+u_i)\right].
\]

The constant involving c_f cancels. Any declared fixed quadratic can be used
with this exact residual correction; canonicalization changes the proposal,
not the true target, provided it is used consistently.

### Remove the HW auxiliary analytically

With P=Sigma^-1 define h_j=nu P_jj+A_j^-2. Integrating the a_j independently
in the HW prior gives, with respect to independent covariance entries,

\[
 \log p_{HW}(\Sigma)
 =-\tfrac12(\nu+2d)\log|\Sigma|
  -\tfrac12(\nu+d)\sum_j\log h_j+\mathrm{const}.
\]

Indeed the inverse-gamma integral has shape (kappa+1)/2=(nu+d)/2 and rate
h_j. No effect count n belongs in either of those prior coefficients. Its
symmetric covariance gradient is

\[
 G_{HW}=-\tfrac12(\nu+2d)P
 +\tfrac12(\nu+d)\nu\,
 P\operatorname{diag}(1/h_j)P.
\]

For R=L^-1 and B=R diag(sqrt((nu+d)nu/h_j)), the lower-factor derivative is

\[
 D_{HW}=R^T[BB^T-(\nu+2d)I].
\]

The packed-coordinate Jacobian and pullback above remain unchanged. The
existing `_huang_wand_log_density` already includes that packed Jacobian,
so its endpoint differences are an independent check, not a density to which
another copy of J should be added. Evaluate log h_j stably with the same
log-sum-exp structure as the existing marginal HW density.

### Exact conditional change of coordinates

Set Q_i=P+H_i=C_i C_i^T, V_i=Q_i^-1 and m_i=V_i t_i. For the unnormalized
quadratic likelihood the exact integral is

\[
 Z_i(\Sigma)=\int N(u;0,\Sigma)
 e^{t_i^Tu-u^TH_i u/2}\,du
 =|P|^{1/2}|Q_i|^{-1/2}e^{t_i^T V_i t_i/2}.
\]

There is no sampled observation b and no fixed-range observation-density
constant. Define z_i=C_i^T(u_i-m_i). The exact target in these coordinates is

\[
 \pi(\Sigma,z\mid\mathrm{complement})\propto
 \underbrace{p_{HW}(\Sigma)\prod_i Z_i(\Sigma)}_{\widehat\rho(\Sigma)}
 \prod_i\phi(z_i)
 \exp\{\ell(U(\Sigma,z))-\widehat\ell(U(\Sigma,z))\}.
\]

The complement-dependent constant omitted from hat ell is irrelevant within
this conditional move. It need not remain constant between different term
updates. Hold z,H,t fixed through the covariance trajectory and reconstruct
u_i'=m_i'+(C_i')^-T z_i at the endpoint.

The cheap packed density is F=log p_HW+sum_i log Z_i+J. Its Gaussian-normalizer
gradient is exactly the previous K_i=I+L^T H_i L formula with natural parameter
t_i replacing b_i; its prior gradient is the marginal HW gradient above.
No derivative of the true likelihood or of the endpoint reconstruction is
needed by the cheap force. A raw reversible, volume-preserving Hamiltonian
trajectory has the exact single endpoint log ratio

\[
 \log\alpha=\min\{0,\Delta F-\Delta k
                         +\Delta\ell-\Delta\widehat\ell\}.
\]

Alternatively, a genuinely hat-rho-reversible cheap kernel would leave only
Delta(ell-hat ell) for its outer correction. These remain distinct acceptance
routes. The original b-kernel's Delta ell alone is **not** the correction for
this different reference.

If the real incident log likelihood is exactly this quadratic plus a constant,
the residual is identically constant for every endpoint. The conditional
target factorizes into hat rho(Sigma) times independent standard-normal z.
Covariance movement then pays only its numerical Hamiltonian energy defect,
not an artificial second observation of the incumbent effects. This is the
sharp Gaussian boundary distinguishing this construction from incumbent b.
It does not make leapfrog integration exact or yield independent covariance
draws. Nor is a covariance-only trajectory an ergodic full sampler: it holds
z fixed, so the existing local coefficient kernels remain necessary.

### Singular curvature and reference propriety

PSD H_i makes every Q_i positive definite because the Gaussian prior is proper.
Thus the conditional Gaussian integral exists at every finite positive
definite Sigma even when H_i is singular. A stronger condition,
t_i in range(H_i), ensures that the quadratic is bounded above:

\[
 t_i^Tu-\tfrac12u^TH_i u
 \le\tfrac12t_i^T H_i^+t_i.
\]

The proper HW prior then makes hat rho integrable. For the existing fitted
guides this range condition follows in real arithmetic from the fitter's
projection g_f in range(W_f). If v is in null(H_i), then
sum_f ||W_f^(1/2)D_f v||^2=0, so v^T t_i=0. This proves the condition even
with crossed complementary terms and rank-deficient designs.

`QuadraticGuide` permits manually supplied finite gradients, however, and PSD
curvature alone does not imply the range condition. A linear term along a
zero-curvature direction is unbounded above, and its integrated reference
can be improper under heavy HW tails. The real target can still be proper
because the exact residual cancels this growth. A single finite reversible
Hamiltonian map with the full endpoint correction does not require a
normalizable surrogate density, but such an improper reference can generate
runaway forces and is not legitimately called a surrogate posterior. Tiny
eigenvalues or inconsistent numerical range projections can cause a similar
practical problem. Reference propriety and true-target preservation are
different assertions and should be tested separately.

### Difference from the previous attempts and bounded test

The virtual-effect Gibbs move and current b-HMC move share the conditional
reference p_IW(Sigma|a) product_i Z_i(Sigma,b_i). They hold a random prior
auxiliary and artificial observations near the incumbent cloud. Changing
their trajectory only changes exploration of that same reference. The
present construction removes both conditionings and integrates the actual
frozen quadratic. In the Gaussian-exact case it removes the covariance/z
dependence entirely, while the b-reference still leaves the full true
likelihood in its correction. This supplies a causal distinction to test.

It also reintroduces the known risks of a remote frozen quadratic. An
accurately integrated but misplaced or overly narrow reference can send
covariance and effects into regions with strongly negative true residual
change. A Gaussian-exact identity is not evidence of adequate approximation
on LNR's curved tails. A fixed chart can omit another basin, even when the
local Student mixture represents it. Start with a fixed component-zero
quadratic; selecting a chart from current responsibilities would require its
selection probability in the reverse law or an explicit augmented chart
target. Do not transfer the local mixture's correction silently to this
covariance map.

Construction reuses paid frozen W,g,a. Forming the live t once per term/chain,
marginal-HW values/gradients, dense Gaussian trajectory solves, and Delta hat
ell require no real likelihood rows. A finite endpoint still needs one true
incident-factor pass per chain, with the same grouping and rejection
accounting as the current HMC experiment. The marginal prior removes gamma
draws; it does not remove the O(J n d^3) Gaussian algebra or guarantee lower
wall time. No existing posterior starts or references become free because
the proposed correction is exact.

Before implementation, the distinguishing checks are the marginal-HW
gradient against the existing packed density, the live-complement natural
parameter on a tiny crossed Gaussian model, the direct full-target transport
Jacobian identity, and a Gaussian-exact likelihood for which
Delta ell-Delta hat ell is zero at every endpoint. Add a nonquadratic cache
and rejection check to show that the residual correction is actually used.
Any subsequent comparison should keep the declared trajectory length,
adaptation, alternation and five-thousand-draw horizon fixed so it tests this
changed reference rather than a collection of simultaneous tuning changes.

The closest general representation is the exact transported target
phi(z)p(theta)omega_theta(z) in
[Osmundsen, Kleppe and Liesenfeld (2021)](https://arxiv.org/abs/1812.07929).
Their implementation differentiates the transformed target/map and constructs
Laplace or importance-sampling geometry, so it has a different oracle and
per-force cost. [Lai, Domke and Sheldon (2024)](https://arxiv.org/abs/2410.24079)
provide exact Gaussian random-effect marginalization with graph-aware linear
algebra; the true Gaussian case applies directly, while our non-Gaussian case
retains a real endpoint correction. The value-only surrogate-data comparison
of [Murray and Adams (2010)](https://homepages.inf.ed.ac.uk/imurray2/pub/10hypers/)
also explains why posterior approximations can be poor transport maps when
the true mass lies in their tails. These sources support the mathematical
jobs and failure modes, not a likelihood-row efficiency claim for the new
reference. No code or paid experiment is established by this derivation.

## Separate integration error from residual rejection

The completed incumbent-b HMC pair gives LNR seed two Rhat 1.233 / ESS 13.05
versus 1.176 / 18.87 for scalar transport plus chart jumps. Its frozen step
size is 0.006094529, with 6,490 accepted of 10,000 production HMC attempts,
zero invalid trajectories and 40,000 cheap gradient evaluations. DDM25 has
Rhat 1.01665 / ESS 259.52 versus 1.03602 / 149.08, step size 0.016773846,
6,397 accepted of 10,000 attempts, zero invalid trajectories and 40,000
gradients. These source-14e51c16bcd6 executions used the incumbent-auxiliary
kernel; they do not evaluate the new likelihood-marginal reference. The
original [experiment ledger](EXPERIMENTS_LNR.md) retains their full costs.

The current warm-up update uses the **realized full endpoint acceptance**:

\[
 \log\epsilon_{m+1}=\log\epsilon_m+
 m^{-0.6}(\overline{I_{accepted,m}}-0.65),
\]

with the declared bounds applied afterward. Its equilibrium objective is full
acceptance near 0.65, not small proxy Hamiltonian error. Thus a small epsilon
can arise even when cheap integration is extremely accurate. For example,
take a broad Gaussian proxy and a much narrower Gaussian true target. Exact
proxy Hamiltonian flow has zero energy defect, but its residual-corrected
endpoints require a short travel time to maintain a fixed acceptance rate as
the true scale shrinks. Three fixed steps then mean a short total path, even
though the cheap flow itself has no stability restriction at that scale.

For each scored proposed endpoint define

\[
 E=\Delta F-\Delta k,\qquad
 R=\Delta\ell-\Delta\widehat\ell,\qquad
 A=E+R.
\]

For the historical b-reference R is Delta ell instead. These three quantities
are already computed by the proposal/correction; recording them adds no true
or surrogate evaluations. Invalid or unscored trajectories should have no
numeric endpoint entry. A scored outside-support endpoint can have R=-infinity
and must remain represented as a rejected paid attempt.

The minimal robust stage aggregates are:

- Number of scored endpoints and number with R=-infinity, alongside existing
  total attempts, invalid trajectories and actual acceptances.
- Sum of |E| over scored finite-energy endpoints.
- Sums of exp(min(0,E)), exp(min(0,R)) and exp(min(0,E+R)).

The three acceptance-probability sums are bounded, include an outside-support
residual as zero, and avoid infinite absolute-residual totals. Normalize them
by the scored count and report invalid rates separately. They are diagnostic
counterfactual acceptance probabilities for the *same generated endpoints*,
not three executed kernels or separate independent rejection stages. Keep the
existing accepted scale and partial-correlation displacement sums. Proposed
displacement sums would additionally distinguish a stable but timid trajectory
from large proposals mostly discarded; they are useful but not necessary to
separate integration defect from residual penalty.

If average |E| is small, proxy acceptance is near one and residual acceptance
tracks the full acceptance near 0.65, the residual controls rejection on those
endpoints. A substantial cheap acceptance loss indicates an integration-error
contribution. The two losses do not add: positive E can compensate negative R
and vice versa, so the full acceptance can exceed either component diagnostic.
Even small E at the final epsilon does not by itself prove the proxy is
nonstiff at larger epsilon. Nor does high final acceptance establish useful
cloud-orientation movement.

The old retained archives do not contain rejected HMC endpoints or their
energy/residual splits. Consecutive retained states also include local,
location and centered covariance updates. They cannot reconstruct the missing
split or attribute a displacement to one HMC attempt. Do not substitute
arbitrary cached state pairs into the HMC acceptance formula: their Gaussian
residuals generally differ, so they are not endpoints of the held-z map.

A bounded zero-query stability probe is possible if it is needed before a
future comparison. At a small declared set of already-paid states, hold the
complement and common momentum (and, for the old kernel, one common a,b draw)
fixed; evaluate only the cheap trajectories at epsilon times 1/2,1,2,4. Record
validity, |E|, proxy acceptance and proposed covariance displacement. This can
show whether larger steps are numerically feasible under the proxy at those
specific states. It cannot evaluate true residual acceptance or mixing without
paying for the new endpoints, and terminal-state reuse is diagnostic evidence,
not free fresh-run training. Such a probe is not required when the new run's
zero-overhead endpoint telemetry supplies the relevant distinction. No change
to the current acceptance-based adaptation is justified by the historical
step sizes alone.

## Conditional next discriminator: align the Gaussian endpoint roots

This is an unimplemented hypothesis, conditional on the likelihood-marginal
run showing small cheap energy defect but substantial residual rejection.
That telemetry would identify a correction bottleneck, not its cause. The
smallest distinct geometry change is to keep the covariance trajectory, force,
guide and step adaptation unchanged and replace only its endpoint coupling.
Common precision-Cholesky coordinates supply one Gaussian coupling; they need
not minimize the movement of the actual effects when covariance rotates.

For a level, write the old and proposed conditional references as
q=N(m,V), q'=N(m',V'), with roots S=chol(Q)^-T and S'=chol(Q')^-T.
Let S'^T S=U diag(sigma) V_orth^T be its singular value decomposition and set
O=U V_orth^T, its orthogonal polar factor. Propose

\[
 u'=m'+S'O S^{-1}(u-m).
\]

The existing endpoint uses O=I. The proposed O instead minimizes

\[
 E_{u\sim q}\|u'-u\|^2
 =\|m'-m\|^2+\|S'O-S\|_F^2
\]

over all orthogonal O. It is the quadratic-cost optimal Gaussian coupling.
Both references have positive-definite covariance even for singular frozen
H, because Q=Sigma^-1+H is positive definite. Hence S'^T S is nonsingular,
all its singular values are positive, and its polar factor is unique in real
arithmetic. Reversing endpoints transposes the matrix and gives O_reverse=O^T.
The resulting reverse affine map is exactly the inverse. No extra determinant
sign adjustment or singular-value truncation belongs in this construction.

The target guarantee follows from an endpoint lift, without claiming a single
global standardized coordinate. Write the exact conditional density as

\[
 \pi(\theta,U)\propto e^{F(\theta)}
       \prod_i q_{i,\theta}(u_i)e^{R(U)},\qquad
 R(U)=\ell(U)-\widehat\ell(U).
\]

The frozen H and live natural terms t depend only on the held complementary
coefficients: subtracting the current term contribution from each predictor
recovers that complement. Thus the cheap covariance leapfrog map on
(theta,r), with final momentum flip, is independent of U and is a reversible,
volume-preserving involution. Lift it by the affine endpoint maps above.
The full derivative is block triangular, with determinant magnitude

\[
 |J|=\prod_i |S_i'|/|S_i|
      =\prod_i\sqrt{|V_i'|/|V_i|}.
\]

Derivatives of O, means and roots with respect to theta are in the off-diagonal
block; they add no determinant term. Gaussian pushforward gives
q_i'(u_i') |S_i'|/|S_i|=q_i(u_i). It therefore cancels this Jacobian in the
extended target ratio, leaving exactly the existing single correction

\[
 \log\alpha=\min(0,\Delta F-\Delta k+\Delta R).
\]

The residual must be evaluated at the newly aligned endpoint. Its mean and
quadratic use the same held t,H as the force. Pairwise reverse consistency is
sufficient: transports around a three-covariance cycle need not compose to
identity. This proof would need revisiting if the cheap covariance proposal
or mass started depending on the actual U or on a proposed-state choice of
guide. It does not license a state-dependent reference refresh.

There is a free *diagnostic of the coupling geometry*, not of acceptance.
For any supplied old/new conditional roots, the reduction in reference-expected
squared movement from replacing O=I is

\[
 D_{\rm excess}=2\{\|S'^T S\|_* -\operatorname{tr}(S'^T S)\}\geq0.
\]

Compare it with the original total displacement
||m'-m||^2+||S'-S||_F^2. A negligible fraction would rule out a substantial
benefit from this mechanism at those endpoints. A large fraction would show
avoidable root motion, but would not prove reduced residual error: the bound
is averaged under q, uses Euclidean distances in the declared unconstrained
coordinates, and ignores the unknown direction of the residual gradient.
It also cannot repair a poor reference mean or missing nonlinear ridge.
Minimum effect displacement is not maximum covariance mixing or minimum
asymptotic variance. Already-paid arbitrary state pairs can describe this
geometry; they cannot supply HMC acceptance evidence. Replaying a cheap
covariance trajectory at paid states can supply coherent hypothetical endpoint
roots without real queries, but the aligned endpoint likelihood remains unpaid.

The Euclidean objective depends on coefficient units. If alignment is selected
for a test, use the existing term calibration as its one fixed metric,
M=diag(A_j^-2), rather than introduce a metric option. Replace the polar matrix
by S'^T M S. This minimizes

\[
 E_q\|u'-u\|_M^2
 =\|m'-m\|_M^2+\|M^{1/2}(S'O-S)\|_F^2,
\quad
 D_{{\rm excess},M}
 =2\{\|S'^TMS\|_*-\operatorname{tr}(S'^TMS)\}.
\]

M is positive definite and fixed independently of the actual effects and
covariance proposal. The reverse polar factor still transposes, and all
Gaussian pushforward and Jacobian cancellations above remain unchanged.
Consistent diagonal changes of coefficient units, with the same changes to A,
leave this objective and map unchanged after transforming back. Multiplying M
by a positive scalar also leaves O unchanged. Computing the matrix only adds
fixed row scaling of the two roots. This removes a units ambiguity; it does
not establish that prior calibration identifies the unknown residual-sensitive
directions. Measure the calibrated excess fraction before proposing a paid
comparison. No new metric fit, adaptation or public tuning parameter is needed.

Implementation would add two triangular inverse-root solves and one d-by-d SVD
per affected level at the endpoint, with no SVD inside the leapfrog path and
no extra true likelihood row. The present 4,000-HMC-update schedule would mean
304,000 level SVDs for the 19-level LNR term across four chains, or 400,000 for
DDM25's 25 levels, including discarded warm-up. This algebra must earn its wall
cost. Before any paid comparison, consequential checks are the reverse map,
Gaussian pushforward and full lifted-target/Jacobian identity on noncommuting
covariances, followed by one non-Gaussian endpoint/cache replay. No such test
or implementation has been performed for this hypothesis.

Tempering the quadratic is a less isolated change. A fixed beta would replace
Q by P+beta H, m by Q^-1 beta t, and R by ell-beta hatell; full correction would
remain exact. But it changes both the covariance force and coefficient map.
In particular, beta<1 destroys exact covariance/effect decoupling when the
original quadratic equals the real likelihood. Reducing H can increase the
effect movement induced by covariance, so it need not reduce residual rejection.
This is different from the standard framework's fitted beta for a local
surrogate-GESS specialist: that beta minimizes correction differences on a
paid calibration tape for a different proposal. Its fit is not an optimal
temperature for the moving covariance transport. No beta ladder is proposed.

[Bhatia, Jain and Lim (2019)](https://arxiv.org/abs/1712.01504) give the
Bures-Wasserstein/orthogonal-Procrustes matrix result underlying the minimum
squared Gaussian displacement. Its oracle is matrix algebra, its optimized
metric is transport cost, and it gives no MCMC efficiency theorem. Recent
[transport-map MCMC work (2026)](https://academic.oup.com/gji/article/245/1/ggag002/8414070)
uses true density values, learned invertible maps and MH corrections; fixed
maps preserve the target. It reports autocorrelation and training/evaluation
time, including non-negligible map training, rather than our one-endpoint
Gaussian coupling or likelihood-row advantage. These sources support the
geometry and correction principles separately; the endpoint-lift argument
above establishes this particular proposal's exactness.

## Pretest schedule change: supplement scalar transport

The [saved-draw diagnosis](../output/lmm-lnr-study/probe-marginal-residual.json)
shows that the second-seed marginal-HMC run changes the previously limiting
local-cloud correlations `(12,2)`, `(12,3)`, `(12,5)` and `(12,6)` from ESS
19--21 to 79--86, while neutral nondecision-time log variance deteriorates
from ESS 35.59 to 14.37. These remain incompletely mixed draws. The previous
schedule replaced half the scalar moves with HMC. Its frozen neutral-scale
selection probability also changed from 0.320719 to 0.179754, reducing expected
scalar attempts on that coordinate by 72.0%; accuracy-scale attempts fell
46.5%. These changes suggest competing movement requirements, without proving
that scalar frequency caused the remaining variance discrepancy.

The saved movement counters require care: total accepted squared log-scale
movement across chains falls from 248.46 to 151.14, but the latter pools both
kernels. Subtracting the separately recorded HMC contribution 50.91 gives
100.22 for scalar transport alone. These are summed accepted squared changes,
not acceptance counts or stationary efficiency estimates.

The selected bounded change retains scalar transport on **every sweep where
covariance updates are enabled** and adds the unchanged three-step marginal-HMC update on even
absolute sweeps, ordered HMC then scalar. Each kernel preserves the same
conditional posterior, so their composition does too; mutual commutation or
reversibility of the composition is unnecessary. Scalar transport uses the
state and caches returned by HMC, including its rejected incumbent. The
diagonal covariance hold still gates both moves. HMC step adaptation remains
restricted to discarded warm-up, scalar weights freeze before retention,
and checkpointed warm-up/retained counts preserve absolute parity. The
fingerprint records `hamiltonian_schedule="supplement_scalar"`, preventing
continuation of the older alternating schedule under new semantics.

For four chains, 6,000 warm-up sweeps with the first 3,000 held, and 5,000
retained draws, this adds 4,000 scalar passes: **304,000 LNR rows** or
**400,000 DDM25 rows**. The all-finite scheduled totals become **2,609,764**
and **3,412,900**, about 13.2% more complete work; production cost rises
16.7%. Every additional endpoint is charged, and actual costs/grouping still
reflect invalid HMC paths. This is a higher-cost test of complementary jobs,
not an equal-budget comparison or a claim of improved ESS per row. Fresh
second-seed runs use the same guide-construction, trajectory and adaptation
policies and retention horizon, rebuilding their guides with charged fresh
warm-up; alignment is not introduced.

Before those runs, read-only transition review and the focused continuation
test confirmed hold/release gating, warm-up freeze, uninterrupted/resumed
parity, atomic caches and the extra 32 toy factor rows. Pooled structural
movement counts both component updates on even sweeps; separate HMC counters
remain available. The non-HMC transition branches retain their previous RNG
paths and checkpoint fields. No new real likelihood calls were needed for
this schedule analysis.
