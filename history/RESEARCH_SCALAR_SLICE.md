# Scalar scale proposals conditioned on the Gaussian auxiliary marginal

This is a derivation and proposed mechanism test, with no engine implementation
or likelihood evaluation. It keeps the existing scalar transport's geometry,
coordinate allocation and one real endpoint bill. The proposed change is to
choose that endpoint using the Gaussian auxiliary marginal as well as the HW
prior. This is plausible when that marginal is informative; no current scalar
telemetry establishes that it is the dominant rejection term.

For one term, hold its correlation matrix R, other marginal scales, all other
graph coefficients and frozen curvature H_i fixed. The existing
`graph_transport.surrogate_scale_update` refreshes

\[
b_i\mid u_i\sim N(H_i u_i,H_i),\quad
Q_i(\Sigma)=\Sigma^{-1}+H_i,
\quad m_i=Q_i^{-1}b_i,
\quad z_i=\operatorname{chol}(Q_i)^T(u_i-m_i).
\]

Singular H uses its fixed range measure. Each finite covariance gives Q_i>0.
The augmented density in covariance and z coordinates contains

\[
p_{\rm HW}(\Sigma)\prod_i Z_i(\Sigma;b_i)\phi(z_i)
\exp\{\ell(U(\Sigma,b,z))\},
\qquad
\log Z_i=\tfrac12(\log|P|-\log|Q_i|+b_i^TQ_i^{-1}b_i)+c_i.
\]

The constants c_i depend on b_i,H_i but not covariance. The actual likelihood
uses the existing graph predictor, including held complementary coefficients;
no decoder Jacobian or additional Gaussian prior term is introduced.

For the selected coordinate j, let x=log(tau_j), r_j=(R^-1)_jj and
B_j=nu*r_j*A_j^2. The [existing conditional-prior derivation](RESEARCH_CROSSED.md)
gives tau_j^2/B_j ~ BetaPrime(1/2,(nu+d-1)/2). Its density with respect to dx is

\[
\log p_j(x\mid R)
=x-\tfrac{\nu+d}{2}\log\!\left(1+e^{2x}/B_j\right)+c,
\quad
F_j(x)=\log p_j(x\mid R)+\sum_i\log Z_i(\Sigma(x);b_i).
\]

Use `logaddexp(0,2*x-log(B_j))` for the prior term. Its x Jacobian is already
included. No extra HW auxiliary variable a is conditioned on in this route.
At fixed R the other-scale prior factors are constant. F is a proper reference:
writing H_i=B_i B_i^T and auxiliary y_i=B_i^T u_i+epsilon_i gives covariance
I+B_i^T Sigma B_i >= I, so its Gaussian density is uniformly bounded above;
the scalar HW prior is proper. This avoids the possible unbounded linear
null-curvature term in an arbitrary fitted likelihood quadratic.

Let K_b be **reversible** with respect to exp(F_j(x)) dx. Hold b and the original
z fixed throughout K_b and reconstruct its endpoint u_i'. Detailed balance
gives exp(F(x))K_b(x,dx')=exp(F(x'))K_b(x',dx), hence the complete MH ratio is

\[
\alpha=1\wedge\exp\{\ell(U')-\ell(U)\}.
\]

There is no remaining log Z, prior, Jacobian or slice-density correction. By
comparison, the current independent prior proposal accepts with
1 wedge exp(delta ell+delta sum log Z). It is legitimate that b depends on the
incumbent effects: b was drawn from its declared exact augmentation. Replacing
H by an incumbent-dependent fitted matrix without including that adaptation
in the augmented law would not have the same proof. Likewise b must not be
redrawn at proposed trial covariances, and trial effects must not replace the
original fixed z.

## One scalar slice transition

Fix width w=1 and expansion limit m=32 for the proposed probe. Draw log y=F(x0)
minus an independent Exp(1). Position an interval randomly as L=x0-w*U,
R=L+w. Independently draw J uniformly from {0,...,m-1}, K=m-1-J. Step left
while J>0 and F(L)>log y, and right while K>0 and F(R)>log y, decreasing each
budget after its step. Then draw x' uniformly from the interval. If F(x') is
below the height, shrink the side containing x', retaining x0, and repeat.
Use uncapped shrinkage; the finite randomized expansion budget bounds the
maximum interval width, not the number of density evaluations.

[Neal (2003), Figures 3 and 5 and Section 4.3](https://arxiv.org/pdf/physics/0009028)
provides this reversible finite-expansion construction. Random placement and
random division of the expansion budget are both required. It does not require
the slice to be connected or the density to be log concave. Numerical trouble
must not silently create arbitrary truncation or choose a different reference.
The mathematical kernel retains support through repeated transitions, but
finite-width moves can still cross separated regions extremely slowly.

One or any fixed number k of applications of the **same** K_b is reversible:
(K_b^k)*=K_b^k. A state-independent mixture of such powers also is reversible.
Keep b,z fixed throughout and make only the final real endpoint correction.
In contrast, a deterministic sequence of different coordinate kernels is
generally invariant but not reversible, so the same endpoint MH cancellation
does not follow. Repeated random-scan kernels with fixed coordinate weights,
or an explicitly symmetric sequence, have a separate reversible construction;
neither is needed for the first scalar test. Stopping a cheap subchain based on
its realized progress would require another proof.

## Why this may help, and what it cannot fix

With an informative auxiliary marginal, an independent HW scale draw can
land well outside exp(F), wasting a real likelihood evaluation. A cheap slice
adapts its distance to that scalar conditional before paying. It still moves
all levels' coefficients coherently and can alter several coefficient
coordinates through the full Q_i, despite changing only one covariance scale.
Unlike the previous virtual-effect/full-covariance Gibbs proposal, it removes
that virtual data-augmentation step and controls a single selected scale.
Unlike the tested covariance HMC, it has no integration error or force tuning,
does not simultaneously move all covariance coordinates, and need not replace
half the established scalar passes. These differences justify a discriminator,
not a prediction of a large 5,000-draw improvement.

Two limits prevent a universal efficiency claim. If H=0 and the real likelihood
is constant, the current proposal independently redraws the exact conditional
prior and always accepts; a bounded-width slice adds correlation and algebra.
If H is extremely strong, b nearly fixes the effects, exp(F) approaches their
centered conditional covariance posterior, and the new move can repeat work
already done by centered HW scans. It does not remove auxiliary pinning or
solve missing local modes. Most importantly, a negative delta log Z can be
offset by a positive delta real likelihood in the existing joint acceptance.
Low hypothetical Z-only acceptance is therefore not evidence that its real
endpoint was wasted, and conditioning proposals on Z need not help.

The paired probe will share b, selected j, old state and canonical z between
the current prior endpoint and one slice endpoint. It will use four chains
times eight replicates at each already-paid scalar+jumps and marginal-HMC
terminal parent for LNR and DDM25. Actual endpoint scoring is a separate,
explicitly charged step; preparation alone must call no likelihood. Compare
full acceptance probabilities and their product with squared log-scale and
raw cloud-variance/correlation movement, with results separated by parent.
These are conditional measurements, not stationary ESS or mixing estimates.

## Cost and source scope

All slice heights and shrinkage trials evaluate only analytic Gaussian
normalizers. With straightforward dense solves, T trial values cost
O(T*n*d^3) matrix work per chain; cache the original conditional and the accepted
trial's factor/mean for endpoint reconstruction. Fixed H and graph incidence
are reused. Changing one scale changes Sigma by rank at most two, suggesting
a later rank-update optimization, but no such numerical path is required to
test the mechanism. Record T and wall time: zero likelihood rows is not zero
computation. Valid endpoints remain one incident-factor row per chain, grouped
across chains, with no current likelihood reevaluation. Different terms still
need sequential conditional updates and their own paid incident-factor passes.

There is a more specific O(n) scalar evaluator, derived before implementation.
Put r=tau_j'/tau_j and partition the *old* precision P on j versus the other
coordinates. For each level write p=P_{-j,j}, h=H_{-j,j},
B=P_{-j,-j}+H_{-j,-j}, and natural auxiliary b_i=(v_j,v_-). Precompute

\[
a=P_{jj}-p^TB^{-1}p,\quad b=-p^TB^{-1}h,\quad
d=H_{jj}-h^TB^{-1}h,\qquad
e_0=v_j-h^TB^{-1}v_-,\quad e_1=-p^TB^{-1}v_-.
\]

Here the scalar coefficient b is distinct from the auxiliary vector b_i.
The Schur complement of Q' is T(r)/r^2, where T(r)=a+2br+dr^2, and its
conditional natural coordinate is e_0+e_1/r. The -2 log r changes in log|P'|
and log|Q'| cancel. Therefore

\[
\Delta\sum_i\log Z_i
=-\tfrac12\sum_i\log\frac{T_i(r)}{T_i(1)}
+\tfrac12\sum_i\left\{
\frac{(e_{1i}+e_{0i}r)^2}{T_i(r)}
-\frac{(e_{1i}+e_{0i})^2}{T_i(1)}\right\}.
\]

The 2-by-2 matrix with entries (a,b;b,d) is PSD: it is the Schur complement
of the sum of P and H embedded on separate j coordinates but a shared remaining
block. Thus a>0, d>=0 and b^2<=a*d in exact arithmetic. H=0 gives d=b=e_0=0
and a constant Z. One factorization with three right-hand sides per level
precomputes the coefficients; slice trial values then cost O(n), with no
matrix solves. Original/new full Q solves remain necessary only to transport
the final actual effects. This makes multiple cheap trials a different cost
proposition from repeated dense full-covariance calculations. Subtractive
cancellation in a,d or in T must trigger a checked dense calculation, not
clipping that silently changes the reference. The proposed probe first uses
the dense law and checks this identity independently; no active implementation
is made here.

[Murray and Adams (2010)](https://proceedings.neurips.cc/paper_files/paper/2010/file/4d5b995358e7798bc7e9d9db83c612a5-Paper.pdf)
supplies the surrogate-data transform, values-only hyperparameter sampling and
its dependence on auxiliary noise. Its scalar slice uses the real likelihood
inside its brackets and therefore has a variable real query bill. This proposal
slices the cheap marginal only, with one endpoint correction.

The current primary-source search also found
[Bitterlich, Rudolf and Sprungk (2025), Delayed Acceptance Slice Sampling](https://arxiv.org/html/2512.17868v1).
It analyzes value-only delayed-acceptance hybrid slice constructions, including
reversibility/ergodicity under its stated support assumptions. Its ideal-slice
ordering theorem concerns its paired DA schemes; it does not establish that
this finite-step auxiliary-marginal proposal dominates our prior independence
move. Its joint cheap/residual slice algorithms can repeat true density checks,
unlike the single corrected endpoint considered here.

[Beresova et al. (2026)](https://arxiv.org/html/2606.14743v1)
studies a frozen cheap Hamiltonian subchain with exact endpoint correction.
Its real oracle is black-box forward values and its cheap forces come from a
trained neural surrogate. The reversible-subchain cancellation is related;
its empirical wall-time results do not predict our row-budget mixing.

## Independent scalar-normalizer audit before implementation

The fast identity checks algebraically. Ordering the changed coordinate first,
the Schur complement of the fixed rest block is `T(r)/r^2`, and the reduced
natural parameter is `(e1+e0*r)/r`. The remaining quadratic term
`n_rest' B^-1 n_rest` is constant. Each prior precision determinant changes by
`-2 log(r)`, exactly cancelling that term from the Schur log determinant.
This yields the stated difference using only five cached coefficients per
level and O(number of levels) arithmetic per scalar trial.

The coefficient matrix `[[a,b],[b,d]]` is the Schur complement of the sum of
the embedded prior-precision and curvature matrices. Both are PSD, with the
prior block strictly positive definite, so `a>0`, `d>=0`, and `b^2<=a*d`.
More strongly, `T(r)>=P_jj-p' P_rest^-1 p>0` for every real finite r. These
are exact-arithmetic properties; a numerically negative coefficient is an
error signal, not permission to clip the reference.

A zero-query check with seed 73012 evaluated 1,296 combinations: dimensions
1, 2 and 13, every coordinate, zero/rank-deficient/full curvature where
available, three level factors, and log scale ratios
`[-10,-6,-2,-.01,0,.01,2,6,10]`. Prior covariances had nominal spectral
conditioning 1, 10^6 or 10^12 before fixed diagonal rescaling. Using Cholesky
solves for the rest block, maximum disagreement with the existing full
precision-based Gaussian normalizer was respectively **3.6e-14**, **2.3e-10**
and **2.6e-4**. All positivity checks passed: positivity alone does not guard
against cancellation error.

The full precision calculation is not a numerical ground truth in the last
regime. A 70-digit Decimal check of the largest-disagreement case (dimension
13, rank-six curvature, coordinate 6, log ratio -0.01) gives
`Delta log Z=-0.000135603956017774`. Fast Schur evaluation differs by
`-5.19e-8`; the full precision calculation differs by `+2.5073e-4` and even
has the wrong sign. The covariance form `K=I+L'HL` differs by `1.7e-15`
there. Conversely, some large-ratio cases produce about `6.1e-7` disagreement
between that covariance form and the other two calculations; changing the
formula is not a universal accuracy guarantee.

An implementation therefore needs cancellation/conditioning checks as well
as finite/positive checks, with a more stable full calculation when needed.
Potential losses occur in the subtractions defining a and d, in `T(r)`, and
in subtracting nearly equal quadratic ratios near r=1. A fallback must retain
the same H and natural parameter; replacing negative values by zero changes
the reference and invalidates the intended cancellation. These numerical
tests made no real likelihood calls and introduced no active-engine change.

## Stable rank-one Gaussian marginal: proof before implementation

The precision Schur identity can instead be evaluated by splitting the latent
standard-normal coordinates before marginalizing. This retains the same
Gaussian augmentation and scalar slice target, without constructing the
precision-Schur coefficients or subtracting their nearly equal terms.

Use the already-cached noise factor N_i, so H_i=N_i N_i^T. Draw and hold

\[
y_i=N_i^T u_i+\xi_i,\quad \xi_i\sim N(0,I),\qquad b_i=N_i y_i.
\]

The conditional actual-effect natural parameter is b_i, just as before.
Square N_i is allowed even when H_i is singular: components of y in ker(N_i)
are independent ancillary standard normals. They integrate to one and do not
alter the original target, the conditional U law or the scalar MH correction.
Holding y fixed implies holding b fixed throughout the proposal.

Write the covariance factor as L=D_tau C, with C the lower correlation factor.
Let k be row j of C, regarded as a column vector, so ||k||=1 and k_j>0.
Set L_- to L with row j zero. L_- and k depend only on the held correlation
and other scales, not on the changing tau_j. For each level define

\[
A_i=N_i^T L_-,\quad q_i=A_i k,\quad
v_i=A_j^{\rm HW}N_i^T e_j,\quad r=\tau_j/A_j^{\rm HW}.
\]

Then N_i^T L=A_i+r v_i k^T. Take any orthonormal columns Q_perp spanning
k-perp. Since I=Q_perp Q_perp^T+k k^T,

\[
I+N_i^T\Sigma N_i
=B_i+(q_i+r v_i)(q_i+r v_i)^T,\qquad
B_i=I+(A_iQ_\perp)(A_iQ_\perp)^T.
\]

A stable choice is the Householder matrix I-2hh^T, with
h=(k+e_j)/||k+e_j||: it sends k to -e_j, and its columns except j span k-perp.
The denominator is at least sqrt(2) in exact arithmetic. Form A_i Q_perp
directly; forming A_i A_i^T-q_i q_i^T would reintroduce cancellation.

Whiten q_i,v_i,y_i with chol(B_i)^-1 and denote the whitened vectors by
q,v,y. B_i>=I and is constant for every trial x=log(tau_j). Put w=q+r v,
T=1+||w||^2. The determinant lemma and Sherman--Morrison identity give

\[
\log Z_i(x)=-\tfrac12\log T
-\tfrac12\|y\|^2+\tfrac12\frac{(y^Tw)^2}{T}+c_i,
\]

where c_i is independent of x. Equivalently, omitting the additional fixed
||y||² term yields the numerator (e_1+r e_0)^2/T with e_1=y^Tq,e_0=y^Tv.
For numerical evaluation, prefer the positive quadratic decomposition.
If s=||w||>0, d=w/s and alpha=y^Td, then

\[
\log Z_i(x)=-\tfrac12\log(1+s^2)
-\tfrac12\left\{\|y-\alpha d\|^2+
                  \frac{\alpha^2}{1+s^2}\right\}+c_i.
\]

This avoids subtracting two large squared norms. At w=0 it is simply
-||y||²/2+c_i. Compute norms with scaled/hypot arithmetic and
log(1+s²)=logaddexp(0,2 log s). For large positive t=log r, compute
w_scaled=q*exp(-t)+v, its direction, and log s=t+log||w_scaled||;
the direction is unchanged by the positive scaling. If v is exactly zero,
the entire marginal is independent of this scale and should be evaluated as
that constant, avoiding artificial underflow in a pointless scaling step.
The scaled denominator/direction must not be clipped into a different law.

This construction needs one fixed B_i factorization and three whitened
right-hand sides per level; each scalar trial takes O(n*d) vector arithmetic.
The original/new Q conditionals are still needed only at the actual transport
endpoints, with the same b=N y and canonical z. No precision matrix is needed
inside the scalar density evaluation. There is no approximation or new target
term, and the final MH ratio remains delta real likelihood only.

The decomposition removes the identified subtractive Schur construction.
B>=I is not a universal conditioning guarantee: its largest eigenvalue can
still be huge, and forming a large Gram matrix can lose small directions in
floating point. Likewise a vector projection can lose relative precision when
its true residual is tiny. Numerical checks must compare against independent
or high-precision calculations; no claim of exact floating-point arithmetic
or universal fallback accuracy follows from this proof.

The independent zero-query check is saved as
`output/lmm-lnr-study/probe-scalar-rank-one.py` and its JSON record. Seed
2026090802 covers 705 combinations of dimensions 1/2/13, nominal covariance
conditioning 1/10^6/10^12, zero/singular/full noise, every coordinate and log
scale ratios -10/-.01/0/.01/10. Differences from direct double-precision
Gaussian observation marginalization are at most 5.33e-15 for ratios within
.01 of zero. At the largest overall discrepancy, ratio exp(10), a 70-digit
Decimal calculation gives rank-one error 8.37e-17 and direct double-precision
error 9.20e-8. Zero curvature remains constant at log scales +/-1000.

Replaying the previously audited dimension-13/rank-six Schur failure gives
rank-one delta log Z = -0.00013560395601786013, versus the independent
70-digit observation-reference value -0.000135603956017774463, an error of
8.57e-17. The same saved N,L,U,xi are used with explicit y=N^T U+xi; the old
natural H U+N xi differs from N y only by floating rounding. These checks
support the stable formulation for the identified failure without claiming
universal numerical accuracy. They made zero real likelihood calls.

For the implementation, if the computed correlation row has norm c differing
from one by rounding, use k/c in the orthogonal split and multiply v by c.
This retains the original row contribution tau_j*k exactly in the intended
algebra while providing the normalized Householder direction. The prior
conditional continues to use the original correlation factor.

## Exact inner transitions and the next scalar discriminator

This review uses current primary sources and the 49-run evidence snapshot. It
adds no implementation or likelihood queries. The tested auxiliary scalar
slice gives LNR density Rhat 1.128 / ESS 21.46, with neutral cloud variance
1.125 / 23.26, despite approximately 0.65 endpoint acceptance. More cheap
steps are therefore a hypothesis about proposal distance, not an established
explanation of the remaining discrepancy.

At fixed y, actual standardized effects z, correlation R and complementary
graph coefficients, write x=log(tau) and

\[
\rho_y(x)\propto p_{\rm HW}(x\mid R)\prod_i Z_i(x;y_i),\qquad
\pi_y(x\mid z)\propto\rho_y(x)L(U(x,y,z)).
\]

Any rho_y-reversible endpoint proposal K gives the same correction Delta ell.
Reversibility, rather than invariance alone, is what removes the generally
intractable endpoint proposal ratio. For reversible scalar conditional kernels
K_j, the following constructions have a direct proof by taking adjoints:

- A fixed power K_j^k repeats one selected coordinate. Its stable rank-one
  setup can be reused; each extra density trial is O(n*d).
- With fixed coordinate probabilities, K=sum_j p_j K_j is self-adjoint, hence
  every fixed power K^k is. Coordinate geometry must be rebuilt when another
  coordinate changes; the present implementation would pay O(n*d^3) setup
  per selected coordinate, despite no additional real endpoint rows.
- An average over uniformly random permutations is self-adjoint because every
  order and its reverse have equal probability. A fixed ordered sweep alone
  is generally not. A 50/50 mixture of a particular order and its reverse,
  or a palindromic sweep, is also self-adjoint. Weighted sampling without
  replacement does not generally assign equal mass to reversed orders.

These are alternative mathematical constructions, not proposed API options.
All inner states use the original y,z; an outer rejection restores the original
covariance, effects and likelihood cache. Continuing a rejected inner endpoint
as a separate persistent coarse state would need an extended-state proof.
A fixed, state-independent distribution over lengths is valid. Stopping at a
measured displacement, acceptance count or apparent convergence is not covered.
Each final term endpoint still pays one row per incident factor and chain,
grouped across chains exactly as now. Inner mixing alone does not increase
within-factor batch size.

There is no monotonic full-target mixing theorem here. Under a stationary
reference, for any scalar feature f,

\[
E_\rho[(f(X_k)-f(X_0))^2]
=2\operatorname{Var}_\rho(f)-2\operatorname{Cov}_\rho(f(X_0),f(X_k)).
\]

If those correlations are nonnegative, independence limits the reference
movement to twice its variance. Powers can remove inner autocorrelation but
cannot enlarge a narrow fixed-y conditional. Moreover, actual endpoints start
under pi rather than rho and receive another MH correction. Ordering reference
correlations, or even reference expected movement, does not order corrected
ESS. The ideal one-dimensional Gaussian slice already has zero lag-one
correlation for its centered linear coordinate, although squared features can
remain correlated. This makes a power-four probe informative but prevents an
automatic fourfold-distance prediction.

### Priority: remove auxiliary pinning at the scalar boundary

The smaller structural comparison holds the fitted factor quadratics and the
same selected scalar coordinate, but replaces incumbent-generated y by the
frozen likelihood's conditional natural parameter t. With the complementary
coefficients fixed,

\[
\hat\ell(U)=\sum_i(t_i^T U_i-\tfrac12U_i^T H_iU_i),\quad
Q_i=P+H_i,\quad m_i=Q_i^{-1}t_i,\quad
z_i=\operatorname{chol}(Q_i)^T(U_i-m_i).
\]

Slice x_j under the scalar HW prior times

\[
\prod_i Z_i(x;t_i),\qquad
\log Z_i=\tfrac12(\log|P|-\log|Q_i|+t_i^Tm_i)+c_i,
\]

then reconstruct the actual U from the original z. Its exact correction is
**Delta ell minus Delta hat-ell**. No auxiliary y is drawn or held. If the true
conditional likelihood is precisely the fitted quadratic, the residual is
constant and every finite proposed endpoint accepts: covariance and z are
independent under this exact transformed Gaussian target. The current
incumbent-data construction lacks this perfect-quadratic decoupling because
its outer correction still contains Delta ell.

This is the same posterior-reference factorization used by the tested
likelihood-marginal covariance HMC, but a different cheap transition: one
selected scalar slice, fixed R, no leapfrog or momentum, and the established
scalar frequency. Thus it isolates the reference augmentation while retaining
the scalar job, instead of attributing the full-covariance HMC result to
marginalization alone. A wrongly located fitted natural parameter can still
create a bad residual transport; exact correction ensures the target, not
practical robustness.

Properness matters for a slice reference. For the fitted guide in exact
arithmetic, projected factor gradients lie in their curvature ranges, so the
conditional t_i lies in range(H_i), the exponential quadratic is bounded, and
the Gaussian integral times the proper HW prior is proper. An arbitrary manual
PSD guide with t outside that range does not share the guarantee. Numerical
rank handling must retain the declared quadratic; silently projecting a new t
would change the reference being tested. Endpoint and range checks therefore
precede any paid comparison. The oracle remains true likelihood values only;
all slice trial values use Gaussian algebra. The paired endpoint probe must
charge every subsequently scored candidate and distinguish known paid starts
from a fresh pipeline.

### Secondary constructions, without a tuning ladder

A fixed-direction slice x'=x+s*v is reversible on its affine line: the change
of coordinates has a constant Jacobian. The direction must be fixed or frozen
from discarded warm-up, or selected by a state-independent law. A common
log-scale direction v=1 gives Sigma(s)=exp(2s)Sigma(0). Prediagonalizing
C_i=N_i^T Sigma(0) N_i=V_i diag(lambda_i) V_i^T gives the auxiliary marginal

\[
\log Z_i(s)=-\tfrac12\sum_k\log(1+e^{2s}\lambda_{ik})
-\tfrac12\sum_k\frac{(V_i^T y_i)_k^2}{1+e^{2s}\lambda_{ik}}+c_i.
\]

Setup costs O(n*d^3), trials O(n*d), and the full HW log-scale prior along the
line must be included. This moves collective scale cheaply, but can disturb
already-well-mixed coordinates. It is a secondary untested direction, not a
remedy established by the neutral-shift diagnostic.

Tempered transitions can also remain value-only at the final endpoint, but
need an additional path correction. Define cheap bridges rho_i, with rho_0=rho_y;
for example temper only Z while retaining the proper HW prior. An upward path
x_0,...,x_l and adjoint downward path x_l=y_l,...,y_0 has cheap log ratio

\[
A=\sum_{i=1}^l
\{\log\rho_i(x_{i-1})-\log\rho_{i-1}(x_{i-1})
+\log\rho_{i-1}(y_{i-1})-\log\rho_i(y_{i-1})\}.
\]

A cheap accept/reject using A first produces a rho_0-reversible kernel, then
Delta ell corrects its endpoint. Alternatively the raw path and its reverse
can receive one full acceptance using A+Delta ell. This is not the same as
running arbitrary temperature-dependent kernels and applying Delta ell only.
Normalizing constants cancel. All path calculations can use cheap densities,
but extra bridges add geometry work and need adequate overlap. Current evidence
shows collective scale variation rather than a demonstrated multimodal cheap
scalar reference, so a temperature ladder is not the next minimal test.

### Primary-source scope

| Source | Oracle and guarantee | Costs, batching and actual objective |
|---|---|---|
| [Beresova et al., 2026](https://arxiv.org/html/2606.14743v1), Sections 4.5–5 | Black-box forward values; neural-surrogate AD forces. Fixed finite HMC subchains are exact after the endpoint density-ratio correction; learning stops after burn-in. | J inner trajectories require J*(L+1) cheap gradient calls, with at most one new expensive endpoint when the subchain moves. Shared training across parallel chains is not same-site batching. Studies IAT/ESS and wall cost, not generic factor-row minimization. |
| [Bitterlich, Rudolf and Sprungk, 2025](https://arxiv.org/html/2512.17868v1) | Cheap and exact density values; delayed-acceptance hybrid slice kernels have stated reversibility/ergodicity guarantees. | Slice trials may repeat exact-density checks. Their ideal-slice ordering compares specified DA constructions; it does not prove dominance of our finite scalar powers or marginal transport over prior independence. |
| [Kruse et al., 2025](https://publikationen.bibliothek.kit.edu/1000184542/165219787) | Forward simulator values at several fidelities plus a GP coarse surrogate; preserves the underlying MLDA decision process. | Prefetches alternative future endpoints, including discarded branches. Optimizes strong-scaling wall time; speculative simulator rows must still be charged. Parallel simulator tasks do not establish within-factor batching gains. |
| [Rudolph et al., 2024](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2024WR037735) | Hydrological model values at multiple resolutions. Includes fixed-subchain MLDA as a Bayesian comparator; its proposed threshold-based MLGLUE is a separate approximate inference construction. | Compares inversion cost and uncertainty output across model resolutions. Threshold rejection cannot be imported as exact HW-target correction; no cheap fidelity hierarchy is supplied by our arbitrary callback. |
| [Lykkegaard et al., 2023](https://epubs.siam.org/doi/10.1137/22M1476770), Sections 2.2–2.3 | Density values across model levels; finite surrogate transitions restart at the current fine state and satisfy detailed balance. | One corrected higher-level endpoint can amortize fixed or independent-random lower-level work. Retaining rejected coarse states without the required construction can bias the fine chain. Optimizes simulation work and multilevel estimator variance. |
| [Neal, 1996](https://link.springer.com/article/10.1007/BF00143556); [Behrens, Friel and Hurn, 2012](https://arxiv.org/pdf/1010.0842) | Density values at fixed bridge distributions and paired adjoint transitions; exact pathwise correction. | Up/down paths require all bridge transition work and density ratios. Tuning studies overlap/acceptance; using the true likelihood in every bridge spends true rows. Here cheap-only bridges would still need the explicit path correction above. |

The posterior-reference marginalization connection is developed in
[Osmundsen, Kleppe and Liesenfeld](https://arxiv.org/html/1812.07929v2): an
accurate conditional Gaussian transport reduces latent/hyperparameter coupling.
Their importance-sampling transport HMC differentiates the complete transformed
target. Our scalar proposal instead differentiates nothing and corrects one
true value endpoint; its row advantage and fitted-geometry limitations must be
measured locally rather than inherited from their wall-time evidence.

### Independent projection replay and fixed-power diagnostic

The zero-query `output/lmm-lnr-study/audit-scalar-marginal-projection.py`
replays all 64 previously scored marginal endpoints using their exact saved
coordinates and slice RNG seeds. The retained implementation resolves noise
columns at the frozen relative threshold `eps*d*lambda_max`, defines
`t_ref=N*y`, and uses that same term in Q, reconstruction and the quadratic
residual. The projection depends only on frozen H, and the natural term depends
only on held complementary graph coefficients; it therefore does not introduce
an uncorrected dependence on the changing term. H remains unchanged and
`t_ref` lies in its range, so this explicitly defined reference is bounded.
LNR drops no positive columns; DDM drops five tiny positive columns. Every
replayed scalar endpoint and slice evaluation count is identical to the scored
prototype. Maximum predictor differences are 2.51e-14 (LNR) and 5.00e-16
(DDM); current conditional Gaussian mean differences are at most 4.82e-14.
Source hashes and compact numerical comparisons are in the companion JSON.
There are zero new likelihood rows or callbacks, and no parent bill is added
again. This scopes the numerical change; it establishes no additional mixing
result.

The separate `output/lmm-lnr-study/probe-scalar-powers.py` holds eight new
Gaussian auxiliary draws at the scalar-only LNR seed-two terminal state:
neutral/accuracy scales in each of four chains. It compares powers one and
four of the unchanged slice kernel, using a common first step and 512 starts
per reference from each of two laws. Actual-incumbent starts yield pooled
mean squared log-scale jumps 0.76890 and 0.83934, a **1.0916 ratio**, for about
four times the cheap density work. Approximate reference starts from a checked
4097-point numerical CDF yield 0.58601 and 0.74790, a 1.2763 ratio; these are
explicit numerical diagnostic draws, not a claim of exact production
initialization. The maximum finer/coarser CDF difference is 0.000243 and the
relative mass error against adaptive quadrature is below 8.3e-15. Narrow
references already have nearly zero centered-linear lag-one correlation;
three broader references retain correlations about 0.28–0.36. Conditional
log-scale standard deviations span 0.196–1.107, so auxiliary pinning is not
universal even in this limited sample. The probe costs 255,963 cheap reference
evaluations and 6.25 seconds, with zero true rows or callbacks. It measures
uncorrected conditional movement only: powers remain exact with one final
correction, but these observations provide a weaker next discriminator than
the marginal-scalar reference trial. The JSON and short Markdown report retain
the full scoped record, including the paid parent identity and correlated
variance-trace context.

## Explicit numerical reference for the marginal scalar implementation

The production proposal defines its reference after numerical range selection.
For each frozen canonical factor N, let its nonzero orthogonal columns be n_k.
Given the live conditional chart natural vector t, form deterministic pseudo-data
`y_k=(n_k^T t)/(n_k^T n_k)` on the declared numerical columns and zero elsewhere.
Then explicitly set **t_ref=N y**. Use H=N N^T and this same t_ref in the scalar
marginal density, Gaussian conditional mean and final quadratic difference.
This defines

\[
\hat\ell_{\rm ref}(U)=\sum_i
(t_{{\rm ref},i}^TU_i-\tfrac12U_i^T H_iU_i).
\]

There is no claim that t_ref equals an arbitrary supplied t. When it differs,
this is an explicit change of the proposal reference, not a change to the
Gaussian hierarchy or real likelihood. Since t_ref is constructed in range(N),
the reference exponential is bounded and the scalar marginal is proper. Its
exact endpoint ratio remains Delta ell minus Delta hat-ell_ref. All retained
proposal calculations condition on held complementary blocks; the projection
rule and N do not adapt to the proposed covariance or current moved effects.
This prevents an unnoticed difference between the marginal being sliced and
the quadratic used in correction. Numerical roundoff still requires checks;
"exact target" describes the mathematical kernel, not infinite floating-point
precision.

The preparatory paid probe used the original fitted t after verifying its
reconstruction from N y to small numerical error, rather than explicitly
replacing it by t_ref. That prototype convention is recorded in its immutable
plan. The implementation makes the reference equality explicit and tests the
associated transition boundary. It does not reinterpret the prototype as a
full run of the final code.

The [paired marginal-scalar endpoint record](../output/lmm-lnr-study/scalar-marginal-endpoint-probe/summary.json)
adds 2,816 true rows in 44 same-factor callbacks, 64 rows each, at two already
paid scalar-only terminal parents. Marginal/auxiliary probability-weighted
squared log-scale movement ratios are 1.721 for LNR and 1.557 for DDM25;
calibrated cloud-variance ratios are 2.236 and 3.079. Mean corrected acceptance
probabilities are 0.5280 versus 0.6156 for LNR and 0.6776 versus 0.9072 for
DDM25. These are 32 paired proposals per benchmark, not realized accept rates,
stationary ESJD, ESS or fresh-start evidence. Saved-cache replay verifies both
branch corrections; direct quadratic reconstruction differs by at most
1.3e-12. A fresh bounded sampler comparison is still required.
