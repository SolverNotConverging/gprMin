# Deriving the three-row interface candidate

[Results](README.md) · [Prior work](literature.md) · [Exact coefficients](joint.json) · [Response calculation](weights.py) · [Fit](joint.py)

## 1. Start from the wave the Yee grid can actually carry

Normalize the Yee spacing, light speed and vacuum impedance to one. Write the phasor as $\exp(-i\omega t)$, take the interface at $x=0$ and put the incident Yee half-space at $x<0$. The phase advance on the three axes is $(\xi,\kappa_y,\kappa_z)$. The full host step is $T=1/\sqrt3$ and $\omega=2\pi/N$ for $N$ cells per vacuum wavelength. Define

$$
\Omega=2\sin(\omega T/2)/T,\quad X=2\sin(\xi/2),\quad
q^2=4\sin^2(\kappa_y/2)+4\sin^2(\kappa_z/2),\quad X^2+q^2=\Omega^2 .
$$

Use the longitudinal and transverse directions of the **discrete** tangential wave vector as the TM and TE electric bases, respectively. The incident and reflected amplitudes $a,b$ refer to the plane $x=0$. Undo the tangential Yee offsets before rotating polarization. The oriented last magnetic sample in the unmodified host and the real target for a collocated load are

$$
H=\operatorname{diag}(\Omega/X,X/\Omega),\qquad
v=H(a e^{-i\xi/2}-b e^{i\xi/2}),\qquad
t=H\cos(\xi/2).
$$

The factor $\cos(\xi/2)$ comes from centering the magnetic sample. At normal incidence and $N=6$ it is 0.85679, although the physical medium on both sides is vacuum. For a single incoming polarization with the other one terminated by an outgoing wave, the effective load at the reference plane is $Y=t_j(1-R_{jj})/(1+R_{jj})$. The design target is $Y=t_j$ and negligible cross polarization.

## 2. What can one row do?

First ignore the subcycling and replace the DG region by its outgoing continuum limit at normal incidence. Let the shared edge store electric energy with coefficient $C$ and the last tangential magnetic sample use $M$. The unmodified values are $1/2$ and $1$. The load at the edge is $u=1-i\omega C$. With $a_m=M-1$ the exterior Yee continuation sees

$$
Y_{\mathrm{eff}}=\frac{u}{1-i\omega a_m u}+i\omega/2
 =1+i\omega(a_m-C+1/2)+(2a_m C-a_m^2)\omega^2+O(\omega^3).
$$

The corresponding continuous-time Yee target is $\sqrt{1-\omega^2/4}=1-\omega^2/8+O(\omega^4)$. Setting the linear imaginary term to zero requires $C=M-1/2$. Matching the quadratic real term gives $M^2-M=-1/8$, hence $M=(1+1/\sqrt2)/2$ and $C=1/(2\sqrt2)$. This example explains why one real interpolation gain is too restrictive. The two independent storage coefficients can change both the real and imaginary mismatch.

For a first estimate with the actual time step, let $h=T/n$ for $n$ fine steps. Keeping only the principal pole of the split-Verlet response gives the leading coefficients

$$
A_2=T^2/6+h^2/12+2\alpha,\qquad B_2=5T^2/24+h^2/24+2\alpha .
$$

The incoming load acquires a reactive correction $i\omega A_2/M$ before the final magnetic propagation, and the principal real multiplier becomes $1+B_2\omega^2$. With this approximation the same matching calculation gives

$$
M=\tfrac12+\sqrt{1/8-B_2},\qquad C=M-\tfrac12+A_2/M.
$$

With P3 and the updated automatic time coefficient, this gives $M=0.72202$ and $C=0.30764$. This one-row estimate is only a design starting point. It gave a substantial phase shift in the full calculation. The final fit below uses every temporal pole.

## 3. Extra rows and fixed parameters

Index the interface by $j=0$. The electric rows are at $x=-j$ and the adjacent tangential magnetic rows at $x=-j-1/2$. $C_j$ and $M_j$ are the tangential electric and magnetic energy weights. $R_j$ is the transverse stiffness after eliminating normal H and $B_j$ the transverse stiffness after eliminating normal E. They enter the TE and TM equations respectively. They are dimensionless update coefficients. A code implementation must account for the existing half volumes when converting them to material or mass factors.

| Row | $C_j$ | $M_j$ | $R_j$ | $B_j$ |
|---|---:|---:|---:|---:|
| Baseline 0 | 0.500000 | 1.000000 | 0.500000 | 1.000000 |
| Revised 0 | 0.347005 | 0.824518 | 0.217107 | 0.839639 |
| Revised 1 | 1.122533 | 1.142846 | 1.213846 | 1.111083 |
| Revised 2 | 1.098380 | 1.032636 | 1.069047 | 1.049278 |
| All other host rows | 1 | 1 | 1 | 1 |

The unmodified rows 1 and 2 also use ones. The entries are rounded for display. Use the **smaller_diagonal** entry in [joint.json](joint.json) for reproduction. Eight numbers determine the twelve weights. The free spatial changes for each column sum to zero across the three rows. $C_0$ also includes $A_2/M_0$ to compensate the leading time term. Consequently $\sum C_j=2.567918$ for these three rows, while $\sum M_j=\sum B_j=3$ and $\sum R_j=2.5$. The time correction is approximate. The coefficients are fixed at the P3 design values for every evaluation, including P4. The automatic time bound is recalculated for each order.

Let $E_j$ denote the tangential electric sample at $-j$, and $v_j$ the oriented magnetic sample at $-j-1/2$. Let $\Pi_M$ and $\Pi_E$ project onto TM and TE channels. For $j=1,2$ the exterior transfer obeys

$$
v_j=v_{j-1}-i(\Omega C_j I-R_j q^2\Pi_E/\Omega)E_j,\qquad
E_{j+1}=E_j-i(\Omega M_j I-B_j q^2\Pi_M/\Omega)v_j .
$$

Each line is a discrete Maxwell update with a real storage change. The unmodified exterior plane-wave equations apply beyond this short region. The reported reflection removes the propagation phase of the extra distance and refers back to $x=0$. A shift of reference plane cannot change the reported reflected power.

## 4. The subcycled row

Write $G_l$ for the outgoing DG admittance projected with the ordinary Whitney basis and its adjoint. $L$ is the Gram matrix of the magnetic lift for the same trace. The code calculates both on a periodic tetrahedral half-space. The time operator uses a matched magnetic kick and readout. In mass coordinates the kick is $(I-\alpha K)J$, with $K=FF^\dagger$ for the fast rate operator $F$. Only the shared electric columns contribute to $F^\dagger J$.

Set $C=C_0$, $M=M_0$, $d=(I/M+R_0 q^2\Pi_E)/C$, $\rho=1/(CM)$ and define

$$
\phi_l=(\omega T+2\pi l)/n,\quad \mu_l=2\sin(\phi_l/2)/h,\quad
w_l=\frac{\sin(\omega T)}{2n}\cot(\phi_l/2),\quad
Z_l=\mu_l^2I-d+i\mu_lG_l/C .
$$

The projection of the unweighted magnetic resolvent onto unit mass coordinates is $I+\rho Z_l^{-1}$. Its first two moments are $\rho I$ and $\rho(d+L/C)$. Applying polynomial division to $(1-\alpha K)^2$ in the split-Verlet resolvent yields

$$
D=\frac1M\left[
 I+\rho\sin^2(\omega T/2)\{-2\alpha I+\alpha^2(d+L/C)\}
 +\rho\sum_{l=0}^{n-1}w_l(1-\alpha\mu_l^2)^2 Z_l^{-1}
 -\rho\alpha^2\sum_{l=0}^{n-1} w_l\mu_l^2 I
\right].
$$

The remaining equation is $v_0=iD f/\Omega$, with $f=E_1-i B_0 q^2\Pi_M v_0/\Omega$. At the baseline coefficients this reduces to the unmodified Whitney solver. The transfer calculation uses a small positive imaginary frequency offset to select outgoing waves. Repeats with a smaller offset differ by less than $3\times10^{-6}$ dB on the checked cases.

### Where the transmitted power goes

The effective electrical excitation of harmonic $l$ is, up to the reference phase for each harmonic,

$$
u_l=-\rho\cos(\omega T/2)(1-\alpha\mu_l^2)Z_l^{-1} f .
$$

Taking the real work of the port equation gives the outgoing fraction in that time harmonic,

$$
P_l=\frac{\cos(\phi_l/2)}{\cos(\omega T/2)}
\frac{\operatorname{Re}(u_l^\dagger G_l u_l)}{a^\dagger t a}.
$$

The signed cosine is important on the folded branch. The sum $P_{\rm reflected}+P_0+\sum_{l\ne0} P_l$ is one in the lossless limit. Its largest departure for the revised design is below $5\times10^{-8}$ across the reported development and independent samples. This is a consistency check within the discrete model. A direct finite-step calculation also checks the complex response and principal drive.

The time coefficient is positive and bounded. The factor $(1-\alpha\mu_l^2)^2$ can still be large at high folded frequencies. The cap constrains the shared-column operator, while $\mu_l$ samples the spectrum of the entire fast system. At seven cells per wavelength the first spatial design placed about 3.35% of incident power into the branch labeled −6 alone. A smaller $\alpha$ suppressed that term. The experiment uses one sixteenth of the automatic coefficient for the revised weights, giving $\alpha=0.00022112$ at P3 and approximately 0.00015264 at P4. This is an empirical choice.

## 5. Selection objective and energy checks

The fit minimizes a sum of normalized total reflected powers $r_i=P_{{\rm ref},i}/P_{{\rm ref},i}^{\rm baseline}$ plus $25\max(0,r_i-0.65)^2$ for each training case, a small quadratic regularizer on the eight variables and a penalty if the slow stability checks lose margin. The fit targets reflection. I used transmission, phase, other temporal harmonics and the non-training samples to choose among designs. I then froze the choice for a separate frequency and angle sweep.

For a lossless split-Verlet step the conserved quadratic is positive if each group satisfies $s_i\|C_i^{\rm curl}\|_2<2$ in mass coordinates. For this uniform planar geometry the following tests bound the groups.

- **Slow Yee group.** The largest transverse stiffness occurs at $q^2=8$. In the TM magnetic block, test $12I-CC^\dagger$ after scaling by $\sqrt{M_j}$. Its diagonal is $12M_j-8B_j-1/C_{j+1}-\mathbf1_{j>0}/C_j$ and the adjacent entries have magnitude $1/C_{j+1}$. The TE electric test, scaled by $\sqrt{C_j}$ for $j\ge1$, has diagonal $12C_j-8R_j-1/M_{j-1}-1/M_j$ and adjacent magnitudes $1/M_j$. Append one uniform row and subtract one from its last diagonal to eliminate the remaining uniform half-line at the band edge. The two smallest eigenvalues of these reduced tests are 0.30057 and 0.47174. Thus the rows introduce no mode above the uniform slow bound in this model. The paired time exchange is a contraction in the same metric. At full Courant the uniform infinite host is already at its limiting spectral edge.
- **Fast group.** Bound the DG rate by the norm of its local block, including the boundary alternative, plus the norms of its six nearest translation blocks. Add the shared-column squared norm bound to the square of this rate, then multiply by $h^2$. The upper estimates are 3.5481 at P3 and 3.1037 at P4, both below 4. [Calculations](energy.py) · [values](energy.csv)
- **Independent algebra check.** For small finite P1 and P2 stacks I formed the complete Verlet matrix, solved for the periodic forced state and retained all slow row unknowns. For the revised coefficients at the same chosen time weight, the largest complex reflection difference from the condensed formula was $5.2\times10^{-13}$. Across every control it was below $4\times10^{-10}$. The finite checks use the selected time coefficient as an input, with a separate finite mesh and boundary. [Direct test](direct.py) · [errors](direct.csv)

These checks apply to the idealized planar, uniform-substep geometry only. The edges and corners of a closed box share unknowns between faces. They need a separate compatible assembly and energy check. The results supply no general bound for a production mesh with local stepping, loss, changing background materials, PML or ports.

## 6. Changing the Courant factor

At normal incidence write a row update as a shunt followed by a series step. Acting on a load $Y$ it gives $(Y-i\omega C_j)/(1-i\omega M_j(Y-i\omega C_j))$ in the small-step expansion. The effective first capacitance already includes the correction $-A_2/M_0$ from the time update. For a fixed total electric weight, moving $\delta$ from row 1 to row 0 leaves the leading imaginary term unchanged. The first series step sees a change $2M_0\delta\,\omega^2$ in the real term. Subsequent series steps see both changes to the electric weights, whose leading effects cancel. The basic time-dependent real load error changes by $(B_2-B_{2,\rm ref})\omega^2$. This suggests the following two adjustments at a new clock.

$$
\delta=\frac{B_{2,\rm ref}-B_2}{2M_0},\qquad
C_0'=C_{0,\rm ref}+\frac{A_2-A_{2,\rm ref}}{M_0}+\delta,\qquad
C_1'=C_{1,\rm ref}-\delta .
$$

Here the reference is the full-Courant P3, four-cube design. Recompute the shared-column bound and the reduced exchange weight as $C_0'$ changes. This rule follows from the leading normal-incidence terms. It cannot be exact for oblique waves or all folded frequencies. It uses no new least-squares fit. The half-step pilot informed the development of this rule, so a further sweep used separate frequencies and angles. See [clock_rule.py](clock_rule.py), the [pilot](transfer/clock_rule.csv) and the [next sweep](clocks/clock_rule.csv).
