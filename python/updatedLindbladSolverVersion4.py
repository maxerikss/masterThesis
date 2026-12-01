# Lindblad solver for a driven cavity + inner qubit (the "detector") + outer qubit (the system that is measured).
#
# The cavity is driven and read out in reflection with a homodyne measurement. The question is how long it takes to tell
# the outer qubit's ground state from its excited state (signal-to-noise ratio SNR = 1, the measurement time tau_m).
#
# Contents
#   1. Setup:            operators, Hamiltonian, dissipators, Liouvillian, steady state
#   2. Initial states:   the state of the detector (cavity + inner qubit) at t = 0
#   3. SNR:              quantum regression theorem -> signal, noise and SNR(tau)
#   4. Sweeps:           SNR / measurement time as a function of one or two parameters
#   5. Comparing cases:  run several cases and overlay them (initial states, time evolution, timescales, ...)
#   6. QuTiP-based tools: master-equation plots, steady-state plots, and a slow reference implementation for validation
#   7. Parameters and what to run (edit the bottom of the file)
import numpy as np
import qutip as qt
import scipy.linalg as la
import scipy.sparse as sparse
from scipy.sparse.linalg import expm_multiply, spsolve
from scipy.special import factorial
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from tqdm import tqdm
import time
import warnings

##############################################################################
## 1. Setup
##############################################################################

USE_LATEX = True       # set to False if you do not have a LaTeX installation (otherwise saving figures fails)
SHOW_FIGURES = True    # True: figures are also shown in windows (all at once, at the end of the run); they are always saved
plt.rc('font', **{'family': 'serif', 'serif': ['Computer Modern'], 'size': '18'})
plt.rc('text.latex', preamble=r'\usepackage{amssymb,amsmath,amsfonts,amsthm}')
plt.rcParams['text.usetex'] = USE_LATEX

# Default size of the cavity Hilbert space. Every function that builds operators also takes `Ncav` to override it.
# The Liouvillian has dimension (4N)^2 x (4N)^2. With method='eig' it is diagonalized, which costs ~(4N)^6 in time and
# ~(4N)^4 in memory (N=12: seconds, N=20: many minutes and a few GB). The default method='sparse' is much less sensitive
# to N. Use the smallest N the photon number allows: regressionData warns if the top Fock level gets populated.
N = 22


def texSafe(text):
    """Underscores in plain-text labels break LaTeX."""
    return text.replace('_', r'\_') if USE_LATEX and '$' not in text else text


def makeOperators(Ncav=None):
    """
    All operators for a cavity truncated at Ncav levels (default N). Hilbert-space order: cavity x inner qubit x outer qubit.
        a, ad                cavity annihilation / creation
        sm, sp, sz           inner qubit lowering / raising / sigma_z
        tm, tp, tz           outer qubit lowering / raising / sigma_z
        aRed, smRed, szRed   cavity and inner-qubit operators on cavity x inner qubit only (outer qubit removed)
    QuTiP convention: basis state 0 of a qubit is the excited state (sigma_z = +1), state 1 the ground state.
    """
    Nc = N if Ncav is None else int(Ncav)
    I2, Ic = qt.qeye(2), qt.qeye(Nc)
    ops = SimpleNamespace(N=Nc)
    ops.a = qt.tensor(qt.destroy(Nc), I2, I2)
    ops.ad = ops.a.dag()
    ops.sm = qt.tensor(Ic, qt.sigmam(), I2)
    ops.sp = ops.sm.dag()
    ops.sz = qt.tensor(Ic, qt.sigmaz(), I2)
    ops.tm = qt.tensor(Ic, I2, qt.sigmam())
    ops.tp = ops.tm.dag()
    ops.tz = qt.tensor(Ic, I2, qt.sigmaz())
    ops.aRed = qt.tensor(qt.destroy(Nc), I2)
    ops.smRed = qt.tensor(Ic, qt.sigmam())
    ops.szRed = qt.tensor(Ic, qt.sigmaz())
    return ops


def withDerived(params):
    """
    Copy of the parameter dictionary with the derived quantities C, S, Gamma_2s, Gamma_2t recomputed from the base
    parameters. The public functions call this first, so the derived values are never out of date.
    """
    p = dict(params)
    p['C'] = np.cos(2 * p['theta_q']) * np.cos(2 * p['theta_s'])
    p['S'] = np.sin(2 * p['theta_q']) * np.sin(2 * p['theta_s'])
    p['Gamma_2s'] = p['Gamma_1s'] / 2 + p['Gamma_phis']
    p['Gamma_2t'] = p['Gamma_1t'] / 2 + p['Gamma_phit']
    return p


def hamiltonian(p, ops, outer=None):
    """
    Hamiltonian in the frame rotating at the drive frequency omega_d (p must contain the derived values C and S).

    outer=None:     the full system (cavity x inner qubit x outer qubit).
    outer=-1 / +1:  the outer qubit is frozen in its ground / excited state. Only cavity x inner qubit is kept, tz becomes
                    the number -1 / +1, and the flip-flop term S is dropped (it would change the outer qubit).
    """
    Dr = p['omega_r'] - p['omega_d']      # detunings from the drive
    Dq = p['omega_q'] - p['omega_d']
    Ds = p['omega_s'] - p['omega_d']
    if outer is None:
        a, sm, sz, tz = ops.a, ops.sm, ops.sz, ops.tz
        flipflop = p['S'] * (ops.tp * ops.sm + ops.tm * ops.sp)
    else:
        a, sm, sz, tz = ops.aRed, ops.smRed, ops.szRed, outer
        flipflop = 0
    ad, sp = a.dag(), sm.dag()

    H = Dr * ad * a + Dq / 2 * sz + p['g'] * (ad * sm + a * sp)       # cavity, inner qubit, and their coupling
    H = H + Ds / 2 * tz + p['gd'] * (p['C'] * tz * sz + flipflop)      # outer qubit and its coupling to the inner qubit
    H = H + 1j * np.sqrt(p['kappac']) * p['beta'] * (a - ad)           # drive
    return H


def collapseOps(p, ops):
    """Dissipators: cavity decay, relaxation and dephasing of the inner and the outer qubit."""
    return [np.sqrt(p['kappa']) * ops.a,
            np.sqrt(p['Gamma_1s']) * ops.sm,
            np.sqrt(p['Gamma_1t']) * ops.tm,
            np.sqrt(p['Gamma_phis'] / 2) * ops.sz,
            np.sqrt(p['Gamma_phit'] / 2) * ops.tz]


def buildLiouvillian(H, c_ops):
    """
    Sparse matrix of the Lindbladian  L rho = -i[H, rho] + sum_k D[c_k] rho  acting on vec(rho), with the column-stacking
    convention vec(A rho B) = (B^T kron A) vec(rho), i.e. vec(rho)[r + d*c] = rho[r, c].
    (Built directly with scipy, so it does not depend on QuTiP's internal superoperator layout.)
    """
    Hs = sparse.csr_matrix(H.full())
    d = Hs.shape[0]
    I = sparse.identity(d, dtype=complex, format='csr')

    L = -1j * (sparse.kron(I, Hs) - sparse.kron(Hs.T, I))
    for c_op in c_ops:
        c = sparse.csr_matrix(c_op.full())
        cdc = c.conj().T @ c
        L = L + sparse.kron(c.conj(), c) - 0.5 * sparse.kron(I, cdc) - 0.5 * sparse.kron(cdc.T, I)
    return L.tocsr()


def detectorSteadyState(p, tz, ops):
    """
    Steady state (ndarray on cavity x inner qubit) of the detector while the outer qubit is frozen in tz = -1 / +1.
    The outer qubit only enters through the shift 2*gd*C*tz of the inner qubit frequency; the flip-flop term S and the
    outer-qubit dissipators are dropped. For S != 0 or Gamma_1t != 0 this state is therefore only approximately
    stationary under the full dynamics. Solved as L rho = 0 with one equation replaced by Tr rho = 1.
    """
    H = hamiltonian(p, ops, outer=tz)
    c_ops = [np.sqrt(p['kappa']) * ops.aRed,
             np.sqrt(p['Gamma_1s']) * ops.smRed,
             np.sqrt(p['Gamma_phis'] / 2) * ops.szRed]
    L = buildLiouvillian(H, c_ops)
    d = H.shape[0]

    A = L.tolil()
    A[0, :] = np.eye(d).reshape(-1)             # first equation -> Tr rho = 1
    b = np.zeros(d * d, dtype=complex)
    b[0] = 1.0
    x = spsolve(A.tocsc(), b)

    residual = np.linalg.norm(L @ x)
    if not np.isfinite(residual) or residual > 1e-8:
        warnings.warn(f"Steady state of the detector (tz = {tz:+d}) is inaccurate (|L rho| = {residual:.1e}); "
                      f"it may not be unique.")
    rho = x.reshape(d, d, order='F')
    rho = (rho + rho.conj().T) / 2
    return rho / np.trace(rho)


# Sweep names -> the key in the parameter dictionary they change. Any other key of `params`
# (beta, g, gd, kappac, theta_q, ...) can also be swept by using its own name.
SWEEP_ALIASES = {"omegad": "omega_d", "omegaq": "omega_q"}

# Order of the parameters in the text files that are saved together with the figures
PARAM_ORDER = ["omega_d", "omega_q", "omega_r", "omega_s", "beta", "g", "gd", "theta_q", "theta_s", "C", "S",
               "kappac", "kappa", "Gamma_1s", "Gamma_phis", "Gamma_2s", "Gamma_1t", "Gamma_phit", "Gamma_2t"]


def writeParameters(filename, params, sweeps=()):
    """
    Saves the parameters in a text file, for later reference.
    sweeps: list of (sweep name, array of values). Swept parameters are written as [min, max] instead of a value.
    """
    p = withDerived(params)
    swept = {SWEEP_ALIASES.get(name, name): values for name, values in sweeps}
    with open(filename, 'w') as f:
        for key in PARAM_ORDER:
            if key in swept:
                f.write(f"{key} = [{np.min(swept[key])}, {np.max(swept[key])}]\n")
            else:
                f.write(f"{key} = {p[key]}\n")


def outputFolder(name):
    """Creates (if needed) and returns the folder `name` in the current directory."""
    folder = Path(name)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def saveFigure(fig, folder, name):
    """Saves the figure as pdf and png in `folder`, prints where, and closes it unless SHOW_FIGURES is set."""
    fig.savefig(folder / f"{name}.pdf", dpi=300)       # dpi also sets the resolution of rasterized colour maps
    fig.savefig(folder / f"{name}.png", dpi=200)
    print(f"saved figure: {(folder / name).resolve()}.(pdf, png)")
    if not SHOW_FIGURES:
        plt.close(fig)


##############################################################################
## 2. Initial states
##############################################################################
# The outer qubit always starts in |g> or |e> (that is what the SNR tells apart). The detector (cavity + inner qubit)
# starts in the state `init`, which is either the name of a preset or a dict in the same format as the presets:
#
#   product state   dict(cavity=..., qubit=...)
#       cavity: ('fock', n) | ('coherent', alpha) | ('thermal', nbar) | ('superposition', {n: amplitude})
#       qubit:  'g' | 'e' | 'mixed' | ('bloch', theta, phi)     i.e. cos(theta/2)|e> + exp(i phi) sin(theta/2)|g>
#   joint state     dict(ket={(n, 's'): amplitude})             n = Fock number, s = 'g' or 'e'; may be entangled
#
# Amplitudes are normalized automatically. A dict can have a 'label' (used in legends), e.g.
#   dict(label='alpha=2, qubit +', cavity=('coherent', 2.0), qubit=('bloch', np.pi / 2, 0.0))
#   dict(label='|0,e> + i|1,g>', ket={(0, 'e'): 1, (1, 'g'): 1j})
INIT_PRESETS = {
    'vacuum':               dict(cavity=('fock', 0), qubit='g'),                              # empty cavity, inner qubit |g>
    'qubit_excited':        dict(cavity=('fock', 0), qubit='e'),                              # empty cavity, inner qubit |e>
    'qubit_plus':           dict(cavity=('fock', 0), qubit=('bloch', np.pi / 2, 0)),          # inner qubit (|e>+|g>)/sqrt2
    'qubit_plus_i':         dict(cavity=('fock', 0), qubit=('bloch', np.pi / 2, np.pi / 2)),  # inner qubit (|e>+i|g>)/sqrt2
    'qubit_mixed':          dict(cavity=('fock', 0), qubit='mixed'),                          # inner qubit maximally mixed
    'cavity_fock1':         dict(cavity=('fock', 1), qubit='g'),                              # one photon in the cavity
    'cavity_superposition': dict(cavity=('superposition', {0: 1, 1: 1}), qubit='g'),          # cavity (|0>+|1>)/sqrt2
    'cavity_coherent':      dict(cavity=('coherent', 1.0), qubit='g'),                        # coherent state, alpha = 1
    'cavity_thermal':       dict(cavity=('thermal', 0.5), qubit='g'),                         # thermal state, nbar = 0.5
    'jc_plus':              dict(ket={(0, 'e'): 1, (1, 'g'): 1}),                             # entangled (|0,e>+|1,g>)/sqrt2
    'jc_minus':             dict(ket={(0, 'e'): 1, (1, 'g'): -1}),                            # entangled (|0,e>-|1,g>)/sqrt2
}
# Two more presets depend on the outer-qubit state and are built in detectorStates:
#   'steady'           steady state of the detector for that outer-qubit state (no transients at weak drive)
#   'coherent_steady'  cavity in the coherent state with the steady-state amplitude <a>, inner qubit in |g>
INIT_STATES = tuple(INIT_PRESETS) + ('steady', 'coherent_steady')

# Named groups for compareInitialStates(params, inits='qubit'), ...
INIT_GROUPS = {
    'basic':     ('vacuum', 'steady', 'qubit_excited'),
    'qubit':     ('vacuum', 'qubit_excited', 'qubit_plus', 'qubit_plus_i', 'qubit_mixed', 'steady'),
    'cavity':    ('vacuum', 'cavity_fock1', 'cavity_superposition', 'cavity_coherent', 'cavity_thermal',
                  'coherent_steady', 'steady'),
    'entangled': ('vacuum', 'jc_plus', 'jc_minus', 'steady'),
}


def initName(init):
    """Name of an initial state for legends and printouts (dicts use their 'label')."""
    return str(init.get('label', 'custom')) if isinstance(init, dict) else str(init)


def cavityDensity(spec, Nc):
    """Density matrix (Nc x Nc) of a cavity state, see above."""
    kind, arg = spec
    n = np.arange(Nc)
    if kind == 'thermal':
        weights = (arg / (1 + arg)) ** n
        return np.diag(weights / weights.sum()).astype(complex)
    psi = np.zeros(Nc, dtype=complex)
    if kind == 'fock':
        psi[arg] = 1
    elif kind == 'superposition':
        for k, amplitude in arg.items():
            psi[k] = amplitude
    elif kind == 'coherent':
        psi = complex(arg) ** n / np.sqrt(factorial(n))
    else:
        raise ValueError(f"unknown cavity state {spec}")
    psi = psi / np.linalg.norm(psi)
    return np.outer(psi, psi.conj())


def qubitDensity(spec):
    """Density matrix (2 x 2, basis order |e>, |g>) of an inner-qubit state, see above."""
    if spec == 'g':
        psi = np.array([0, 1])
    elif spec == 'e':
        psi = np.array([1, 0])
    elif spec == 'mixed':
        return np.eye(2) / 2
    elif spec[0] == 'bloch':
        psi = np.array([np.cos(spec[1] / 2), np.exp(1j * spec[2]) * np.sin(spec[1] / 2)])
    else:
        raise ValueError(f"unknown qubit state {spec}")
    return np.outer(psi, psi.conj())


def detectorDensity(spec, Nc):
    """Detector density matrix (2*Nc x 2*Nc, order cavity x inner qubit) from a preset-style dict."""
    if 'ket' in spec:
        psi = np.zeros(2 * Nc, dtype=complex)
        for (n, s), amplitude in spec['ket'].items():
            psi[2 * n + {'e': 0, 'g': 1}[s]] = amplitude       # index 2n is |n,e>, index 2n+1 is |n,g>
        psi = psi / np.linalg.norm(psi)
        return np.outer(psi, psi.conj())
    return np.kron(cavityDensity(spec['cavity'], Nc), qubitDensity(spec['qubit']))


def detectorStates(p, init, ops):
    """[detector state for outer qubit |g>, detector state for outer qubit |e>] as ndarrays on cavity x inner qubit."""
    if not isinstance(init, dict) and init not in INIT_STATES:
        raise ValueError(f"unknown initial state '{init}'. Choose one of {INIT_STATES} or pass a dict.")

    if init == 'steady':
        dets = [detectorSteadyState(p, tz, ops) for tz in (-1, +1)]
    elif init == 'coherent_steady':
        dets = []
        for tz in (-1, +1):
            alpha = np.trace(ops.aRed.full() @ detectorSteadyState(p, tz, ops))
            dets.append(detectorDensity(dict(cavity=('coherent', alpha), qubit='g'), ops.N))
    else:
        spec = init if isinstance(init, dict) else INIT_PRESETS[init]
        dets = [detectorDensity(spec, ops.N)] * 2

    for det in dets:             # the last two basis states are the top Fock level (inner qubit e / g)
        topPop = np.trace(det[-2:, -2:]).real
        if topPop > 1e-6:
            warnings.warn(f"The initial state has population {topPop:.1e} in the top Fock level "
                          f"(Ncav = {ops.N}): it is truncated, increase Ncav.")
    return dets


def initialStates(p, init, ops):
    """Full initial density matrices [outer qubit in |g>, outer qubit in |e>] on cavity x inner qubit x outer qubit."""
    dets = detectorStates(p, init, ops)
    outer = [np.diag([0, 1]), np.diag([1, 0])]            # |g><g| and |e><e| (basis order |e>, |g>)
    return [np.kron(dets[j], outer[j]).astype(complex) for j in range(2)]


##############################################################################
## 3. SNR from the quantum regression theorem
##############################################################################
# The measured quadrature is X_out = X_in + sqrt(kappac) X_phi, with X_phi = e^{-i phi} a + e^{+i phi} a^dagger.
# The signal M(tau) is the time integral of X_out. Its mean and variance follow from <a>(t) and from the connected
# two-time correlators (t > t'):
#
#   C_phi(t,t') = < :X_phi(t) X_phi(t'): > - <X_phi(t)> <X_phi(t')>  =  2 Re[ e^{-2 i phi} Caa(t,t') ] + 2 Re[ Cada(t,t') ]
#   Caa(t,t')   = <a(t) a(t')>        - <a(t)>      <a(t')>
#   Cada(t,t')  = <a^dag(t) a(t')>    - <a^dag(t)>  <a(t')>
#
# Caa and Cada do not depend on phi: they are computed once, and phi only enters through the prefactors above.
#
#   Var M(tau) = tau (vacuum shot noise) + kappac * integral of C_phi over the square [0, tau]^2
#   SNR(tau)   = |<M>_e - <M>_g| / (sigma_g + sigma_e)
#
# The two-time correlators come from the quantum regression theorem  <A(t'+s) B(t')> = Tr[ A e^{L s} ( B rho(t') ) ]
# (L = Liouvillian). Two ways to evaluate it are implemented, 'sparse' (default) and 'eig'; they give the same numbers.


def cumtrapz0(y, dt):
    """Cumulative trapezoid integral of y on a uniform grid with step dt, starting from 0."""
    return np.concatenate(([0.0], np.cumsum(0.5 * dt * (y[1:] + y[:-1]))))


def doubleIntegralCumulative(C, dt):
    """
    I[m] = integral of C(t,t') over the full square [0,T_m]^2 for every m, assuming C is symmetric under t <-> t'.
    C[i,k] = C(t'=t_i, t=t_i+t_k) (complex allowed); only entries with i+k < n are used.
    """
    n = C.shape[0]
    A = C[:, ::-1]                        # the anti-diagonals of C become diagonals of A
    # h[m] = integral over t' of C(t = T_m, t'): the entries C[i, m-i] for i = 0..m (trapezoid rule)
    h = np.empty(n, dtype=C.dtype)
    for m in range(n):
        diag = np.diagonal(A, offset=n - 1 - m)
        h[m] = dt * (diag.sum() - 0.5 * (diag[0] + diag[-1]))
    triangle = cumtrapz0(h, dt)           # integral over the triangle t > t'
    return 2 * triangle                   # factor 2: the other triangle


def regressionSparse(L, rho0s, tList, a_m, ad_m, noise):
    """
    Backend 'sparse' (no diagonalization). Uses Tr[A e^{Ls}(X)] = < e^{L^H s} vec(A^dag) | vec(X) >: instead of propagating
    B rho(t_i) for every t_i, one propagates vec(rho0) with L and vec(a), vec(a^dag) with the adjoint L^H, all on the whole
    time grid at once with scipy's expm_multiply.

    Returns
        rhos    one (n, K) array per initial state with vec(rho(t_i)) as rows (K = dim^2)
        Gaa     one (n, n) array per initial state, G[i, k] = <a(t_i+t_k) a(t_i)>        (empty lists if noise=False)
        Gada    the same for <a^dag(t_i+t_k) a(t_i)>
        the largest Re(eigenvalue) of L, which only the 'eig' backend knows (nan here)
    """
    d, n = a_m.shape[0], len(tList)
    vec = lambda M: np.asarray(M).reshape(-1, order='F')
    grid = dict(start=0, stop=tList[-1], num=n, endpoint=True)

    rho_t = expm_multiply(L, np.stack([vec(r) for r in rho0s], axis=1), **grid)               # shape (n, K, 2)
    rhos = [rho_t[:, :, j] for j in range(len(rho0s))]
    Gaa, Gada = [], []
    if noise:
        W = expm_multiply(L.conj().T.tocsr(), np.stack([vec(ad_m), vec(a_m)], axis=1), **grid)  # shape (n, K, 2)
        for R in rhos:
            aR = np.tensordot(a_m, R.T.reshape(d, d, n, order='F'), axes=(1, 0)).reshape(d * d, n, order='F')  # vec(a rho(t_i))
            Gaa.append((W[:, :, 0].conj() @ aR).T)          # W[:, :, 0] = e^{L^H t_k} vec(a^dag), i.e. A = a
            Gada.append((W[:, :, 1].conj() @ aR).T)         # W[:, :, 1] = e^{L^H t_k} vec(a),     i.e. A = a^dag
    return rhos, Gaa, Gada, np.nan


def regressionEig(L, rho0s, tList, a_m, ad_m, noise):
    """
    Backend 'eig': diagonalize L = V diag(lam) V^-1. Everything is then a sum of exponentials, e.g.
    vec(rho(t)) = V exp(lam t) c with c = V^-1 vec(rho0). Cost ~(4N)^6 in time and ~(4N)^4 in memory.
    Returns the same as regressionSparse.
    """
    d, n = a_m.shape[0], len(tList)
    lam, V = la.eig(L.toarray())
    luV = la.lu_factor(V)                                  # to apply V^-1 without forming the inverse
    expLam = np.exp(np.outer(lam, tList))                  # exp(lam_m t_k), shape (K, n)

    rhos, Gaa, Gada = [], [], []
    for rho0 in rho0s:
        c = la.lu_solve(luV, rho0.reshape(-1, order='F'))
        R = V @ (c[:, None] * expLam)                      # vec(rho(t_i)) as columns, shape (K, n)
        rhos.append(R.T)
        if noise:
            aR = np.tensordot(a_m, R.reshape(d, d, n, order='F'), axes=(1, 0)).reshape(d * d, n, order='F')  # vec(a rho(t_i))
            Y = la.lu_solve(luV, aR)                       # eigen-coefficients of a rho(t_i)
            # <A(t_i+t_k) a(t_i)> = sum_m w_A[m] exp(lam_m t_k) Y[m, i]  with  w_A = vec(A^T)^T V
            Gaa.append((Y * (a_m.reshape(-1) @ V)[:, None]).T @ expLam)
            Gada.append((Y * (ad_m.reshape(-1) @ V)[:, None]).T @ expLam)
    return rhos, Gaa, Gada, np.max(lam.real)


def reducedDynamics(rho, Ncav):
    """
    Reduced quantities from vec(rho(t_i)) (rows, shape (n, K)). Basis index 0 of a qubit is the excited state, 1 the ground
    state. Returns a dict of real arrays of length n:
        innerPe, innerPg, innerCoh    inner qubit (cavity and outer qubit traced out): populations and coherence |rho_eg|
        outerPe, outerPg, outerCoh    outer qubit (cavity and inner qubit traced out)
        photons                       <a^dag a>
    """
    n, K = rho.shape
    d = int(round(np.sqrt(K)))
    r = rho.reshape(n, d, d).transpose(0, 2, 1)                    # r[i, row, col] = rho_i[row, col]
    r = r.reshape(n, Ncav, 2, 2, Ncav, 2, 2)                       # (i, cav, inner, outer, cav', inner', outer')
    inner = np.einsum('icsxcpx->isp', r)                           # trace over cavity and outer qubit
    outer = np.einsum('icxtcxq->itq', r)                           # trace over cavity and inner qubit
    cavity = np.einsum('icsxdsx->icd', r)                          # trace over both qubits
    return dict(innerPe=np.real(inner[:, 0, 0]), innerPg=np.real(inner[:, 1, 1]), innerCoh=np.abs(inner[:, 0, 1]),
                outerPe=np.real(outer[:, 0, 0]), outerPg=np.real(outer[:, 1, 1]), outerCoh=np.abs(outer[:, 0, 1]),
                photons=np.real(np.einsum('icc,c->i', cavity, np.arange(Ncav))))


def regressionData(params, tMax, tRes, warn=True, method='sparse', init='vacuum', Ncav=None, noise=True, dynamics=False):
    """
    Solves the problem for the outer qubit starting in |g> and in |e>, and returns everything needed for the SNR.

    Parameters:
        method (str): 'sparse' (default; fast, light on memory) or 'eig' (diagonalization; same results, but ~(4N)^6 in time).
        init (str or dict): initial state of the detector, see section 2 ('vacuum', 'steady', 'qubit_plus', ...).
        Ncav (int or None): cavity truncation (default N). Weak drive needs only a few levels.
        noise (bool): False skips the two-time correlators (the n x n arrays), which makes long runs cheap. The noise is then
            pure shot noise, sigma^2 = tau, and Caa, Cada, Iaa, Iada are None.
        dynamics (bool): also return the reduced dynamics (populations, coherences, photon number), see reducedDynamics.
        warn (bool): warn about a too small Fock space, inaccurate numerics and a too coarse time step.

    Returns a dict with
        tList           time grid, shape (n,)
        aExp            <a>(t), shape (2, n)       [index 0: outer qubit in |g>, 1: |e>]
        Caa, Cada       connected correlators, shape (2, n, n):  Caa[j, i, k] = Caa(t'=t_i, t=t_i+t_k)
        Iaa, Iada       their double integrals over [0, tau]^2, shape (2, n)
        dynamics        dict of arrays of shape (2, n), see reducedDynamics (plus 'coherentPhotons' = |<a>|^2), or None
        topFockPop      largest population of the top cavity Fock level (truncation check)
        traceError      largest |Tr rho(t) - 1| (check of the numerics)
        spectralAbscissa   largest Re(eigenvalue) of L ('eig' only, otherwise nan); should be 0 up to rounding
        init, Ncav, noiseIncluded
    """
    p = withDerived(params)
    ops = makeOperators(Ncav)
    Nc = ops.N
    tList = np.linspace(0, tMax, int(tRes))
    n = len(tList)
    dt = tList[1] - tList[0]

    L = buildLiouvillian(hamiltonian(p, ops), collapseOps(p, ops))
    a_m, ad_m = ops.a.full(), ops.ad.full()
    rho0s = initialStates(p, init, ops)

    if method == 'sparse':
        rhos, Gaa, Gada, spectralAbscissa = regressionSparse(L, rho0s, tList, a_m, ad_m, noise)
    elif method == 'eig':
        rhos, Gaa, Gada, spectralAbscissa = regressionEig(L, rho0s, tList, a_m, ad_m, noise)
    else:
        raise ValueError("method must be 'sparse' or 'eig'")

    # <O>(t) = Tr[O rho(t)] = vec(O^T) . vec(rho(t)), and the C-order flatten of O is vec(O^T)
    topFock = qt.tensor(qt.fock_dm(Nc, Nc - 1), qt.qeye(2), qt.qeye(2)).full()
    aExp = np.array([R @ a_m.reshape(-1) for R in rhos])
    topFockPop = max(np.max(np.real(R @ topFock.reshape(-1))) for R in rhos)
    traceError = max(np.max(np.abs(R @ np.eye(a_m.shape[0]).reshape(-1) - 1)) for R in rhos)

    Caa = Cada = Iaa = Iada = None
    if noise:
        Caa = np.zeros((2, n, n), dtype=complex)
        Cada = np.zeros((2, n, n), dtype=complex)
        Iaa = np.zeros((2, n), dtype=complex)
        Iada = np.zeros((2, n), dtype=complex)
        for j in range(2):
            for i in range(n):                      # only t_i + t_k <= tMax is on the grid
                m = n - i
                Caa[j, i, :m] = Gaa[j][i, :m] - aExp[j, i:] * aExp[j, i]
                Cada[j, i, :m] = Gada[j][i, :m] - np.conj(aExp[j, i:]) * aExp[j, i]
            Iaa[j] = doubleIntegralCumulative(Caa[j], dt)
            Iada[j] = doubleIntegralCumulative(Cada[j], dt)

    dyn = None
    if dynamics:
        perState = [reducedDynamics(R, Nc) for R in rhos]
        dyn = {key: np.array([perState[0][key], perState[1][key]]) for key in perState[0]}
        dyn['coherentPhotons'] = np.abs(aExp) ** 2

    if warn:
        if topFockPop > 1e-4:
            warnings.warn(f"Population of the top cavity Fock level reaches {topFockPop:.1e}: "
                          f"the Fock space (N = {Nc}) may be too small, increase N / Ncav.")
        if traceError > 1e-6 or spectralAbscissa > 1e-8:
            warnings.warn(f"The numerics look inaccurate (max |Tr rho - 1| = {traceError:.1e}, "
                          f"max Re(lambda) = {spectralAbscissa:.1e}); with method='eig' the Liouvillian may be close "
                          f"to an exceptional point, so V is ill-conditioned.")
        wMax = max(abs(p['omega_r'] - p['omega_d']), abs(p['omega_q'] - p['omega_d']), abs(p['omega_s'] - p['omega_d']),
                   2 * p['g'], 2 * abs(p['gd']))
        if wMax * dt > 1.0:
            warnings.warn(f"Time step dt = {dt:.3g} is coarse compared with the fastest scale ~{wMax:.3g} "
                          f"(omega*dt = {wMax * dt:.2f} > 1): the trapezoid integrals of <a> and of the correlators "
                          f"are under-resolved. Increase tRes or decrease tMax.")

    return dict(tList=tList, aExp=aExp, Caa=Caa, Cada=Cada, Iaa=Iaa, Iada=Iada, dynamics=dyn,
                topFockPop=topFockPop, traceError=traceError, spectralAbscissa=spectralAbscissa,
                init=init, Ncav=Nc, noiseIncluded=bool(noise))


def measurementTime(snr, tList, threshold=1.0):
    """
    First time at which the SNR reaches `threshold` (default 1), or np.inf if it never does.
    SNR^2 is interpolated linearly between grid points (it grows linearly in the QND-like regime).
    """
    above = np.nonzero(snr >= threshold)[0]
    if len(above) == 0:
        return np.inf
    k = above[0]
    if k == 0:
        return tList[0]
    s0, s1 = snr[k - 1] ** 2, snr[k] ** 2
    return tList[k - 1] + (threshold ** 2 - s0) / (s1 - s0) * (tList[k] - tList[k - 1])


def snrFromData(params, data, phi='auto', phiRes=64):
    """
    Assembles SNR(tau) = |Delta M| / (sigma_g + sigma_e) from the output of regressionData.

    Parameters:
        params (dict): parameter dictionary (uses kappac).
        data (dict): output of regressionData. If it was made with noise=False the noise is pure shot noise.
        phi (float or 'auto'): homodyne phase. 'auto' scans [0, pi) with `phiRes` points and takes the phase with the shortest
            measurement time tau_m (or, if SNR = 1 is never reached, the highest SNR peak).

    Returns:
        snr (ndarray): SNR(tau) on the time grid.
        info (dict): phi, tauM (np.inf if never reached), snrMax, tauAtMax, GammaM (slope of SNR^2 over the last 30% of the
            time grid), noiseIncluded, the diagnostics of regressionData, and, at the chosen phi, arrays of length n:
                M0, M1         <M>(tau) for the outer qubit in |g> / |e>;  dM = M1 - M0
                X0, X1         the signal rate d<M>/dtau;  rate = X1 - X0
                sigma0, sigma1 noise sqrt(Var M) for |g> / |e> (shot noise + photon correlations)
                snrShot        SNR with sigma^2 = tau only: the shot-noise-limited reference
    """
    p = withDerived(params)
    kc = p['kappac']
    t = data['tList']
    n = len(t)
    dt = t[1] - t[0]
    noiseOn = data['Iaa'] is not None

    A = [cumtrapz0(data['aExp'][j], dt) for j in (0, 1)]       # integral of <a> up to tau, outer qubit in |g> / |e>

    def mean(j, ph):                                           # <M>(tau)
        return 2 * np.sqrt(kc) * np.real(np.exp(-1j * ph) * A[j])

    def sigma(j, ph):                                          # sqrt(Var M)(tau)
        var = t.copy()                                         # vacuum shot noise
        if noiseOn:
            var = var + kc * (2 * np.real(np.exp(-2j * ph) * data['Iaa'][j]) + 2 * np.real(data['Iada'][j]))
        return np.sqrt(np.maximum(var, 0.0))

    def snrCurve(ph):
        den = sigma(0, ph) + sigma(1, ph)
        snr = np.zeros(n)
        np.divide(np.abs(mean(1, ph) - mean(0, ph)), den, out=snr, where=den > 0)
        return snr

    if phi == 'auto':
        phis = np.linspace(0, np.pi, int(phiRes), endpoint=False)     # phi and phi + pi only differ by a sign
        curves = [snrCurve(ph) for ph in phis]
        taus = [measurementTime(curve, t) for curve in curves]
        best = np.argmin(taus) if np.isfinite(taus).any() else np.argmax([curve.max() for curve in curves])
        phi, snr = phis[best], curves[best]
    else:
        phi = float(phi)
        snr = snrCurve(phi)

    # signal and noise separately, at the chosen phase
    M0, M1 = mean(0, phi), mean(1, phi)
    X0, X1 = [2 * np.sqrt(kc) * np.real(np.exp(-1j * phi) * data['aExp'][j]) for j in (0, 1)]
    snrShot = np.zeros(n)
    np.divide(np.abs(M1 - M0), 2 * np.sqrt(t), out=snrShot, where=t > 0)      # sigma_g + sigma_e = 2 sqrt(tau)

    i0 = int(0.7 * n)
    iMax = int(np.argmax(snr))
    info = dict(phi=phi, tauM=measurementTime(snr, t), snrMax=snr[iMax], tauAtMax=t[iMax],
                GammaM=np.polyfit(t[i0:], snr[i0:] ** 2, 1)[0], M0=M0, M1=M1, dM=M1 - M0, X0=X0, X1=X1, rate=X1 - X0,
                sigma0=sigma(0, phi), sigma1=sigma(1, phi), snrShot=snrShot, noiseIncluded=noiseOn,
                topFockPop=data['topFockPop'], traceError=data['traceError'], spectralAbscissa=data['spectralAbscissa'])
    return snr, info


def calculateSNR(params, phi, tMax, tRes, phiRes=64, returnInfo=False, warn=True, method='sparse',
                 init='vacuum', Ncav=None):
    """
    SNR(tau) of the integrated homodyne signal for telling the outer qubit in |g> from |e>.

    Parameters:
        params (dict): parameter dictionary.
        phi (float or 'auto'): homodyne phase; 'auto' picks the best one, see snrFromData.
        tMax (float): the SNR is computed for tau in [0, tMax]. Must be well above the measurement time.
        tRes (int): number of time steps. The double integral uses the trapezoid rule, so dt = tMax/(tRes-1) has to
            resolve the fastest oscillation in the correlation functions (roughly the qubit/cavity detunings).
        phiRes (int): number of phases scanned for phi='auto'.
        returnInfo (bool): also return the info dict of snrFromData.
        warn, method, init, Ncav: see regressionData.

    Returns: snr, tList  (and info if returnInfo=True)
    """
    p = withDerived(params)
    data = regressionData(p, tMax, tRes, warn=warn, method=method, init=init, Ncav=Ncav)
    snr, info = snrFromData(p, data, phi=phi, phiRes=phiRes)
    if returnInfo:
        return snr, data['tList'], info
    return snr, data['tList']


##############################################################################
## 4. Sweeps
##############################################################################

PARAM_LABELS = {
    'omega_r': r'$\omega_r$', 'omega_q': r'$\omega_q$', 'omega_s': r'$\omega_s$', 'omega_d': r'$\omega_d$',
    'beta': r'$\beta$', 'g': r'$g$', 'gd': r'$g_d$', 'theta_q': r'$\theta_q$', 'theta_s': r'$\theta_s$',
    'kappac': r'$\kappa_c$', 'kappa': r'$\kappa$',
    'Gamma_1s': r'$\Gamma_1^{s}$', 'Gamma_phis': r'$\Gamma_\phi^{s}$',
    'Gamma_1t': r'$\Gamma_1^{\tau}$', 'Gamma_phit': r'$\Gamma_\phi^{\tau}$',
}


def parseSweep(sweep, params):
    """
    sweep = [name, minimum, maximum, number of values] or [name, minimum, maximum, number, 'log'].
    `name` is 'omegad', 'omegaq' or any key of the parameter dictionary (beta, g, gd, kappac, theta_q, ...).
    Returns (name, key in params, array of values).
    """
    name, lo, hi, num = sweep[0], sweep[1], sweep[2], int(sweep[3])
    key = SWEEP_ALIASES.get(name, name)
    if key in ('C', 'S', 'Gamma_2s', 'Gamma_2t'):
        raise KeyError(f"'{key}' is derived from other parameters (see withDerived) and is overwritten at every point, "
                       f"so sweeping it does nothing. Sweep theta_q/theta_s or Gamma_1*/Gamma_phi* instead.")
    if key not in params:
        raise KeyError(f"Cannot sweep '{name}': '{key}' is not a parameter. Known: {sorted(params)}")
    logSpacing = len(sweep) > 4 and sweep[4] == 'log'
    values = np.geomspace(lo, hi, num) if logSpacing else np.linspace(lo, hi, num)
    return name, key, values


def sweepAxis(name, values, params):
    """Values and label to show on a plot axis. omegad -> Delta_r, omegaq -> omega_r - omega_q."""
    if name == 'omegad':
        return params['omega_r'] - values, r'$\Delta_r = \omega_r - \omega_d$'
    if name == 'omegaq':
        return params['omega_r'] - values, r'$\omega_r - \omega_q$'
    key = SWEEP_ALIASES.get(name, name)
    return values, PARAM_LABELS.get(key, texSafe(key))


_threadLimit = None


def initWorker():
    """Runs once in every worker process: restrict BLAS/OpenMP to one thread, otherwise nJobs workers each start
    one thread per core and slow each other down. (The limit lasts as long as the object in the global is alive.)"""
    global _threadLimit
    try:
        from threadpoolctl import threadpool_limits
        _threadLimit = threadpool_limits(limits=1)
    except ImportError:
        pass


def sweepPoint(args):
    """One point of a sweep (a top-level function so that it can be sent to worker processes)."""
    p, phi, tMax, tRes, phiRes, method, init, Ncav = args
    try:
        snr, tList, info = calculateSNR(p, phi, tMax, tRes, phiRes=phiRes, returnInfo=True, warn=False,
                                        method=method, init=init, Ncav=Ncav)
    except np.linalg.LinAlgError:
        return None
    info = {k: v for k, v in info.items() if np.ndim(v) == 0}      # drop the per-time arrays
    info['snr'] = snr
    return info


def sweepMeasurementTime(params, sweep, sweep2=None, phi='auto', tMax=40, tRes=200, phiRes=64, nJobs=1,
                         method='sparse', init='vacuum', Ncav=None):
    """
    Computes the measurement time tau_m (first tau with SNR = 1) on a one- or two-dimensional grid of parameters.

    Parameters:
        params (dict): parameter dictionary (fixed values for everything that is not swept).
        sweep (list): [name, min, max, number(, 'log')], see parseSweep.
        sweep2 (list or None): optional second sweep, same format.
        phi (float or 'auto'): homodyne phase, 'auto' optimizes it separately at every point.
        tMax, tRes: time grid, see calculateSNR. tau_m = inf (stored as nan) if SNR = 1 is not reached before tMax.
        phiRes (int): phases scanned for phi='auto'.
        nJobs (int): number of worker processes (points are independent, so this parallelizes well). Each worker is
            limited to one BLAS thread if `threadpoolctl` is installed (pip install threadpoolctl); otherwise also set
            OMP_NUM_THREADS=1 before starting Python. Needs the `if __name__ == '__main__':` guard on Windows/macOS.
        method, init, Ncav: see regressionData.

    Returns:
        results (dict) with arrays of shape (len(values2), len(values1)) (or (1, len(values1)) for a 1D sweep):
            tauM, snrMax, tauAtMax, phi, GammaM, topFockPop, and snr of shape (len(values2), len(values1), tRes),
            the sweep definitions (name1, values1, name2, values2), the time grid tList, and `best`: the sweep values
            (and tauM, phi, snrMax) of the point with the shortest measurement time, or None if no point reached SNR = 1.
    """
    name1, key1, values1 = parseSweep(sweep, params)
    if sweep2 is None:
        name2, key2, values2 = None, None, np.array([np.nan])
    else:
        name2, key2, values2 = parseSweep(sweep2, params)
        if key2 == key1:
            raise ValueError("The two sweeps change the same parameter")

    jobs = []
    for v2 in values2:
        for v1 in values1:
            p = dict(params)
            p[key1] = v1
            if key2 is not None:
                p[key2] = v2
            jobs.append((withDerived(p), phi, tMax, tRes, phiRes, method, init, Ncav))

    if nJobs == 1:
        outs = [sweepPoint(job) for job in tqdm(jobs)]
    else:
        with ProcessPoolExecutor(max_workers=nJobs, initializer=initWorker) as pool:
            outs = list(tqdm(pool.map(sweepPoint, jobs), total=len(jobs)))

    shape = (len(values2), len(values1))
    scalarKeys = ('tauM', 'snrMax', 'tauAtMax', 'phi', 'GammaM', 'topFockPop')
    res = {k: np.full(shape, np.nan) for k in scalarKeys}
    res['snr'] = np.full(shape + (int(tRes),), np.nan)
    for flat, out in enumerate(outs):
        j, i = divmod(flat, len(values1))
        if out is None:                       # the diagonalization failed at this point: leave it as nan
            continue
        for k in scalarKeys:
            res[k][j, i] = out[k]
        res['snr'][j, i] = out['snr']
    res['tauM'][~np.isfinite(res['tauM'])] = np.nan   # 'never reached' -> nan

    if np.nanmax(res['topFockPop']) > 1e-4:
        warnings.warn(f"Top Fock level population reaches {np.nanmax(res['topFockPop']):.1e} somewhere in the sweep: "
                      f"increase N.")

    res.update(name1=name1, values1=values1, name2=name2, values2=values2,
               tList=np.linspace(0, tMax, int(tRes)), best=None)
    if np.any(np.isfinite(res['tauM'])):
        j, i = np.unravel_index(np.nanargmin(res['tauM']), shape)
        res['best'] = dict(tauM=res['tauM'][j, i], phi=res['phi'][j, i], snrMax=res['snrMax'][j, i],
                           **{name1: values1[i]}, **({} if name2 is None else {name2: values2[j]}))
    return res


def plotSNRCurve(snr, tList, info, folder):
    """SNR(tau) at one parameter point, with the shot-noise-only SNR as reference."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.plot(tList, snr, color='blue', label='full (with correlations)')
    ax.plot(tList, info['snrShot'], color='orange', linestyle='-.', label=r'shot noise only ($\sigma^2=\tau$)')
    ax.hlines([0, 1], tList[0], tList[-1], colors=['k'], linestyles=['--'])
    if np.isfinite(info['tauM']):
        ax.axvline(info['tauM'], color='red', linestyle=':')
    tauText = f"{info['tauM']:.3g}" if np.isfinite(info['tauM']) else r"\infty"
    ax.set_title(rf"$\tau_m = {tauText},\ \phi = {info['phi']:.2f}$")
    ax.set_xlabel(r'$\tau$')
    ax.set_ylabel('SNR')
    ax.legend(loc='best', fontsize=12)
    fig.tight_layout()
    saveFigure(fig, folder, "SNR")


def plotSweep1D(res, p, tMax, folder):
    """Left: SNR(tau) against the swept parameter (white line: SNR = 1). Right: measurement time against the parameter."""
    x, xLabel = sweepAxis(res['name1'], res['values1'], p)
    order = np.argsort(x)
    x = x[order]
    snrMap = res['snr'][0][order]
    tauRow = res['tauM'][0][order]
    reached = np.isfinite(tauRow)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    mesh = ax1.pcolormesh(res['tList'], x, snrMap, cmap="viridis", shading="auto", rasterized=True)
    fig.colorbar(mesh, ax=ax1, label='SNR')
    if np.nanmin(snrMap) < 1 < np.nanmax(snrMap):
        ax1.contour(res['tList'], x, snrMap, levels=[1], colors='white')
    ax1.set_xlabel(r'$\tau$')
    ax1.set_ylabel(xLabel)

    ax2.plot(x[reached], tauRow[reached], 'o-', color='blue', markersize=4)
    if np.any(~reached):       # SNR = 1 not reached before tMax: show these points on the upper edge
        ax2.plot(x[~reached], np.full(np.count_nonzero(~reached), tMax), 'x', color='gray',
                 label=r'SNR $<1$ up to $\tau = t_{\max}$')
        ax2.legend(loc='best', fontsize=12)
    if res['best'] is not None:
        ax2.plot(x[np.nanargmin(tauRow)], res['best']['tauM'], '*', color='red', markersize=15)
    ax2.set_ylim(0, 1.05 * tMax)
    ax2.set_xlabel(xLabel)
    ax2.set_ylabel(r'$\tau_m$')
    fig.tight_layout()
    saveFigure(fig, folder, f"SNR_{res['name1']}")


def plotSweep2D(res, p, folder):
    """Left: measurement time (star: the shortest). Right: maximal SNR reached."""
    x, xLabel = sweepAxis(res['name1'], res['values1'], p)
    y, yLabel = sweepAxis(res['name2'], res['values2'], p)
    ox, oy = np.argsort(x), np.argsort(y)
    x, y = x[ox], y[oy]
    tauMap = np.ma.masked_invalid(res['tauM'][oy][:, ox])
    snrMaxMap = res['snrMax'][oy][:, ox]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    if tauMap.count() > 0:
        mesh = ax1.pcolormesh(x, y, tauMap, cmap="viridis_r", shading="auto", norm=LogNorm(), rasterized=True)
        fig.colorbar(mesh, ax=ax1, label=r'$\tau_m$')
        bj, bi = np.unravel_index(np.nanargmin(tauMap.filled(np.nan)), tauMap.shape)
        ax1.plot(x[bi], y[bj], '*', color='red', markersize=15)
    else:
        ax1.text(0.5, 0.5, 'SNR = 1 never reached\n(increase tMax)', ha='center', va='center', transform=ax1.transAxes)
    mesh = ax2.pcolormesh(x, y, snrMaxMap, cmap="viridis", shading="auto", rasterized=True)
    fig.colorbar(mesh, ax=ax2, label=r'$\max_\tau$ SNR')
    for ax, title in ((ax1, r'$\tau_m$'), (ax2, 'maximal SNR')):
        ax.set_xlabel(xLabel)
        ax.set_ylabel(yLabel)
        ax.set_title(title)
    fig.tight_layout()
    saveFigure(fig, folder, f"SNR_{res['name1']}_{res['name2']}")


def calculateSNRPlot(params, sweep=['none'], sweep2=None, phi='auto', tMax=40, tRes=200, phiRes=64, nJobs=1,
                     method='sparse', init='vacuum', Ncav=None):
    """
    Plots the SNR of the integrated signal and the measurement time tau_m (SNR(tau_m) = 1), optionally as a function of
    one or two swept parameters, and prints the parameters with the shortest tau_m.

        sweep = ['none']                          SNR(tau) for the parameters in `params`.
        sweep = [name, min, max, number]          1D sweep: colour map of SNR(tau) vs the parameter (white line:
                                                  SNR = 1) and tau_m vs the parameter.
        sweep = [...], sweep2 = [...]             2D sweep: maps of tau_m and of the maximal SNR.

    `name` is 'omegad', 'omegaq' or any key of `params` (beta, g, gd, kappac, theta_q, ...). Add 'log' as a fifth
    element for logarithmic spacing, e.g. ['beta', 0.1, 10, 30, 'log'].

    Parameters:
        params (dict): parameter dictionary.
        phi (float or 'auto'): homodyne phase; 'auto' optimizes it at every point.
        tMax (float): maximum integration time tau. Choose it well above the measurement time you expect; points that do
            not reach SNR = 1 before tMax are left blank in the tau_m plots.
        tRes (int): number of time steps. dt = tMax/(tRes-1) must resolve the oscillations of the correlation functions.
        phiRes (int): phases scanned for phi='auto'.
        nJobs (int): worker processes for sweeps (see sweepMeasurementTime).
        method, init, Ncav: see regressionData.

    Returns:
        For ['none']: dict with snr, tList and the info of calculateSNR. For sweeps: the dict of sweepMeasurementTime.
        The figure, the parameters and (for sweeps) the raw numbers (.npz) are written to the folder `calculateSNRPlot`.
    """
    p = withDerived(params)
    folder = outputFolder("calculateSNRPlot")

    if sweep[0] == 'none':
        snr, tList, info = calculateSNR(p, phi, tMax, tRes, phiRes=phiRes, returnInfo=True, method=method,
                                        init=init, Ncav=Ncav)
        plotSNRCurve(snr, tList, info, folder)
        writeParameters(folder / "SNRParameters.txt", p)
        print(f"tau_m = {info['tauM']:.4g}, phi = {info['phi']:.3f}, max SNR = {info['snrMax']:.3g} "
              f"at tau = {info['tauAtMax']:.3g}, slope of SNR^2 at late times = {info['GammaM']:.4g}")
        return dict(snr=snr, tList=tList, **info)

    res = sweepMeasurementTime(p, sweep, sweep2=sweep2, phi=phi, tMax=tMax, tRes=tRes, phiRes=phiRes, nJobs=nJobs,
                               method=method, init=init, Ncav=Ncav)
    name1, name2 = res['name1'], res['name2']
    if name2 is None:
        plotSweep1D(res, p, tMax, folder)
        base = f"SNR_{name1}"
        sweepsUsed = [(name1, res['values1'])]
    else:
        plotSweep2D(res, p, folder)
        base = f"SNR_{name1}_{name2}"
        sweepsUsed = [(name1, res['values1']), (name2, res['values2'])]
    writeParameters(folder / f"{base}Parameters.txt", p, sweepsUsed)
    np.savez(folder / f"{base}.npz", **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})

    if res['best'] is None:
        print("SNR = 1 was not reached anywhere in the sweep before tMax: increase tMax (or change the sweep range).")
    else:
        b = res['best']
        values = ", ".join(f"{k} = {v:.4g}" for k, v in b.items() if k in (name1, name2))
        if 'omegad' in (name1, name2):
            values += f"  (Delta_r = {p['omega_r'] - b['omegad']:.4g})"
        print(f"Shortest measurement time: tau_m = {b['tauM']:.4g} at {values}, phi = {b['phi']:.3f}, "
              f"max SNR = {b['snrMax']:.3g}")
    return res


##############################################################################
## 5. Running, comparing and plotting cases
##
##   runCase(params, ...)             one calculation -> a "case" dict (SNR, signal, noise, reduced dynamics, ...)
##   runCases / scanCases             several cases at once (different parameters / initial states / settings)
##   compareCases(cases, panels)      overlay the cases in a grid of panels, saved to compareCases/
##   compareInitialStates             how does the initial state of the detector change the early-time behaviour?
##   plotTimeEvolution                P(e/g), coherences, photons, signal rate vs time (long times)
##   plotSignalNoise                  signal and noise separately vs tau
##   analyzeTimescales                Liouvillian spectrum and bare scales -> suggested tMax, dt
##   parameterLadder / compareLadder  start from a minimal model, add one ingredient at a time
##############################################################################

def localExponent(tList, y):
    """Local power-law exponent d ln y / d ln t on t[1:] (0.5 = sqrt(t), 1 = linear, 1.5 = t^1.5)."""
    t, v = tList[1:], y[1:]
    with np.errstate(divide='ignore', invalid='ignore'):
        logv = np.where(v > 0, np.log(v), np.nan)
        return t, np.gradient(logv, np.log(t))


def earlyExponent(tList, y, frac=0.1):
    """Power-law exponent of y(t) from a log-log fit over the first `frac` of the grid (excluding t = 0)."""
    k = max(4, int(frac * len(tList)))
    t, v = tList[1:k], y[1:k]
    ok = v > 0
    if ok.sum() < 3:
        return np.nan
    return np.polyfit(np.log(t[ok]), np.log(v[ok]), 1)[0]


def settlingTime(tList, y, tol=0.02):
    """First time after which y stays within tol * (largest deviation from its final value) of its final value; inf if never."""
    deviation = np.abs(y - y[-1])
    scale = deviation.max()
    if scale <= 1e-9 * max(np.max(np.abs(y)), 1e-300):        # constant up to rounding: settled from the start
        return tList[0]
    last = np.nonzero(deviation > tol * scale)[0][-1]
    return tList[last + 1] if last + 1 < len(tList) else np.inf


def runCase(params, label=None, init='vacuum', tMax=10, tRes=200, phi='auto', phiRes=64, Ncav=None,
            method='sparse', noise=True, dynamics=True, warn=True):
    """
    One complete calculation, packaged for plotting and comparing (see compareCases).

    Parameters: see calculateSNR / regressionData. Additionally
        label (str): name used in legends (default: the initial state).
        noise (bool): False -> no correlators; only signal and dynamics (cheap: use it for long times). The SNR
            is then shot-noise limited and noise panels show sqrt(tau).
        dynamics (bool): also store the reduced dynamics (populations, coherences, photons).

    Returns a dict ("case") with: label, params, init, Ncav, tMax, tList, snr, aExp, dynamics, earlyExponent,
        tSettleRate, and everything in the info dict of snrFromData (phi, tauM, snrMax, M0, M1, dM, sigma0, ...).
        Arrays indexed [0]/[1] refer to the outer qubit starting in |g> / |e>.
    """
    p = withDerived(params)
    data = regressionData(p, tMax, tRes, warn=warn, method=method, init=init, Ncav=Ncav, noise=noise, dynamics=dynamics)
    snr, info = snrFromData(p, data, phi=phi, phiRes=phiRes)
    case = dict(info)
    case.update(label=label if label is not None else f"init = {initName(init)}", params=p, init=init,
                Ncav=data['Ncav'], tMax=tMax, tList=data['tList'], snr=snr, aExp=data['aExp'], dynamics=data['dynamics'])
    case['earlyExponent'] = earlyExponent(case['tList'], snr)
    case['tSettleRate'] = settlingTime(case['tList'], case['rate'])
    return case


def printCaseSummary(case):
    """One-paragraph numerical summary of a case."""
    tm = case['tauM']
    tmText = f'{tm:.4g}' if np.isfinite(tm) else 'never (increase tMax)'
    print(f"[{case['label']}] init={initName(case['init'])}  phi={case['phi']:.3f}  tau_m={tmText}  "
          f"max SNR={case['snrMax']:.3g}  early SNR ~ tau^{case['earlyExponent']:.2f}  "
          f"signal-rate settles at t={case['tSettleRate']:.3g}" + ('' if case['noiseIncluded'] else '  (shot noise only)'))


def runCases(params, variations, **common):
    """
    Runs several cases. `variations` is a list of dicts; each may contain
        'label'   legend text
        'params'  dict of parameter overrides for that case
        anything else is passed to runCase for that case only (init, tMax, tRes, Ncav, phi, noise, ...)
    `common` are runCase keyword arguments shared by all cases.
    """
    cases = []
    for variation in variations:
        settings = dict(common)
        settings.update(variation)
        label = settings.pop('label', None)
        p = dict(params)
        p.update(settings.pop('params', {}))
        cases.append(runCase(p, label=label, **settings))
        printCaseSummary(cases[-1])
    return cases


def scanCases(params, key, values, **common):
    """Runs one case per value of the parameter `key` (e.g. 'beta', 'kappa', 'gd', 'theta_s')."""
    return runCases(params, [dict(label=f"{key} = {v:.3g}", params={key: v}) for v in values], **common)


# ---- Plotting ------------------------------------------------------------------------------------------------------
# In every panel the colour identifies the case and the line style the quantity. Each axis gets its own legend.

COLORS = plt.get_cmap('tab10').colors
G, E = r'$|g\rangle$', r'$|e\rangle$'
START = {0: f'outer qubit starts in {G}', 1: f'outer qubit starts in {E}'}   # for the two outer-qubit initial states


def setPanel(ax, cases, title, xlabel, ylabel, styles, titleSize=13):
    """
    Titles, labels and the legend of one axis. The legend lists the cases (coloured, only if there are several), then the
    line styles `styles` = [(label, dict of Line2D options), ...] (grey if there are several cases, otherwise in the colour
    of the single case), then everything on the axis that was drawn with a label= (the black reference lines).
    """
    ax.set_title(title, fontsize=titleSize)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    severalCases = len(cases) > 1
    styleColor = 'grey' if severalCases else COLORS[0]
    handles = []
    if severalCases:
        handles += [Line2D([], [], color=COLORS[i % 10], lw=2.2, label=texSafe(c['label'])) for i, c in enumerate(cases)]
    handles += [Line2D([], [], color=styleColor, label=label, **options) for label, options in styles]
    handles += ax.get_legend_handles_labels()[0]
    ax.legend(handles=handles, fontsize=9, loc='best', framealpha=0.85)


def panelSNR(ax, cases):
    for i, c in enumerate(cases):
        ax.plot(c['tList'], c['snr'], color=COLORS[i % 10])
        ax.plot(c['tList'], c['snrShot'], color=COLORS[i % 10], ls=':', lw=1.5)
        if np.isfinite(c['tauM']):
            ax.plot([c['tauM']], [1], 'o', color=COLORS[i % 10], ms=5)
    ax.axhline(1, color='k', ls='--', lw=0.8, label='SNR = 1')
    setPanel(ax, cases, 'SNR', r'$\tau$', 'SNR',
             [('SNR (with correlations)', dict(ls='-')), ('shot noise only', dict(ls=':')),
              (r'$\tau_m$ (SNR = 1)', dict(ls='', marker='o'))])


def panelExponent(ax, cases):
    for i, c in enumerate(cases):
        t, exponent = localExponent(c['tList'], c['snr'])
        ax.plot(t, exponent, color=COLORS[i % 10])
    ax.axhline(0.5, color='k', ls=':', lw=0.8, label=r'0.5 ($\sqrt{\tau}$) and 1 (linear)')
    ax.axhline(1.0, color='k', ls=':', lw=0.8)
    ax.set_ylim(-0.5, 3)
    setPanel(ax, cases, 'local exponent of the SNR', r'$\tau$', r'd ln SNR / d ln $\tau$', [('SNR exponent', dict(ls='-'))])


def panelSignal(ax, cases):
    for i, c in enumerate(cases):
        ax.plot(c['tList'], np.abs(c['dM']), color=COLORS[i % 10])
    setPanel(ax, cases, 'signal', r'$\tau$', r'$|\Delta M|$', [(r'$|\langle M\rangle_e-\langle M\rangle_g|$', dict(ls='-'))])


def panelMeans(ax, cases):
    for i, c in enumerate(cases):
        ax.plot(c['tList'], c['M0'], color=COLORS[i % 10], ls='-')
        ax.plot(c['tList'], c['M1'], color=COLORS[i % 10], ls='--')
    setPanel(ax, cases, 'mean integrated signal', r'$\tau$', r'$\langle M\rangle$',
             [(f'outer qubit {G}', dict(ls='-')), (f'outer qubit {E}', dict(ls='--'))])


def panelNoise(ax, cases):
    for i, c in enumerate(cases):
        ax.plot(c['tList'], c['sigma0'], color=COLORS[i % 10], ls='-')
        ax.plot(c['tList'], c['sigma1'], color=COLORS[i % 10], ls='--')
    ax.plot(cases[0]['tList'], np.sqrt(cases[0]['tList']), color='k', ls=':', lw=1, label=r'$\sqrt{\tau}$ (shot noise)')
    setPanel(ax, cases, 'noise', r'$\tau$', r'$\sigma$',
             [(rf'$\sigma$, outer qubit {G}', dict(ls='-')), (rf'$\sigma$, outer qubit {E}', dict(ls='--'))])


def panelRate(ax, cases):
    for i, c in enumerate(cases):
        ax.plot(c['tList'], c['rate'], color=COLORS[i % 10])
        if np.isfinite(c['tSettleRate']):
            ax.axvline(c['tSettleRate'], color=COLORS[i % 10], ls=':', lw=1.0, alpha=0.8)
    ax.axhline(0, color='k', lw=0.5)
    setPanel(ax, cases, 'instantaneous signal rate', r'time $t$', r'$d\Delta M/d\tau$',
             [(r'$d\Delta M/d\tau$', dict(ls='-')), ('settling time', dict(ls=':'))])


# Panels showing the reduced dynamics: name -> (key in case['dynamics'], title, y label). Solid / dashed: outer qubit in |g> / |e>.
DYNAMICS_PANELS = {
    'outerPe':  ('outerPe', 'outer qubit excited-state probability', r'$P_e$'),
    'outerCoh': ('outerCoh', 'outer qubit coherence', r'$|\rho_{eg}|$'),
    'innerPe':  ('innerPe', 'inner qubit excited-state probability', r'$P_e$'),
    'innerCoh': ('innerCoh', 'inner qubit coherence', r'$|\rho_{eg}|$'),
    'photons':  ('photons', 'photon number', r'$\langle a^\dagger a\rangle$'),
}


def panelDynamics(ax, cases, name):
    key, title, ylabel = DYNAMICS_PANELS[name]
    for i, c in enumerate(cases):
        if c['dynamics'] is not None:
            for j, ls in ((0, '-'), (1, '--')):
                ax.plot(c['tList'], c['dynamics'][key][j], color=COLORS[i % 10], ls=ls)
    setPanel(ax, cases, title, r'time $t$', ylabel, [(START[0], dict(ls='-')), (START[1], dict(ls='--'))])


PANELS = {'snr': panelSNR, 'exponent': panelExponent, 'signal': panelSignal, 'means': panelMeans,
          'noise': panelNoise, 'rate': panelRate}
ALL_PANELS = list(PANELS) + list(DYNAMICS_PANELS)


def writeCases(filename, cases):
    """Text file with the settings and parameters of every case."""
    with open(filename, 'w') as f:
        for c in cases:
            f.write(f"## {c['label']}\n")
            f.write(f"init = {initName(c['init'])}, Ncav = {c['Ncav']}, tMax = {c['tMax']}, phi = {c['phi']:.4f}, "
                    f"tau_m = {c['tauM']:.5g}, noise included = {c['noiseIncluded']}\n")
            for key in PARAM_ORDER:
                f.write(f"  {key} = {c['params'][key]}\n")
            f.write("\n")


def compareCases(cases, panels=('snr', 'signal', 'noise'), name='comparison', xscale='linear', logy=(), ncols=None,
                 panelSize=(5.8, 4.6), outputDir='compareCases'):
    """
    Overlays one or several cases in a grid of panels and saves it to outputDir/name.pdf and .png (settings in name.txt).
    Every panel has its own legend: coloured entries identify the cases, and the line-style key (solid / dashed / dotted)
    says what each style means in that panel.

    Parameters:
        cases: a case or a list of cases from runCase / runCases / scanCases / compareInitialStates / ...
        panels: any of 'snr', 'exponent', 'signal', 'means', 'noise', 'rate',
                'outerPe', 'outerCoh', 'innerPe', 'innerCoh', 'photons'.
        xscale ('linear' or 'log'): time axis; 'log' shows the early-time power laws and the long-time plateau at once.
        logy (iterable of panel names): panels with a logarithmic y axis.
    """
    if isinstance(cases, dict):
        cases = [cases]
    ncols = ncols or min(3, len(panels))
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panelSize[0] * ncols, panelSize[1] * nrows), squeeze=False)
    axes = axes.ravel()
    for ax, panel in zip(axes, panels):
        if panel in PANELS:
            PANELS[panel](ax, cases)
        elif panel in DYNAMICS_PANELS:
            panelDynamics(ax, cases, panel)
        else:
            raise KeyError(f"unknown panel '{panel}'; available: {ALL_PANELS}")
        ax.set_xscale(xscale)
        if panel in logy:
            ax.set_yscale('log')
    for ax in axes[len(panels):]:
        ax.axis('off')
    fig.tight_layout()
    folder = outputFolder(outputDir)
    saveFigure(fig, folder, name)
    writeCases(folder / f"{name}.txt", cases)
    return cases


def expandInits(inits):
    """A group name from INIT_GROUPS, one initial state (name or dict) or a list of them -> a list of initial states."""
    if isinstance(inits, str):
        return list(INIT_GROUPS[inits]) if inits in INIT_GROUPS else [inits]
    if isinstance(inits, dict):
        return [inits]
    return list(inits)


def compareInitialStates(params, inits=('vacuum', 'steady'), beta=None, panels=('snr', 'exponent', 'signal', 'noise'),
                         name=None, **kw):
    """
    How does the initial state of the detector change the early-time behaviour?
    Expectation (weak drive): starting in the steady state there are no transients, signal ~ tau and noise ~ sqrt(tau),
    i.e. SNR ~ sqrt(tau) (local exponent 0.5) from the beginning.

    Parameters:
        inits: a list of initial states, or the name of a group in INIT_GROUPS ('basic', 'qubit', 'cavity', 'entangled').
               Entries are names from INIT_STATES or dicts for custom states (see section 2).
        beta: override the drive amplitude (e.g. 0.1 for weak drive).
        name: file name (default 'initialStates', or 'initialStates_<group>' for a group).
        kw -> runCase (tMax, tRes, Ncav, ...).
    """
    if name is None:
        name = f'initialStates_{inits}' if isinstance(inits, str) and inits in INIT_GROUPS else 'initialStates'
    p = dict(params)
    if beta is not None:
        p['beta'] = beta
    cases = runCases(p, [dict(label=f"init = {initName(i)}", init=i) for i in expandInits(inits)], **kw)
    return compareCases(cases, panels=panels, name=name)


def plotDynamicsGrid(cases, name='timeEvolution', xscale='linear', outputDir='compareCases'):
    """
    Time evolution of the relevant operators for one or several cases (colour = case). Left / right column: the outer
    qubit (the measured system) starts in |g> / |e>. Every axis has its own legend.
        row 1  outer qubit: P_e (solid), P_g (dashed), coherence |rho_eg| (dotted)
        row 2  inner qubit (the detector qubit; cavity and outer qubit traced out): P_e, P_g, |rho_eg|
        row 3  the same inner qubit, but only P_e and |rho_eg| (zoom: P_e is small for weak drive)
        row 4  cavity: <n> = <a^dag a> (solid) and the coherent part |<a>|^2 (dashed)
        row 5  signal. Left: the homodyne signal rate X = d<M>/dtau for outer qubit |g> (solid), |e> (dashed) and their
               difference (dotted). Right: the integrated signal <M> for |g> (solid), |e> (dashed) and Delta M (dotted).
    """
    if isinstance(cases, dict):
        cases = [cases]
    if any(c['dynamics'] is None for c in cases):
        raise ValueError("these cases were run with dynamics=False")

    # (title, y label, [(key in case['dynamics'], line style, legend label), ...])
    probabilities = lambda who: [(who + 'Pe', '-', r'$P_e$'), (who + 'Pg', '--', r'$P_g$'),
                                 (who + 'Coh', ':', r'coherence $|\rho_{eg}|$')]
    rows = [('outer qubit', 'probability / coherence', probabilities('outer')),
            ('inner qubit (cavity and outer qubit traced out)', 'probability / coherence', probabilities('inner')),
            ('inner qubit, zoom', r'$P_e$, $|\rho_{eg}|$',
             [('innerPe', '-', r'$P_e$'), ('innerCoh', ':', r'coherence $|\rho_{eg}|$')]),
            ('cavity', 'photons',
             [('photons', '-', r'$\langle n\rangle=\langle a^\dagger a\rangle$'),
              ('coherentPhotons', '--', r'$|\langle a\rangle|^2$ (coherent part)')])]

    fig, axes = plt.subplots(5, 2, figsize=(12.5, 20), squeeze=False)
    for r, (title, ylabel, series) in enumerate(rows):
        for j in (0, 1):
            ax = axes[r][j]
            for i, c in enumerate(cases):
                for key, ls, _ in series:
                    ax.plot(c['tList'], c['dynamics'][key][j], color=COLORS[i % 10], ls=ls)
            setPanel(ax, cases, f"{title}\n{START[j]}", r'time $t$ ($=\tau$ for the signal)', ylabel if j == 0 else '',
                     [(label, dict(ls=ls)) for _, ls, label in series], titleSize=11)

    # last row: signal rate (left) and integrated signal (right), each for the outer qubit in |g>, |e> and their difference
    for ax, keys, title, ylabel, label in (
            (axes[4][0], ('X0', 'X1', 'rate'), 'homodyne signal rate', r'$\langle X\rangle=d\langle M\rangle/d\tau$', r'\langle X\rangle'),
            (axes[4][1], ('M0', 'M1', 'dM'), 'integrated signal', r'$\langle M\rangle$', r'\langle M\rangle')):
        for i, c in enumerate(cases):
            for key, ls in zip(keys, ('-', '--', ':')):
                ax.plot(c['tList'], c[key], color=COLORS[i % 10], ls=ls)
        setPanel(ax, cases, title, r'time $t$ ($=\tau$ for the signal)', ylabel,
                 [(rf'${label}$, outer qubit {G}', dict(ls='-')), (rf'${label}$, outer qubit {E}', dict(ls='--')),
                  (r'difference $e-g$', dict(ls=':'))], titleSize=11)

    for ax in axes.ravel():
        ax.set_xscale(xscale)
    fig.tight_layout()
    folder = outputFolder(outputDir)
    saveFigure(fig, folder, name)
    writeCases(folder / f"{name}.txt", cases)
    return cases


def plotTimeEvolution(params, inits=('vacuum',), tMax=60, tRes=400, name='timeEvolution', xscale='linear',
                      noise=False, **kw):
    """
    Time evolution out to long times of P(e), P(g) and the coherences of the outer qubit and of the inner qubit (cavity and
    outer qubit traced out), the photon number, and the homodyne signal, for the outer qubit starting in |g> and in |e>.
    `inits` is one initial state, a group name or a list of them (compared in one figure), see section 2.
    noise=False (default) skips the correlators, which makes long runs cheap (the SNR is then shot-noise limited).
    Note: if S = 0 and Gamma_1t = 0 the outer qubit is conserved (P_e stays at 0 / 1); use theta_s != 0 or
    Gamma_1t > 0 to see it evolve.
    """
    cases = runCases(params, [dict(label=f"init = {initName(i)}", init=i) for i in expandInits(inits)],
                     tMax=tMax, tRes=tRes, noise=noise, dynamics=True, **kw)
    plotDynamicsGrid(cases, name=name, xscale=xscale)
    return cases


def plotSignalNoise(params, init='vacuum', tMax=10, tRes=200, name='signalNoise',
                    panels=('means', 'signal', 'noise', 'snr'), xscale='linear', **kw):
    """Signal <M>_g, <M>_e, |Delta M| and noise sigma_g, sigma_e separately as functions of tau (plus the SNR)."""
    case = runCase(params, label=f"init = {initName(init)}", init=init, tMax=tMax, tRes=tRes, dynamics=False, **kw)
    printCaseSummary(case)
    compareCases(case, panels=panels, name=name, xscale=xscale)
    return case


# Parameter ladder: (label, keys that are switched on at that stage)
LADDER_ORDER = [
    ('internal loss kappa',   ['kappa']),
    ('inner dephasing',       ['Gamma_phis']),
    ('inner relaxation',      ['Gamma_1s']),
    ('outer dephasing',       ['Gamma_phit']),
    ('outer relaxation',      ['Gamma_1t']),
    ('inner mixing theta_q',  ['theta_q']),
    ('outer mixing theta_s',  ['theta_s']),
]


def parameterLadder(params, order=LADDER_ORDER):
    """
    List of (label, params) that starts from a minimal model and adds one ingredient of the full model at a time
    (cumulatively). Minimal model: all frequencies, g, gd, beta, kappac of `params`, but no internal cavity loss
    (kappa = kappac), no qubit decoherence (all Gamma = 0) and no qubit mixing (theta = 0, so C = 1, S = 0: a pure
    dispersive coupling gd tz sz and no flip-flop). Stages that would not change anything are skipped.
    """
    full = withDerived(params)
    current = dict(full, kappa=full['kappac'], Gamma_1s=0.0, Gamma_phis=0.0, Gamma_1t=0.0, Gamma_phit=0.0,
                   theta_q=0.0, theta_s=0.0)
    stages = [('minimal', withDerived(current))]
    for label, keys in order:
        if all(current[k] == full[k] for k in keys):
            continue
        current = dict(current, **{k: full[k] for k in keys})
        stages.append(('+ ' + label, withDerived(current)))
    return stages


def compareLadder(params, order=LADDER_ORDER, panels=('snr', 'signal', 'noise'), name='ladder', **kw):
    """Runs and overlays every stage of parameterLadder (kw -> runCase, e.g. init='steady', Ncav=6, tMax=10)."""
    stages = parameterLadder(params, order)
    cases = runCases(params, [dict(label=label, params=p) for label, p in stages], **kw)
    return compareCases(cases, panels=panels, name=name)


def analyzeTimescales(params, Ncav=6, name='timescales', plot=True, nShow=8, outputDir='compareCases'):
    """
    Which timescales does the problem have?
    Prints the bare rates / frequencies and the spectrum of the full Liouvillian (dense diagonalization, so keep Ncav
    small; fine for weak drive). Every eigenvalue lambda = -gamma + i*omega is a mode e^{lambda t}: gamma = decay rate,
    omega = oscillation frequency. Zero modes are steady states / conserved quantities (e.g. outer-qubit populations
    when Gamma_1t = 0 and S = 0). The slowest non-zero decay rate sets how long one has to simulate to see the
    steady state; the fastest oscillation among the not-too-fast-decaying modes sets the needed time step.

    Returns a dict: lam, gammaSlowest, nZeroModes, omegaMax, suggestedTMax, suggestedTRes.
    """
    p = withDerived(params)
    if Ncav > 10:
        warnings.warn("Dense diagonalization of the Liouvillian is expensive for Ncav > 10.")
    ops = makeOperators(Ncav)
    lam = la.eigvals(buildLiouvillian(hamiltonian(p, ops), collapseOps(p, ops)).toarray())
    lam = lam[np.argsort(-lam.real)]
    gamma, omega = -lam.real, lam.imag
    zero = gamma < 1e-9
    nZero = int(zero.sum())

    bare = [('kappa (cavity decay)', p['kappa']), ('Gamma_1s (inner T1 rate)', p['Gamma_1s']),
            ('Gamma_2s (inner T2 rate)', p['Gamma_2s']), ('Gamma_1t (outer T1 rate)', p['Gamma_1t']),
            ('Gamma_2t (outer T2 rate)', p['Gamma_2t']),
            ('|Delta_r|', abs(p['omega_r'] - p['omega_d'])), ('|Delta_q|', abs(p['omega_q'] - p['omega_d'])),
            ('|Delta_s|', abs(p['omega_s'] - p['omega_d'])), ('g', p['g']), ('gd', p['gd']),
            ('2 gd C (qubit shift per outer state)', 2 * abs(p['gd'] * p['C'])), ('gd S (flip-flop)', abs(p['gd'] * p['S'])),
            ('sqrt(kappac) beta (drive)', np.sqrt(p['kappac']) * abs(p['beta']))]
    print(f"--- Timescales (Ncav = {Ncav}) ---")
    print("bare scales (rates and frequencies in the units of the parameters):")
    for label, v in bare:
        print(f"   {label:40s} {v:10.4g}   (1/x = {'inf' if v == 0 else f'{1 / v:.4g}'})")
    print(f"zero modes: {nZero}  (1 = unique steady state; more = conserved quantities / degenerate steady states)")

    nonzero = np.nonzero(~zero)[0]
    slow = nonzero[np.argsort(gamma[nonzero])][:nShow]
    print(f"slowest {nShow} non-zero modes:  decay rate gamma, frequency omega, 1/gamma")
    for i in slow:
        print(f"   gamma = {gamma[i]:10.4g}   omega = {omega[i]:10.4g}   1/gamma = {1 / gamma[i]:10.4g}")
    gammaSlow = float(gamma[slow[0]]) if len(slow) else np.nan

    # the fastest oscillation among the modes that do not decay much faster than the dissipators
    rateCut = 2 * (p['kappa'] + p['Gamma_1s'] + 2 * p['Gamma_phis'] + p['Gamma_1t'] + 2 * p['Gamma_phit'] + 1e-12)
    relevant = (gamma > 1e-9) & (gamma <= rateCut)
    omegaMax = float(np.max(np.abs(omega[relevant]))) if relevant.any() else float(np.max(np.abs(omega)))
    tMaxSuggested = 5.0 / gammaSlow
    dtSuggested = 0.25 / omegaMax if omegaMax > 0 else np.nan
    tResSuggested = None
    if np.isfinite(tMaxSuggested * dtSuggested):
        tResSuggested = int(np.clip(np.ceil(tMaxSuggested / dtSuggested) + 1, 50, 2000))
    print(f"suggestion: tMax ~ 5/gamma_slowest = {tMaxSuggested:.4g};  dt <~ 0.25/omega_max = {dtSuggested:.4g} "
          f"(omega_max = {omegaMax:.4g} among modes with gamma <= {rateCut:.3g})  ->  tRes ~ {tResSuggested}")
    print("(with noise=True the n x n correlators limit tRes to ~1500; use noise=False for longer runs)")

    if plot:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(omega[~zero], np.maximum(gamma[~zero], 1e-6), s=12, alpha=0.7, label='all non-zero modes')
        if len(slow):
            ax.scatter(omega[slow], gamma[slow], s=30, color='r', label=f'{len(slow)} slowest modes')
        ax.set_yscale('log')
        ax.set_xlabel(r'oscillation frequency $\omega=\mathrm{Im}\,\lambda$')
        ax.set_ylabel(r'decay rate $\gamma=-\mathrm{Re}\,\lambda$')
        ax.set_title('Liouvillian spectrum', fontsize=14)
        ax.legend(fontsize=11)
        fig.tight_layout()
        saveFigure(fig, outputFolder(outputDir), name)
    return dict(lam=lam, gammaSlowest=gammaSlow, nZeroModes=nZero, omegaMax=omegaMax,
                suggestedTMax=tMaxSuggested, suggestedTRes=tResSuggested)


##############################################################################
## 6. QuTiP-based tools: steady states, master-equation plots, and a reference implementation
##############################################################################

def calculateSteadyState(params, sweep=['omegad', -5, 5, 250]):
    """
    Steady-state density matrices with the outer qubit frozen in the ground state (tz = -1) and in the excited state
    (tz = +1), for every value of a swept parameter. See detectorSteadyState for what "frozen" means.

    Parameters:
        params (dict): parameter dictionary.
        sweep (list): [name ('omegad', 'omegaq' or any parameter), minimum, maximum, number of values].

    Returns:
        density_Ground, density_Excited: lists of density matrices (ndarrays on cavity x inner qubit), one per sweep value.
        sweepInfo: [name of the swept parameter, array of its values].
    """
    p = withDerived(params)
    ops = makeOperators()
    name, key, values = parseSweep(sweep, p)

    density_Ground, density_Excited = [], []
    for value in values:
        q = withDerived(dict(p, **{key: value}))
        density_Ground.append(detectorSteadyState(q, -1, ops))
        density_Excited.append(detectorSteadyState(q, +1, ops))
    return density_Ground, density_Excited, [name, values]


def steadyStateAlphas(density, ops):
    """<a> in the two lists of steady states returned by calculateSteadyState."""
    a = ops.aRed.full()
    return [np.array([np.trace(a @ rho) for rho in states]) for states in density[:2]]


def calculateReflectionCompare(density, params):
    """
    Plots the reflection coefficient |r| from the steady states (density = output of calculateSteadyState) together with
    an analytical but simplified formula (weak drive, flip-flop term S neglected), for the outer qubit in |g> and in |e>.
    """
    p = withDerived(params)
    name, values = density[2]
    folder = outputFolder("calculateReflectionCompare")
    x, xLabel = sweepAxis(name, values, p)
    alphas = steadyStateAlphas(density, makeOperators())

    for alpha, tz, fileName in ((alphas[0], -1, "tauGround"), (alphas[1], +1, "tauExcited")):
        rNumerical = (p['beta'] + np.sqrt(p['kappac']) * alpha) / p['beta']
        rAnalytical = []
        for value in values:
            q = dict(p, **{SWEEP_ALIASES.get(name, name): value})
            Dr = q['omega_r'] - q['omega_d']
            Dq = q['omega_q'] - q['omega_d']
            qubit = p['g'] ** 2 / (p['Gamma_2s'] + 1j * (Dq + tz * 2 * p['gd'] * p['C']))   # inner qubit, shifted by +-2 gd C
            rAnalytical.append(1 - p['kappac'] / (p['kappa'] / 2 + 1j * Dr + qubit))

        fig, ax = plt.subplots(1, 1)
        ax.plot(x, np.abs(rNumerical), color='blue', label='numerical')
        ax.plot(x, np.abs(rAnalytical), color='red', label='analytical')
        ax.set_xlabel(xLabel)
        ax.set_ylabel(r'$|r|$')
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(rf'$\Gamma_1^\tau = {p["Gamma_1t"]}, S \approx {p["S"]:.2f}, C \approx {p["C"]:.2f}, \tau_z = {tz}$')
        ax.legend()
        fig.tight_layout()
        saveFigure(fig, folder, fileName)
    writeParameters(folder / "parameters.txt", p, [(name, values)])


def calculateMeasurementRate(density, params):
    """Plots the measurement rate Gamma_m = kappa/2 |<a>_e - <a>_g|^2 from the steady states (output of calculateSteadyState)."""
    p = withDerived(params)
    name, values = density[2]
    folder = outputFolder("calculateMeasurementRate")
    x, xLabel = sweepAxis(name, values, p)
    alphaGround, alphaExcited = steadyStateAlphas(density, makeOperators())

    fig, ax = plt.subplots(1, 1)
    ax.plot(x, p['kappa'] / 2 * np.abs(alphaGround - alphaExcited) ** 2, color='blue')
    ax.set_xlabel(xLabel)
    ax.set_ylabel(r'$\Gamma_m$')
    fig.tight_layout()
    saveFigure(fig, folder, "Gamma_m")
    writeParameters(folder / "parameters.txt", p, [(name, values)])


def MEsolve(params, rho0='ground', sweep=['none'], tMax=25, tRes=100, e_ops=None):
    """
    Full time evolution of the density matrix with QuTiP's master-equation solver (vacuum detector, outer qubit in |g> or |e>).

    Parameters:
        params (dict): parameter dictionary.
        rho0 (str): 'ground' or 'excited': the initial state of the outer qubit.
        sweep (list): ['none'] for one time evolution, or [name, min, max, number] to repeat it for several values of a parameter.
        tMax, tRes: time grid.
        e_ops (list or None): operators whose expectation values are returned (default [a, tz, sz, a^dag a]).

    Returns:
        densityList: list of density matrices (a list of such lists, one per sweep value, for a sweep).
        expectList: one array per operator in e_ops (shape (number of sweep values, number of time steps) for a sweep).
        sweepInfo: [name of the sweep, array of its values (nan for none), time array].
    """
    p = withDerived(params)
    ops = makeOperators()
    if e_ops is None:
        e_ops = [ops.a, ops.tz, ops.sz, ops.ad * ops.a]
    if rho0 not in ('ground', 'excited'):
        raise ValueError(f"rho0 must be 'ground' or 'excited', got {rho0}")
    start = initialStates(p, 'vacuum', ops)[0 if rho0 == 'ground' else 1]
    start = qt.Qobj(start, dims=ops.a.dims)
    tList = np.linspace(0, tMax, tRes)

    if sweep[0] == 'none':
        name, key, values = 'none', None, [None]
    else:
        name, key, values = parseSweep(sweep, p)

    densityList, expectList = [], [[] for _ in e_ops]
    for value in values:
        q = p if key is None else withDerived(dict(p, **{key: value}))
        result = qt.mesolve(hamiltonian(q, ops), start, tlist=tList, c_ops=collapseOps(q, ops), e_ops=e_ops)
        densityList.append(result.states)
        for k in range(len(e_ops)):
            expectList[k].append(result.expect[k])

    if key is None:
        return densityList[0], [x[0] for x in expectList], ['none', np.nan, tList]
    return densityList, [np.array(x) for x in expectList], [name, values, tList]


def calculateFullPlot(params, rho0='ground', sweep=['none', np.nan, np.nan, np.nan], tMax=25, tRes=100, e_ops=None):
    """
    Solves the master equation (MEsolve) and plots |r|, <tau_z>, <sigma_z> and <a^dagger a>, either as a function of time
    (sweep = ['none']) or as colour plots of time against the swept parameter.
    e_ops: the panels assume the operators [a, tz, sz, a^dag a] (the default).
    """
    p = withDerived(params)
    densityList, expectList, (name, values, tList) = MEsolve(p, rho0=rho0, sweep=sweep, tMax=tMax, tRes=tRes, e_ops=e_ops)
    r = 1 + np.sqrt(p['kappac']) * expectList[0] / p['beta']
    panels = [(np.abs(r), r"$|r|$"), (np.real(expectList[1]), r"$\langle \tau_z \rangle$"),
              (np.real(expectList[2]), r"$\langle \sigma_z \rangle$"), (np.real(expectList[3]), r"$\langle a^\dagger a \rangle$")]

    fig, axes = plt.subplots(2, 2)
    if name == 'none':
        fig.set_size_inches(10, 10)
        for ax, (data, label) in zip(axes.ravel(), panels):
            ax.plot(tList, data, color='blue')
            ax.set_xlabel('Time')
            ax.set_ylabel(label)
        fileName, sweeps = rho0 + "TimeEvolve", []
    else:
        fig.set_size_inches(15, 10)
        y, yLabel = sweepAxis(name, values, p)
        for ax, (data, label) in zip(axes.ravel(), panels):          # data has shape (len(y), len(tList))
            mesh = ax.pcolormesh(tList, y, data, cmap="viridis", shading="auto", rasterized=True)
            fig.colorbar(mesh, ax=ax, label=label).solids.set_rasterized(True)
            ax.set_xlabel('Time')
            ax.set_ylabel(yLabel)
        fileName, sweeps = rho0 + name.capitalize() + "SweepTimeEvolve", [(name, values)]

    fig.tight_layout()
    folder = outputFolder("calculateFullPlot")
    saveFigure(fig, folder, fileName)
    writeParameters(folder / f"{fileName}Parameters.txt", p, sweeps)


# ---- Reference implementation with QuTiP (slow; kept only to validate the code in section 3) ------------------------------

def correlatorQutip(params, tList, phi, outerState):
    """
    Matrix C_phi[i, k] = C_phi(t'=t_i, t=t_i+t_k) from QuTiP's correlation_2op_2t (the quantity that the regression code
    computes as 2 Re[e^{-2i phi} Caa] + 2 Re[Cada]). outerState is 0 / 1 for the outer qubit in |g> / |e>.
    """
    p = withDerived(params)
    ops = makeOperators()
    H, c_ops = hamiltonian(p, ops), collapseOps(p, ops)
    rho0 = qt.Qobj(initialStates(p, 'vacuum', ops)[outerState], dims=ops.a.dims)

    aT_at = qt.correlation_2op_2t(H, rho0, tList, tList, c_ops, ops.a, ops.a)
    adT_at = qt.correlation_2op_2t(H, rho0, tList, tList, c_ops, ops.ad, ops.a)
    adt_aT = np.conj(adT_at)                    # the other time orderings follow from complex conjugation
    adt_adT = np.conj(aT_at)

    aVals = qt.mesolve(H, rho0, tList, c_ops, e_ops=[ops.a]).expect[0]
    X = 2 * np.real(np.exp(-1j * phi) * aVals)
    n = len(tList)
    prod = np.zeros((n, n))                     # <X(t)><X(t')> for t >= t': the upper-left triangle of the matrix
    for i in range(n):
        prod[i, :n - i] = X[i] * X[i:]

    return np.exp(-2j * phi) * aT_at + adT_at + adt_aT + np.exp(2j * phi) * adt_adT - prod


def calculateSNR_qutip(params, phi, tMax, tRes):
    """SNR(tau) like calculateSNR, but with QuTiP's master-equation solver and correlation functions (slow)."""
    p = withDerived(params)
    tList = np.linspace(0, tMax, tRes)
    dt = tList[1] - tList[0]

    mean, std = [], []
    for rho0, outerState in (('ground', 0), ('excited', 1)):
        aExp = MEsolve(p, rho0=rho0, tMax=tMax, tRes=tRes, e_ops=[makeOperators().a])[1][0]
        mean.append(2 * np.sqrt(p['kappac']) * np.real(np.exp(-1j * phi) * cumtrapz0(aExp, dt)))
        C = correlatorQutip(p, tList, phi, outerState)
        std.append(np.sqrt(tList + p['kappac'] * doubleIntegralCumulative(C, dt)))

    snr = np.zeros_like(tList)
    snr[1:] = np.real(np.abs(mean[1] - mean[0])[1:] / (std[0][1:] + std[1][1:]))
    return snr, tList


def compareWithQutip(params, phi=0.3, tMax=8, tRes=20, method='sparse'):
    """
    Checks the regression code (method='sparse' or 'eig') against the QuTiP reference on a small grid (slow because of
    qt.correlation_2op_2t, so keep tRes small). Prints the largest deviations; they should be at the level of the QuTiP
    solver tolerance (~1e-6 or better).
    """
    p = withDerived(params)
    data = regressionData(p, tMax, tRes, method=method)
    n = len(data['tList'])
    valid = np.add.outer(np.arange(n), np.arange(n)) < n          # only t' + s <= tMax is on the grid

    for j, label in enumerate(('ground', 'excited')):
        Cq = np.real(correlatorQutip(p, data['tList'], phi, j))
        Cn = 2 * np.real(np.exp(-2j * phi) * data['Caa'][j]) + 2 * np.real(data['Cada'][j])
        print(f"{label}: max |C_qutip - C_regression| = {np.max(np.abs(Cq - Cn)[valid]):.2e}  "
              f"(max |C| = {np.max(np.abs(Cq[valid])):.2e})")

    snrQ, _ = calculateSNR_qutip(p, phi, tMax, tRes)
    snrE, _ = calculateSNR(p, phi, tMax, tRes, method=method)
    print(f"max |SNR_qutip - SNR_regression| = {np.max(np.abs(snrQ - snrE)):.2e}  (max SNR = {np.max(snrE):.3g})")


##############################################################################
## 7. Parameters: edit these. Everything below uses them.
##############################################################################
# all frequencies are in the RWA
params = {
    "omega_r": 0,    # frequency of the cavity
    "omega_q": 0,    # frequency of the inner qubit
    "omega_s": 2,    # frequency of the outer qubit
    "omega_d": 0,    # frequency of the drive

    "beta": 0.5,     # coherent drive amplitude

    "g": 20,         # light-matter coupling strength between the cavity and inner qubit
    "gd": 40,        # coupling strength between inner and outer qubit

    "theta_q": 0.2,  # mixing angle of the inner qubit
    "theta_s": 0.0,  # mixing angle of the outer qubit

    "kappac": 1,     # cavity coupling rate to the transmission line
    "kappa": 1,      # total cavity decay rate

    "Gamma_1s": 0.1,    # relaxation rate of inner qubit
    "Gamma_phis": 0.2,  # dephasing rate of inner qubit

    "Gamma_1t": 0.0,    # relaxation rate of outer qubit
    "Gamma_phit": 0.2,  # dephasing rate of outer qubit
}
# C, S, Gamma_2s and Gamma_2t are derived automatically (see withDerived),
# and the dissipators are rebuilt from these values inside each function.


## Overview figures for presentations (five figures into the folder `compareCases`)
def supervisorFigures(params, Ncav=10, tMax=20, tRes=400):
    """Five overview figures for presentation. Each one is written to the folder `compareCases`."""
    kw = dict(tMax=tMax, tRes=tRes, Ncav=Ncav)

    # 1. Early-time behaviour: empty cavity vs. detector already in its steady state (log time axis)
    cases = runCases(params, [dict(label='vacuum', init='vacuum'), dict(label='steady', init='steady')], **kw)
    compareCases(cases, panels=('snr', 'exponent', 'signal', 'noise'), name='fig1_earlyTime', xscale='log', logy=('noise',))

    # 2. Other initial states of the detector, compared with vacuum and steady (qubit starts, then cavity/entangled starts)
    for name, inits in (('fig2a_qubitStarts', ('vacuum', 'qubit_excited', 'qubit_plus', 'steady')),
                        ('fig2b_cavityStarts', ('vacuum', 'cavity_fock1', 'cavity_coherent', 'jc_plus', 'steady'))):
        cases = runCases(params, [dict(label=f"init = {initName(i)}", init=i) for i in inits], **kw)
        compareCases(cases, panels=('snr', 'signal', 'noise'), name=name, xscale='log', logy=('noise',))

    # 3. Time evolution of populations, coherences, photon number and signal.
    #    With theta_s != 0 the outer qubit itself relaxes (flip-flop with the inner qubit).
    plotTimeEvolution(dict(params, theta_s=0.3), inits=('vacuum', 'steady'), name='fig3_timeEvolution', **kw)

    # 4. Weak -> strong drive
    cases = scanCases(params, 'beta', [0.05, 0.1, 0.3, 1.0], init='steady', **kw)
    compareCases(cases, panels=('snr', 'signal', 'noise', 'photons'), name='fig4_driveStrength')

    # 5. Minimal model, then add loss, dephasing, relaxation and mixing one at a time
    compareLadder(params, init='steady', name='fig5_ladder', **kw)


## Running calculations
if __name__ == '__main__':   # the guard is needed for nJobs > 1 on Windows/macOS
    startTime = time.time()
    print("Starting the calculations...")

    # Switch the studies on/off. Everything below writes its figures to the folder `compareCases`.
    # Ncav (cavity truncation): weak drive needs very few photons, so a small number is fast.
    RUN = dict(
        timescales=False,         # Liouvillian spectrum, bare scales, suggested tMax and dt
        initialStates=False,       # vacuum vs steady-state vs excited-qubit start of the detector
        initialStatesMore=False,   # superposition / mixed / coherent / entangled starts of the detector
        timeEvolution=False,       # P(e/g), coherences, <n>, signal (long times)
        signalNoise=False,        # signal and noise separately vs tau
        driveStrength=False,      # compare weak -> strong drive (any parameter: see scanCases)
        ladder=False,             # minimal model, then add ingredients one at a time
        snrSingle=False,          # SNR(tau) at one point, with the shot-noise reference
        supervisor=True,          # five overview figures for presentations (supervisorFigures)
    )
    weak = dict(params, beta=0.1)     # a weak-drive version of the parameters, for the studies that need it
    NC = 20
    tMax = 50
    tRes = 4000

    if RUN['supervisor']:
        supervisorFigures(params, Ncav=NC, tMax=tMax, tRes=tRes)

    if RUN['timescales']:
        ts = analyzeTimescales(params, Ncav=NC)          # -> ts['suggestedTMax'], ts['suggestedTRes']

    if RUN['initialStates']:
        compareInitialStates(params, inits=('vacuum', 'steady', 'qubit_excited'), tMax=tMax, tRes=tRes, Ncav=NC)
        # same on a log time axis to see the power laws:
        # cases = runCases(weak, [dict(label='vacuum', init='vacuum'), dict(label='steady', init='steady')],
        #                  tMax=10, tRes=400, Ncav=NC)
        # compareCases(cases, panels=('snr', 'exponent'), name='initialStatesLog', xscale='log')

    if RUN['initialStatesMore']:
        # groups of initial states, one figure each (see INIT_GROUPS): 'qubit', 'cavity', 'entangled'
        for group in ('qubit', 'cavity', 'entangled'):
            compareInitialStates(params, inits=group, tMax=tMax, tRes=tRes, Ncav=NC)
        # custom states: any dict, see section 2. Mix names and dicts freely:
        # compareInitialStates(params, inits=['vacuum', 'qubit_plus',
        #                      dict(label='alpha=2 and qubit +', cavity=('coherent', 2.0), qubit=('bloch', np.pi/2, 0.0)),
        #                      dict(label='|0,e>+i|1,g>', ket={(0, 'e'): 1, (1, 'g'): 1j})],
        #                      tMax=tMax, tRes=tRes, Ncav=NC, name='initialStatesCustom')
        # how the superpositions evolve in time (populations, coherences, <n>, signal):
        plotTimeEvolution(params, inits=('vacuum', 'qubit_plus', 'jc_plus'), tMax=tMax, tRes=tRes, Ncav=NC,
                          name='timeEvolutionSuperpositions')

    if RUN['timeEvolution']:
        # long run without the correlators (cheap). Vacuum start vs steady-state start in one figure:
        plotTimeEvolution(params, inits=('vacuum', 'steady'), tMax=tMax, tRes=tRes, Ncav=NC, name='timeEvolution')
        # With theta_s != 0 (flip-flop S) or Gamma_1t > 0 the outer qubit itself evolves, so P_e(t) of the
        # measured system is non-trivial:
        mixed = dict(params, theta_s=0.3, Gamma_1t=0.00)
        plotTimeEvolution(mixed, inits=('vacuum',), tMax=tMax, tRes=tRes, Ncav=NC, name='timeEvolutionOuterDecay')

    if RUN['signalNoise']:
        plotSignalNoise(params, init='steady', tMax=tMax, tRes=tRes, Ncav=NC)

    if RUN['driveStrength']:
        cases = scanCases(params, 'beta', [0.05, 0.1, 0.3, 1.0], init='steady', tMax=tMax, tRes=tRes, Ncav=NC)
        compareCases(cases, panels=('snr', 'signal', 'noise', 'photons'), name='driveStrength')

    if RUN['ladder']:
        compareLadder(params, init='steady', tMax=tMax, tRes=tRes, Ncav=NC)

    if RUN['snrSingle']:
        # SNR(tau) at one point; phi='auto' optimizes the homodyne phase (use phi=0 for a fixed phase)
        calculateSNRPlot(params, sweep=['none'], phi='auto', tMax=tMax, tRes=tRes, init='steady', Ncav=NC)

    # 1D sweep: where is the measurement time shortest as a function of the drive frequency?
    #calculateSNRPlot(params, sweep=['omegad', -50, 50, 101], tMax=tMax, tRes=tRes, nJobs=4)

    # 2D sweep: any key of `params` can be swept, e.g. the light-matter coupling and the qubit-qubit coupling
    #calculateSNRPlot(params, sweep=['g', 0.5, 10, 20], sweep2=['gd', 8, 15, 20], tMax=tMax, tRes=tRes, nJobs=4)
    # logarithmic spacing: sweep=['beta', 0.1, 10, 30, 'log']

    # Check against the (slow) QuTiP implementation on a small grid:
    #compareWithQutip(params, phi=1.57, tMax=20, tRes=100)

    # Steady-state plots (QuTiP-free; the outer qubit is frozen in |g> or |e>):
    # density = calculateSteadyState(params, sweep=['omegad', -10, 10, 250])
    # calculateMeasurementRate(density, params)
    # calculateReflectionCompare(density, params)

    minutes, seconds = divmod(time.time() - startTime, 60)
    print("Finished.")
    print(f"Time taken: {int(minutes)} m {int(seconds)} s")
    if SHOW_FIGURES:
        plt.show()      # shows all figures made in this run (close the windows to end the script)