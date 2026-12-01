# Version 4: adds the initial state of the detector (init), reduced dynamics, signal/noise outputs, a timescale
# analysis and a parameter ladder on top of version 3; see runCase / compareCases and the switches at the bottom.
import numpy as np
import qutip as qt
import scipy.linalg as la
import scipy.sparse as sparse
from scipy.sparse.linalg import expm_multiply, spsolve
from scipy.special import gammaln
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
import time
import warnings
from types import SimpleNamespace
from tqdm import tqdm

#  Matplotlib setup
USE_LATEX = True   # set to False if you do not have a LaTeX installation (otherwise saving figures fails)
SHOW_FIGURES = True   # True: figures are also shown in windows (all at once, at the end of the run); they are always saved
plt.rc('font', **{'family': 'serif', 'serif': ['Computer Modern'], 'size': '18'})
plt.rc('text.latex', preamble=r'\usepackage{amssymb,amsmath,amsfonts,amsthm}')
plt.rcParams['text.usetex'] = USE_LATEX


def _finish(fig):
    """Called after a figure has been saved: keep it open for plt.show() if SHOW_FIGURES, else free it."""
    if not SHOW_FIGURES:
        plt.close(fig)


## QuTiP operators (these do not depend on the physical parameters)
N = 22 # size of cavity Hilbert space (was 20).
# The Liouvillian has dimension (4N)^2 x (4N)^2. With method='eig' it is diagonalized once per parameter point, which
# costs ~(4N)^6 in time and ~(4N)^4 in memory (N=12: seconds, N=16: ~2 min, N=20: many minutes and a few GB).
# The default method='sparse' avoids this and is much less sensitive to N. In both cases use the smallest N that the
# photon number allows: calculateSNR() and the sweeps warn if the top Fock level gets populated (> 1e-4).

# Cavity
a = qt.tensor(qt.destroy(N), qt.qeye(2), qt.qeye(2))
ad = a.dag()

# Inner qubit
sm = qt.tensor(qt.qeye(N), qt.sigmam(), qt.qeye(2))
sp = sm.dag()
sz = qt.tensor(qt.qeye(N), qt.sigmaz(), qt.qeye(2))

# Outer qubit
tm = qt.tensor(qt.qeye(N), qt.qeye(2), qt.sigmam())
tp = tm.dag()
tz = qt.tensor(qt.qeye(N), qt.qeye(2), qt.sigmaz())


# Reduced operators (cavity x inner qubit only), used when the outer qubit is frozen in tz = +-1
aRed = qt.tensor(qt.destroy(N), qt.qeye(2))
smRed = qt.tensor(qt.qeye(N), qt.sigmam())
szRed = qt.tensor(qt.qeye(N), qt.sigmaz())


# Operator sets for an arbitrary cavity truncation Ncav. The module-level operators above use N. The version-4 tools take
# `Ncav`, so that weak-drive studies can use a small Fock space (e.g. Ncav = 5-8: fast) while N stays large for the old code.
def makeOperators(Ncav):
    Ncav = int(Ncav)
    o = SimpleNamespace(N=Ncav)
    o.a = qt.tensor(qt.destroy(Ncav), qt.qeye(2), qt.qeye(2))
    o.ad = o.a.dag()
    o.sm = qt.tensor(qt.qeye(Ncav), qt.sigmam(), qt.qeye(2))
    o.sp = o.sm.dag()
    o.sz = qt.tensor(qt.qeye(Ncav), qt.sigmaz(), qt.qeye(2))
    o.tm = qt.tensor(qt.qeye(Ncav), qt.qeye(2), qt.sigmam())
    o.tp = o.tm.dag()
    o.tz = qt.tensor(qt.qeye(Ncav), qt.qeye(2), qt.sigmaz())
    o.aRed = qt.tensor(qt.destroy(Ncav), qt.qeye(2))
    o.smRed = qt.tensor(qt.qeye(Ncav), qt.sigmam())
    o.szRed = qt.tensor(qt.qeye(Ncav), qt.sigmaz())
    return o


_OPS_CACHE = {N: SimpleNamespace(N=N, a=a, ad=ad, sm=sm, sp=sp, sz=sz, tm=tm, tp=tp, tz=tz,
                                 aRed=aRed, smRed=smRed, szRed=szRed)}


def getOperators(Ncav=None):
    """Operator set for cavity truncation Ncav (default: the global N). Cached."""
    Ncav = N if Ncav is None else int(Ncav)
    if Ncav not in _OPS_CACHE:
        _OPS_CACHE[Ncav] = makeOperators(Ncav)
    return _OPS_CACHE[Ncav]


##### Helper functions

def withDerived(params):
    """
    Returns a copy of the parameter dictionary with the derived quantities
    (C, S, Gamma_2s, Gamma_2t) recomputed from the base parameters.
    Called at the start of every public function, so the derived values are
    never out of date, even if you edit params after creating it.
    """
    p = dict(params)
    p['C'] = np.cos(2 * p['theta_q']) * np.cos(2 * p['theta_s'])
    p['S'] = np.sin(2 * p['theta_q']) * np.sin(2 * p['theta_s'])
    p['Gamma_2s'] = p['Gamma_1s'] / 2 + p['Gamma_phis']
    p['Gamma_2t'] = p['Gamma_1t'] / 2 + p['Gamma_phit']
    return p


def makeCollapseOps(params, ops=None):
    """
    Builds the list of dissipators (collapse operators) from the parameter dictionary.
    `ops` is an operator set from getOperators (default: the global N).
    """
    o = getOperators() if ops is None else ops
    return [
        np.sqrt(params['kappa']) * o.a,
        np.sqrt(params['Gamma_1s']) * o.sm,
        np.sqrt(params['Gamma_1t']) * o.tm,
        np.sqrt(params['Gamma_phis'] / 2) * o.sz,
        np.sqrt(params['Gamma_phit'] / 2) * o.tz,
    ]


def fullHamiltonian(p, ops=None):
    """Hamiltonian (rotating frame of omega_d) for the parameters p on the operator set `ops`."""
    o = getOperators() if ops is None else ops
    Delta_r, Delta_q, Delta_s = getDetunings(p, 'none', None)
    return Hamiltonian(Delta_r, Delta_q, Delta_s, p, a=o.a, ad=o.ad, sm=o.sm, sp=o.sp, sz=o.sz,
                       tm=o.tm, tp=o.tp, tz=o.tz)


def getDetunings(params, sweepName, value):
    """
    Returns (Delta_r, Delta_q, Delta_s) for the given parameters. If sweepName is
    'omegad' or 'omegaq', `value` replaces omega_d or omega_q respectively.
    For any other sweepName (e.g. 'none') `value` is ignored.
    """
    omega_d = params['omega_d']
    omega_q = params['omega_q']
    if sweepName == 'omegad':
        omega_d = value
    elif sweepName == 'omegaq':
        omega_q = value
    return (params['omega_r'] - omega_d,
            omega_q - omega_d,
            params['omega_s'] - omega_d)


##### Functions

# Hamiltonian
def Hamiltonian(Delta_r, Delta_q, Delta_s, params,
                a=a, ad=ad,
                sm=sm, sp=sp, sz=sz,
                tm=tm, tp=tp, tz=tz):
    """
    Calculates the Hamiltonian in the rotating frame of the drive frequency omega_d.

    Parameters:
        Delta_r (float):
            Detuning of the cavity from the drive frequency, Delta_r = omega_r - omega_d
        Delta_q (float):
            Detuning of the inner qubit from the drive frequency, Delta_q = omega_q - omega_d
        Delta_s (float):
            Detuning of the outer qubit from the drive frequency, Delta_s = omega_s - omega_d
        params (dict):
            Parameter dictionary. Uses g, gd, kappac, beta, theta_q, theta_s.
        a, ad, sm, sp, sz, tm, tp, tz:
            Operators. Pass tz=-1 or tz=1 to freeze the outer qubit in the ground/excited state.

    Returns:
        Hamiltonian (qutip.Qobj):
            The Hamiltonian in the rotating frame of the drive frequency omega_d.
    """
    p = withDerived(params)
    g = p['g']
    gd = p['gd']
    kappac = p['kappac']
    beta = p['beta']
    C = p['C']
    S = p['S']

    H_det = Delta_r * ad * a + Delta_q / 2 * sz + g * (ad * sm + a * sp)
    H_sys = Delta_s / 2 * tz
    H_int = gd * (C * tz * sz + S * (tp * sm + tm * sp))
    H_drive = 1j * np.sqrt(kappac) * beta * (a - ad)
    return H_det + H_sys + H_int + H_drive


# Sweep names -> the key in the parameter dictionary they change. Any other key of `params`
# (beta, g, gd, kappac, theta_q, ...) can also be swept by using its own name.
SWEEP_ALIASES = {"omegad": "omega_d", "omegaq": "omega_q"}


def writeParameters(filename, sweep, params, sweep2=None):
    """
    Saves the parameters used in a text file for later reference. The main use is in other functions that generate plots.

    Parameters:
        filename (Path):
            The path to the file where the parameters will be saved.
        sweep (list):
            A list containing the sweep parameter and its range. The first element is a string indicating which parameter is being swept. Second and third elements are the minimum and maximum values of the sweep.
        params (dict):
            Dictionary of the fixed parameters. Entries for the swept parameter are replaced by the sweep range.
        sweep2 (list or None):
            Optional second sweep (same format as `sweep`) for two-dimensional sweeps.
    """
    p = withDerived(params)

    # Map sweep names to the parameter they replace
    sweptKey = SWEEP_ALIASES.get(sweep[0], sweep[0])
    sweptKey2 = None if sweep2 is None else SWEEP_ALIASES.get(sweep2[0], sweep2[0])

    # Order in which parameters are written to the file
    PARAM_ORDER = [
        "omega_d", "omega_q", "omega_r", "omega_s", "beta", "g", "gd",
        "theta_q", "theta_s", "C", "S", "kappac", "kappa",
        "Gamma_1s", "Gamma_phis", "Gamma_2s",
        "Gamma_1t", "Gamma_phit", "Gamma_2t",
    ]

    with open(filename, 'w') as f:
        for key in PARAM_ORDER:
            if key == sweptKey:
                f.write(f"{key} = [{sweep[1]}, {sweep[2]}]\n")
            elif key == sweptKey2:
                f.write(f"{key} = [{sweep2[1]}, {sweep2[2]}]\n")
            else:
                f.write(f"{key} = {p[key]}\n")


def calculateSteadyState(params, sweep=['omegad', -5, 5, 250]):
    """
    Calculates the steady state density matrices when considering the outer qubit frozen in either the ground state, tz=-1, or the excited state, tz=1.

    Parameters:
        params (dict):
            Parameter dictionary.
        sweep (list):
            List of the sweep parameters. The first element is a string of what variable is being swept ('omegad' or 'omegaq').
            The second and third are the minimum and maximum values of the sweep, and the fourth element is the resolution.

    Returns:
        density_Ground (list[qutip.Qobj]):
            The steady state density matrices when the outer qubit is frozen in the ground state.
        density_Excited (list[qutip.Qobj]):
            The steady state density matrices when the outer qubit is frozen in the excited state.
        sweepInfo (list):
            A list containing information on the sweep. The first element is a string of the variable being swept. The second element is a numpy array with all the values.
    """
    p = withDerived(params)

    if sweep[0] not in ('omegad', 'omegaq'):
        raise ValueError(f"Unknown sweep type: {sweep[0]}")

    # The outer qubit is frozen, so it is removed from the Hilbert space (cavity x inner qubit only). Its tz becomes the
    # number +-1, and the flip-flop term S (tp sm + tm sp) is dropped (it would unfreeze the qubit). Its dissipators
    # (Gamma_1t, Gamma_phit) are dropped too. Keeping the outer qubit in the space would make the steady state
    # non-unique (its populations are conserved when Gamma_1t = 0) and, for Gamma_1t > 0, would relax it to the ground state.
    c_ops = [np.sqrt(p['kappa']) * aRed,
             np.sqrt(p['Gamma_1s']) * smRed,
             np.sqrt(p['Gamma_phis'] / 2) * szRed]

    values = np.linspace(sweep[1], sweep[2], int(sweep[3]))
    sweepInfo = [sweep[0], values]

    density_Ground = []
    density_Excited = []

    for value in values:
        Delta_r, Delta_q, Delta_s = getDetunings(p, sweep[0], value)
        frozen = dict(a=aRed, ad=aRed.dag(), sm=smRed, sp=smRed.dag(), sz=szRed, tm=0, tp=0)

        H_ground = Hamiltonian(Delta_r, Delta_q, Delta_s, p, tz=-1, **frozen)
        H_excited = Hamiltonian(Delta_r, Delta_q, Delta_s, p, tz=1, **frozen)

        density_Ground.append(qt.steadystate(H_ground, c_ops))
        density_Excited.append(qt.steadystate(H_excited, c_ops))

    return density_Ground, density_Excited, sweepInfo


def MEsolve(params, rho0='ground', sweep=['none'], tMax=25, tRes=100,
            e_ops=[a, tz, sz, ad * a]):
    """
    Calculating the full time solution of the density matrix with varying initial conditions.

    Parameters:
        params (dict):
            Parameter dictionary.
        rho0 (string):
            Either 'ground' or 'excited', determines the initial state of the system.
        sweep (list):
            Information on the sweep conditions. The first element determines the type of sweep, if 'none' only the time evolution will be calculated once.
            If the first element is not 'none', the second, third and fourth element will be the minimal value, maximum value and the number of values.
        tMax (float):
            The maximum time the density matrix is calculated with.
        tRes (int):
            The number of timesteps.
        e_ops (list):
            List of the operators that will have their expectation values calculated.

    Returns:
        densityList (list[Qobj]):
            A list of density matrices. If sweep mode is 'none' returns 1D list. If sweep is something else, it will return
            a 2D list with rows being the sweeping parameter, and columns being time.
        expectList (list):
            Expectation values of the chosen operators. For a sweep, each entry has shape (number of sweep values, number of time steps).
        sweepInfo (list):
            Contains information about the sweep. The first element is a string of the sweep mode. The second element is an array
            of the sweep, and the third element is an array of the time sweep.
    """
    p = withDerived(params)
    c_ops = makeCollapseOps(p)

    if rho0 == 'ground':
        initKetState = qt.tensor(qt.basis(N, 0), qt.basis(2, 1), qt.basis(2, 1))  # outer qubit in |1> (ground) eigval -1
    elif rho0 == 'excited':
        initKetState = qt.tensor(qt.basis(N, 0), qt.basis(2, 1), qt.basis(2, 0))  # outer qubit in |0> (excited) eigval 1
    else:
        raise ValueError(f"rho0 must be 'ground' or 'excited', got {rho0}")

    initRhoState = qt.ket2dm(initKetState)

    tList = np.linspace(0, tMax, tRes)

    if sweep[0] == 'none':
        sweepInfo = [sweep[0], np.nan, tList]

        Delta_r, Delta_q, Delta_s = getDetunings(p, 'none', None)
        H = Hamiltonian(Delta_r, Delta_q, Delta_s, p)

        result = qt.mesolve(H, initRhoState, tlist=tList, c_ops=c_ops, e_ops=e_ops)
        densityList = result.states
        expectList = result.expect

    elif sweep[0] in ('omegad', 'omegaq'):
        values = np.linspace(sweep[1], sweep[2], int(sweep[3]))
        sweepInfo = [sweep[0], values, tList]

        densityList = []
        expectList = [[] for _ in range(len(e_ops))]

        for value in values:
            Delta_r, Delta_q, Delta_s = getDetunings(p, sweep[0], value)
            H = Hamiltonian(Delta_r, Delta_q, Delta_s, p)

            result = qt.mesolve(H, initRhoState, tlist=tList, c_ops=c_ops, e_ops=e_ops)
            densityList.append(result.states)
            for i in range(len(e_ops)):
                expectList[i].append(result.expect[i])

        expectList = [np.array(x) for x in expectList]

    else:
        raise ValueError(f"Unknown sweep type: {sweep[0]}")

    return densityList, expectList, sweepInfo


def calculateReflectionCompare(density, params):
    """
    Calculates the reflection coefficient using an analytical, but simplified model, and using a density matrix calculated using
    QuTiP and comparing the results by plotting.

    Parameters:
        density (tuple):
            The output of calculateSteadyState: steady state density matrices with the outer qubit frozen in the ground state,
            with it frozen in the excited state, and the sweep information.
        params (dict):
            Parameter dictionary.
    """
    p = withDerived(params)
    beta = p['beta']
    kappac = p['kappac']
    kappa = p['kappa']
    g = p['g']
    gd = p['gd']
    C = p['C']
    S = p['S']
    Gamma_2s = p['Gamma_2s']   # transverse decay rate of the inner qubit = Gamma_1s/2 + Gamma_phis

    density_Ground = density[0]
    density_Excited = density[1]
    sweepInfo = density[2]

    alpha_ground = np.array([qt.expect(aRed, rho) for rho in density_Ground])
    alpha_excited = np.array([qt.expect(aRed, rho) for rho in density_Excited])

    r_groundValues = (beta + np.sqrt(kappac) * alpha_ground) / beta
    r_excitedValues = (beta + np.sqrt(kappac) * alpha_excited) / beta

    r_groundAnalyticalValues = []
    r_excitedAnalyticalValues = []

    for value in sweepInfo[1]:
        Delta_r, Delta_q, _ = getDetunings(p, sweepInfo[0], value)
        r_groundAnalyticalValues.append(1 - kappac / (kappa / 2 + 1j * Delta_r + g**2 / (Gamma_2s + 1j * (Delta_q - 2 * gd * C))))
        r_excitedAnalyticalValues.append(1 - kappac / (kappa / 2 + 1j * Delta_r + g**2 / (Gamma_2s + 1j * (Delta_q + 2 * gd * C))))

    X = p['omega_r'] - sweepInfo[1]
    if sweepInfo[0] == 'omegad':
        Xlabel = r'$\Delta_r = \omega_r - \omega_d$'
    else:
        Xlabel = r'$\omega_r - \omega_q$'

    output_dir = Path("calculateReflectionCompare")
    output_dir.mkdir(parents=True, exist_ok=True)

    writeParameters(output_dir / "parameters.txt",
                    [sweepInfo[0], np.min(sweepInfo[1]), np.max(sweepInfo[1])], p)

    cases = [
        (r_groundValues, r_groundAnalyticalValues, -1, "tauGround.pdf"),
        (r_excitedValues, r_excitedAnalyticalValues, 1, "tauExcited.pdf"),
    ]

    for rQutip, rAnalytical, tauz, fileName in cases:
        fig, ax1 = plt.subplots(1, 1)

        ax1.plot(X, np.abs(rQutip), color='blue', label='QuTiP')
        ax1.plot(X, np.abs(rAnalytical), color='red', label='Analytical')
        ax1.set_xlabel(Xlabel)
        ax1.set_ylabel(r'$|r|$')
        ax1.set_ylim(-0.05, 1.05)

        ax1.set_title(rf'$\Gamma_1^\tau = {p["Gamma_1t"]}, S \approx {round(S, 2)}, C \approx {round(C, 2)}, \tau_z = {tauz}$')

        ax1.legend()

        fig.tight_layout()
        fig.savefig(output_dir / fileName)
        _finish(fig)


def calculateMeasurementRate(density, params):
    """
    Calculates and plots the measurement rate Gamma_m from the steady states with the outer qubit frozen in the ground and excited state.

    Parameters:
        density (tuple):
            The output of calculateSteadyState.
        params (dict):
            Parameter dictionary.
    """
    p = withDerived(params)

    density_Ground = density[0]
    density_Excited = density[1]
    sweepInfo = density[2]

    alpha_groundValues = np.array([qt.expect(aRed, rho) for rho in density_Ground])
    alpha_excitedValues = np.array([qt.expect(aRed, rho) for rho in density_Excited])

    Gamma_m = p['kappa'] / 2 * np.abs(alpha_groundValues - alpha_excitedValues)**2

    output_dir = Path("calculateMeasurementRate")
    output_dir.mkdir(parents=True, exist_ok=True)

    writeParameters(output_dir / "parameters.txt",
                    [sweepInfo[0], np.min(sweepInfo[1]), np.max(sweepInfo[1])], p)

    X = p['omega_r'] - sweepInfo[1]
    if sweepInfo[0] == 'omegad':
        Xlabel = r'$\Delta_r = \omega_r - \omega_d$'
    else:
        Xlabel = r'$\omega_r - \omega_q$'

    fig, ax1 = plt.subplots(1, 1)

    ax1.plot(X, Gamma_m, color='blue')
    ax1.set_xlabel(Xlabel)
    ax1.set_ylabel(r'$\Gamma_m$')

    fig.tight_layout()
    fig.savefig(output_dir / "Gamma_m.pdf")
    _finish(fig)


def calculateFullPlot(params, rho0='ground', sweep=['none', np.nan, np.nan, np.nan], tMax=25, tRes=100,
                      e_ops=[a, tz, sz, ad * a]):
    """
    Solves the master equation and plots |r|, <tau_z>, <sigma_z> and <a^dagger a>, either as a function of time
    (sweep = ['none']) or as colour plots of time against the swept parameter.

    Parameters:
        params (dict):
            Parameter dictionary.
        rho0 (string):
            Either 'ground' or 'excited', determines the initial state of the outer qubit.
        sweep (list):
            ['none'], or ['omegad' / 'omegaq', minimum, maximum, number of values].
        tMax (float):
            The maximum time.
        tRes (int):
            The number of timesteps.
        e_ops (list):
            Operators for the expectation values. The panels assume the order [a, tz, sz, ad*a].
    """
    p = withDerived(params)
    kappac = p['kappac']
    beta = p['beta']

    densityList, expectList, sweepInfo = MEsolve(p, rho0=rho0, sweep=sweep, tMax=tMax, tRes=tRes, e_ops=e_ops)

    aList = expectList[0]
    rList = 1 + np.sqrt(kappac) * aList / beta
    tList = sweepInfo[2]

    output_dir = Path("calculateFullPlot")
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2)
    ax00: Axes = axes[0, 0]
    ax01: Axes = axes[0, 1]
    ax10: Axes = axes[1, 0]
    ax11: Axes = axes[1, 1]

    panels = [
        (ax00, np.abs(rList), r"$|r|$"),
        (ax01, np.real(expectList[1]), r"$\langle \tau_z \rangle$"),
        (ax10, np.real(expectList[2]), r"$\langle \sigma_z \rangle$"),
        (ax11, np.real(expectList[3]), r"$\langle a^\dagger a \rangle$"),
    ]

    if sweepInfo[0] == 'none':
        fig.set_size_inches(10, 10)

        for ax, data, label in panels:
            ax.plot(tList, data, color='blue')
            ax.set_xlabel(r'Time')
            ax.set_ylabel(label)

        figFileName = rho0 + "TimeEvolve.pdf"
        parameterFileName = rho0 + "NoneParameters.txt"

    else:
        fig.set_size_inches(15, 10)

        Y = p['omega_r'] - sweepInfo[1]
        if sweepInfo[0] == 'omegad':
            yLabel = r"$\Delta_r$"
            fileTag = "Omegad"
        else:
            yLabel = r"$\omega_r - \omega_q$"
            fileTag = "Omegaq"

        for ax, data, label in panels:
            # data must have shape (len(Y), len(tList))
            mesh = ax.pcolormesh(tList, Y, data, cmap="viridis", shading="auto", rasterized=True)
            cbar = fig.colorbar(mesh, ax=ax, label=label)
            cbar.solids.set_rasterized(True)
            ax.set_xlabel("Time")
            ax.set_ylabel(yLabel)

        figFileName = rho0 + fileTag + "SweepTimeEvolve.pdf"
        parameterFileName = rho0 + fileTag + "Parameters.txt"

    fig.tight_layout()
    fig.savefig(output_dir / figFileName, dpi=300)  # dpi sets the resolution of the rasterized meshes
    _finish(fig)

    writeParameters(output_dir / parameterFileName,
                    [sweepInfo[0], np.min(sweepInfo[1]), np.max(sweepInfo[1])], p)

def expectationM(tau, expectA, phi, params):
    sqrt_kappac = np.sqrt(params['kappac'])

    aVals = np.asarray(expectA[0])
    tVals = np.asarray(expectA[1])

    # bounds check
    if np.any(tau < tVals[0]) or np.any(tau > tVals[-1]):
        raise ValueError(
            f"tau must lie within the simulated time range "
            f"[{tVals[0]}, {tVals[-1]}], but got values from "
            f"{tau.min()} to {tau.max()}"
        )

    # integrand on the full grid
    X = 2 * np.real(np.exp(-1j * phi) * aVals)

    # cumulative trapezoid integral: C[i] = integral from tVals[0] to tVals[i]
    C = np.concatenate(([0.0], np.cumsum(0.5 * (X[1:] + X[:-1]) * np.diff(tVals))))

    # index of the last grid point at or before each tau
    i = np.searchsorted(tVals, tau, side='right') - 1

    # add the partial interval from tVals[i] to tau (X linearly interpolated)
    Xtau = np.interp(tau, tVals, X)
    result = C[i] + 0.5 * (X[i] + Xtau) * (tau - tVals[i])

    return sqrt_kappac * result

##############################################################################
## Quantum regression by diagonalizing the Liouvillian (replaces qt.correlation_2op_2t)
##############################################################################
#
# Conventions (notes, Secs. 5-6): the measured quadrature is X_out = X_in + sqrt(kappac) X_phi, with
# X_phi = e^{-i phi} a + e^{+i phi} a^dagger, and for t > t' (Eq. 14-16)
#
#   C_phi(t,t') = < :X_phi(t) X_phi(t'): >_T  -  <X_phi(t)> <X_phi(t')>
#               = 2 Re[ e^{-2 i phi} Caa(t,t') ] + 2 Re[ Cada(t,t') ]
#
# with the connected, normally- and time-ordered correlators
#
#   Caa(t,t')  = <a(t) a(t')>          - <a(t)>      <a(t')>
#   Cada(t,t') = <a^dagger(t) a(t')>   - <a^dagger(t)> <a(t')>        (t > t')
#
# Both are *independent of phi*. They are computed once per parameter point (and per initial state), and
# phi then only enters through the trivial prefactors above, so a whole scan over phi is essentially free.
#
# The quantum regression theorem (Eq. 17) is   <A(t'+s) B(t')> = Tr[ A e^{L s} ( B rho(t') ) ].
# Write L = V diag(lam) V^-1. Then everything is a sum of exponentials:
#
#   rho(t)           = V exp(lam t) c ,                     c = V^-1 vec(rho0)
#   <O>(t)           = w_O . ( exp(lam t) * c ) ,           w_O = vec(O^T)^T V
#   Tr[A e^{L s}(B rho(t_i))] = sum_m w_A[m] exp(lam_m s) [V^-1 vec(B rho(t_i))]_m
#
# so the full two-time table over (t_i, s_k) is a single (n x K)(K x n) matrix product (K = dim^2).
# The only expensive step is the diagonalization of L, which is done once per parameter point and is shared
# by both initial states of the outer qubit.


# ---- Initial states of the detector (cavity + inner qubit); the outer qubit always starts in |g> or |e> --------------
# A preset is a dict with either
#     cavity: ('fock', n) | ('coherent', alpha) | ('thermal', nbar) | ('superposition', {n: amplitude})
#     qubit:  'g' | 'e' | 'mixed' | ('bloch', theta, phi)        |psi> = cos(theta/2)|e> + exp(i phi) sin(theta/2)|g>
#                                                                (theta = 0: |e>, theta = pi: |g>, theta = pi/2: equator)
# (a product state), or a joint, possibly entangled, pure state
#     ket:    {(n, 's'): amplitude}   n = Fock number, s = 'g' or 'e'  (amplitudes are normalized automatically)
# Any such dict can be passed directly as `init` (add 'label' for the legends). Two more states depend on the outer-qubit
# state and are handled separately: 'steady' and 'coherent_steady'.
INIT_PRESETS = {
    'vacuum':               dict(cavity=('fock', 0), qubit='g',
                                 doc='empty cavity, inner qubit in |g>'),
    'qubit_excited':        dict(cavity=('fock', 0), qubit='e',
                                 doc='empty cavity, inner qubit in |e>'),
    'qubit_plus':           dict(cavity=('fock', 0), qubit=('bloch', np.pi / 2, 0.0),
                                 doc='empty cavity, inner qubit in (|e>+|g>)/sqrt2 (sigma_x = +1)'),
    'qubit_plus_i':         dict(cavity=('fock', 0), qubit=('bloch', np.pi / 2, np.pi / 2),
                                 doc='empty cavity, inner qubit in (|e>+i|g>)/sqrt2 (sigma_y = +1)'),
    'qubit_mixed':          dict(cavity=('fock', 0), qubit='mixed',
                                 doc='empty cavity, inner qubit maximally mixed (no coherence)'),
    'cavity_fock1':         dict(cavity=('fock', 1), qubit='g',
                                 doc='one photon in the cavity, inner qubit in |g>'),
    'cavity_superposition': dict(cavity=('superposition', {0: 1.0, 1: 1.0}), qubit='g',
                                 doc='cavity in (|0>+|1>)/sqrt2, inner qubit in |g>'),
    'cavity_coherent':      dict(cavity=('coherent', 1.0), qubit='g',
                                 doc='cavity in the coherent state |alpha = 1>, inner qubit in |g>'),
    'cavity_thermal':       dict(cavity=('thermal', 0.5), qubit='g',
                                 doc='cavity in a thermal state with nbar = 0.5, inner qubit in |g>'),
    'jc_plus':              dict(ket={(0, 'e'): 1.0, (1, 'g'): 1.0},
                                 doc='entangled (|0,e>+|1,g>)/sqrt2: one excitation shared by qubit and cavity'),
    'jc_minus':             dict(ket={(0, 'e'): 1.0, (1, 'g'): -1.0},
                                 doc='entangled (|0,e>-|1,g>)/sqrt2'),
}
INIT_SPECIAL = {
    'steady':          "steady state of the detector for that outer-qubit state (see detectorSteadyState)",
    'coherent_steady': "cavity in the coherent state with the steady-state amplitude <a> of that outer-qubit state, "
                       "inner qubit in |g> (the cavity is 'pre-filled', the qubit is not)",
}
INIT_STATES = tuple(INIT_PRESETS) + tuple(INIT_SPECIAL)
# Named groups for compareInitialStates(params, inits='qubit'), ...
INIT_GROUPS = {
    'basic':     ('vacuum', 'steady', 'qubit_excited'),
    'qubit':     ('vacuum', 'qubit_excited', 'qubit_plus', 'qubit_plus_i', 'qubit_mixed', 'steady'),
    'cavity':    ('vacuum', 'cavity_fock1', 'cavity_superposition', 'cavity_coherent', 'cavity_thermal',
                  'coherent_steady', 'steady'),
    'entangled': ('vacuum', 'jc_plus', 'jc_minus', 'steady'),
}


def _initLabel(init):
    """Legend text of an initial-state specification (a name or a dict)."""
    return str(init.get('label', 'custom')) if isinstance(init, dict) else str(init)


def _cavityDensity(spec, Nc):
    """Density matrix (Nc x Nc) of a cavity state spec, see INIT_PRESETS."""
    kind = spec[0]
    n = np.arange(Nc)
    if kind in ('fock', 'coherent', 'superposition'):
        psi = np.zeros(Nc, dtype=complex)
        if kind == 'fock':
            if spec[1] >= Nc:
                raise ValueError(f"Fock state {spec[1]} does not fit in Ncav = {Nc}")
            psi[spec[1]] = 1.0
        elif kind == 'coherent':
            alpha = complex(spec[1])
            if alpha == 0:
                psi[0] = 1.0
            else:       # amplitudes alpha^n / sqrt(n!) written with logs, so that large truncations do not overflow
                psi = np.exp(n * np.log(abs(alpha)) - 0.5 * gammaln(n + 1) + 1j * n * np.angle(alpha))
        else:
            for k, amp in spec[1].items():
                if k >= Nc:
                    raise ValueError(f"Fock state {k} does not fit in Ncav = {Nc}")
                psi[k] = amp
        psi = psi / np.linalg.norm(psi)
        rho = np.outer(psi, psi.conj())
    elif kind == 'thermal':
        w = (spec[1] / (1.0 + spec[1])) ** n
        rho = np.diag(w / w.sum()).astype(complex)
    else:
        raise ValueError(f"unknown cavity state {spec}; use ('fock', n), ('coherent', alpha), ('thermal', nbar) "
                         f"or ('superposition', {{n: amplitude}})")
    if rho[-1, -1].real > 1e-6:
        warnings.warn(f"The initial cavity state has population {rho[-1, -1].real:.1e} in the top Fock level "
                      f"(Ncav = {Nc}): it is truncated, increase Ncav.")
    return rho


def _qubitDensity(spec):
    """Density matrix (2 x 2, basis |e>, |g>) of an inner-qubit state spec, see INIT_PRESETS."""
    if isinstance(spec, str):
        if spec == 'g':
            psi = np.array([0, 1], dtype=complex)
        elif spec == 'e':
            psi = np.array([1, 0], dtype=complex)
        elif spec == 'mixed':
            return np.eye(2, dtype=complex) / 2
        else:
            raise ValueError(f"unknown qubit state '{spec}'; use 'g', 'e', 'mixed' or ('bloch', theta, phi)")
    elif spec[0] == 'bloch':
        psi = np.array([np.cos(spec[1] / 2), np.exp(1j * spec[2]) * np.sin(spec[1] / 2)], dtype=complex)
    else:
        raise ValueError(f"unknown qubit state {spec}")
    return np.outer(psi, psi.conj())


def _specDensity(spec, Nc):
    """Detector density matrix (2Nc x 2Nc, order cavity x inner qubit) from a preset-style dict."""
    if 'ket' in spec:
        psi = np.zeros(2 * Nc, dtype=complex)
        for (k, s), amp in spec['ket'].items():
            if k >= Nc or s not in ('g', 'e'):
                raise ValueError(f"bad component {(k, s)} of the joint state (need n < Ncav = {Nc} and s = 'g' or 'e')")
            psi[2 * k + (0 if s == 'e' else 1)] = amp           # basis index 0 = |e>, 1 = |g>
        psi = psi / np.linalg.norm(psi)
        return np.outer(psi, psi.conj())
    if 'cavity' in spec and 'qubit' in spec:
        return np.kron(_cavityDensity(spec['cavity'], Nc), _qubitDensity(spec['qubit']))
    raise ValueError("an initial-state dict needs either 'ket' or both 'cavity' and 'qubit'")


def detectorStates(p, init, ops):
    """[detector state for outer qubit |g>, for outer qubit |e>] (ndarrays, cavity x inner qubit); see initialStates."""
    Nc = ops.N
    if isinstance(init, dict):
        det = _specDensity(init, Nc)
        return [det, det]
    if init == 'steady':
        return [detectorSteadyState(p, -1, ops), detectorSteadyState(p, +1, ops)]
    if init == 'coherent_steady':
        dets = []
        for tzValue in (-1, +1):
            rho_ss = detectorSteadyState(p, tzValue, ops)
            alpha = np.trace(ops.aRed.full() @ rho_ss)
            dets.append(_specDensity(dict(cavity=('coherent', alpha), qubit='g'), Nc))
        return dets
    if init in INIT_PRESETS:
        det = _specDensity(INIT_PRESETS[init], Nc)
        return [det, det]
    raise ValueError(f"init must be one of {INIT_STATES} or a dict (see INIT_PRESETS), got {init}")




def initialDensityMatrix(rho0, Ncav=None):
    """
    Outer qubit (S) in |j>, inner qubit (D) in its ground state, empty cavity: |j><j|_S x |g><g|_D x |0><0|_cav.
    rho0 is 'ground' (tz = -1) or 'excited' (tz = +1).
    """
    Nc = N if Ncav is None else int(Ncav)
    if rho0 == 'ground':
        ket = qt.tensor(qt.basis(Nc, 0), qt.basis(2, 1), qt.basis(2, 1))  # outer qubit in |1> (ground) eigval -1
    elif rho0 == 'excited':
        ket = qt.tensor(qt.basis(Nc, 0), qt.basis(2, 1), qt.basis(2, 0))  # outer qubit in |0> (excited) eigval 1
    else:
        raise ValueError(f"rho0 must be 'ground' or 'excited', got {rho0}")
    return qt.ket2dm(ket)


def detectorSteadyState(p, tzValue, ops):
    """
    Steady state (ndarray, cavity x inner qubit) of the detector while the outer qubit is frozen in tz = tzValue (+-1).
    The outer qubit only enters through the shift 2*gd*C*tz of the inner qubit frequency; the flip-flop term S and the
    outer-qubit dissipators are dropped (they would unfreeze it). For S != 0 or Gamma_1t != 0 this state is therefore
    only approximately stationary under the full dynamics. Solved as L rho = 0 with one row replaced by Tr rho = 1.
    """
    Delta_r, Delta_q, Delta_s = getDetunings(p, 'none', None)
    frozen = dict(a=ops.aRed, ad=ops.aRed.dag(), sm=ops.smRed, sp=ops.smRed.dag(), sz=ops.szRed, tm=0, tp=0)
    H = Hamiltonian(Delta_r, Delta_q, Delta_s, p, tz=tzValue, **frozen)
    c_ops = [np.sqrt(p['kappa']) * ops.aRed,
             np.sqrt(p['Gamma_1s']) * ops.smRed,
             np.sqrt(p['Gamma_phis'] / 2) * ops.szRed]
    L = buildLiouvillian(H, c_ops)
    d = H.shape[0]
    A = L.tolil()
    A[0, :] = np.eye(d, dtype=complex).reshape(-1)          # first equation -> Tr rho = 1
    b = np.zeros(d * d, dtype=complex)
    b[0] = 1.0
    x = spsolve(A.tocsc(), b)
    residual = np.linalg.norm(L @ x)
    if not np.isfinite(residual) or residual > 1e-8:
        warnings.warn(f"Steady state of the detector (tz = {tzValue:+d}) is inaccurate (|L rho| = {residual:.1e}); "
                      f"it may not be unique.")
    rho = x.reshape(d, d, order='F')
    rho = (rho + rho.conj().T) / 2
    return rho / np.trace(rho)


def initialStates(p, init, ops):
    """
    Initial density matrices [outer qubit ground, outer qubit excited] (ndarrays on cavity x inner x outer).
    The outer qubit always starts in the eigenstate tz = -1 / +1 (that is what the SNR distinguishes); the detector
    (cavity + inner qubit) starts in `init`:

        'vacuum'               empty cavity, inner qubit in |g>   (the default)
        'qubit_excited'        empty cavity, inner qubit in |e>
        'qubit_plus'           empty cavity, inner qubit in (|e>+|g>)/sqrt2
        'qubit_plus_i'         empty cavity, inner qubit in (|e>+i|g>)/sqrt2
        'qubit_mixed'          empty cavity, inner qubit maximally mixed
        'cavity_fock1'         |1> in the cavity, inner qubit in |g>
        'cavity_superposition' (|0>+|1>)/sqrt2 in the cavity, inner qubit in |g>
        'cavity_coherent'      coherent state |alpha = 1>, inner qubit in |g>
        'cavity_thermal'       thermal state with nbar = 0.5, inner qubit in |g>
        'jc_plus', 'jc_minus'  entangled (|0,e> +- |1,g>)/sqrt2
        'steady'               steady state of the detector for that outer-qubit state (no transients at weak drive)
        'coherent_steady'      cavity in the coherent state with the steady-state amplitude, inner qubit in |g>
        dict                   custom state, e.g. dict(label='alpha=2, qubit +', cavity=('coherent', 2.0),
                               qubit=('bloch', np.pi/2, 0)) or dict(label='bell', ket={(0, 'e'): 1, (1, 'g'): 1j})
                               (see INIT_PRESETS)
    """
    dets = detectorStates(p, init, ops)
    outer = [np.diag([0, 1]).astype(complex), np.diag([1, 0]).astype(complex)]     # |g><g| (tz=-1), |e><e| (tz=+1)
    states = [np.kron(dets[j], outer[j]) for j in range(2)]
    for r in states:
        if abs(np.trace(r) - 1) > 1e-9 or np.abs(r - r.conj().T).max() > 1e-9:
            raise ValueError("the initial state is not a valid density matrix (trace 1, Hermitian)")
    return states


def buildLiouvillian(H, c_ops, dense=False):
    """
    Dense matrix of the Lindbladian  L rho = -i[H, rho] + sum_k D[c_k] rho  acting on vec(rho), using the
    column-stacking convention vec(A rho B) = (B^T kron A) vec(rho), i.e. vec(rho)[r + d*c] = rho[r, c].
    (Built directly with scipy so it does not depend on QuTiP's internal superoperator layout.)

    Parameters:
        H (qutip.Qobj): Hamiltonian.
        c_ops (list[qutip.Qobj]): collapse operators.
        dense (bool): return a dense ndarray instead of a scipy sparse matrix.

    Returns:
        L: complex matrix of shape (d^2, d^2).
    """
    Hs = sparse.csr_matrix(H.full())
    d = Hs.shape[0]
    I = sparse.identity(d, dtype=complex, format='csr')

    L = -1j * (sparse.kron(I, Hs) - sparse.kron(Hs.T, I))
    for c_op in c_ops:
        c = sparse.csr_matrix(c_op.full())
        cdc = c.conj().T @ c
        L = L + sparse.kron(c.conj(), c) - 0.5 * sparse.kron(I, cdc) - 0.5 * sparse.kron(cdc.T, I)
    return L.toarray() if dense else L.tocsr()


class LiouvillianSpectrum:
    """
    Eigendecomposition L = V diag(lam) V^-1 of the Lindbladian, and the quantum-regression machinery built on it.

    Parameters:
        H (qutip.Qobj): Hamiltonian.
        c_ops (list[qutip.Qobj]): collapse operators.
    """

    def __init__(self, H, c_ops):
        self.d = H.shape[0]
        L = buildLiouvillian(H, c_ops, dense=True)
        self.lam, self.V = la.eig(L)
        del L                                      # free the dense Liouvillian before the LU copy of V is made
        self.luV = la.lu_factor(self.V)  # used to apply V^-1 to vectors without forming the inverse

    def coefficients(self, rho0):
        """Expansion coefficients c = V^-1 vec(rho0) of an initial density matrix (ndarray, d x d)."""
        return la.lu_solve(self.luV, np.asarray(rho0).reshape(-1, order='F'))

    def readout(self, op):
        """Row vector w_O with <O>(t) = w_O . (exp(lam t) * c), for an operator O given as a d x d ndarray."""
        return np.asarray(op).reshape(-1) @ self.V  # C-order flatten of O  ==  vec(O^T)

    def _expLam(self, tList):
        return np.exp(np.outer(self.lam, tList))  # shape (K, n)

    def expectation(self, op, c, tList):
        """<O>(t) on the time grid tList, for the initial condition with coefficients c."""
        return self.readout(op) @ (c[:, None] * self._expLam(tList))

    def states(self, c, tList):
        """vec(rho(t_i)) as the columns of a (K, n) array."""
        return self.V @ (c[:, None] * self._expLam(tList))

    def twoTime(self, A_ops, B_op, c, tList):
        """
        Quantum regression theorem on a grid. For every A in A_ops returns the (n x n) array

            G[i, k] = < A(t_i + t_k) B(t_i) > = Tr[ A e^{L t_k} ( B rho(t_i) ) ].

        Entries with t_i + t_k beyond the grid are computed too (they are simply not used later).

        Parameters:
            A_ops (list[ndarray]): the operators A (d x d each).
            B_op (ndarray): the operator B (d x d), applied from the left on rho(t_i).
            c (ndarray): coefficients of the initial state, see `coefficients`.
            tList (ndarray): time grid; t_i and t_k both run over it.
        """
        d, n = self.d, len(tList)
        R = self.states(c, tList)                                           # rho(t_i), shape (K, n)
        BR = np.tensordot(np.asarray(B_op), R.reshape(d, d, n, order='F'), axes=(1, 0))
        Y = la.lu_solve(self.luV, BR.reshape(d * d, n, order='F'))          # eigen-coefficients of B rho(t_i)
        T = self._expLam(tList)                                             # e^{lam_m t_k}, shape (K, n)
        return [(Y * self.readout(A)[:, None]).T @ T for A in A_ops]


def doubleIntegralCumulative(C, dt):
    """Return I[m] = integral of C(t,t') over the full square [0,T_m]^2, for every m,
    assuming C is symmetric under t <-> t'. C[i,k] = C(t'=t_i, t=t_i+t_k). C may be complex."""
    n = C.shape[0]
    A = C[:, ::-1]                      # anti-diagonals of C become diagonals of A
    # h[m] = integral over t' of C(t=T_m, t'),  entries C[i, m-i], i = 0..m  (trapezoid rule)
    h = np.empty(n, dtype=C.dtype)
    for m in range(n):
        diag = np.diagonal(A, offset=n - 1 - m)
        h[m] = dt * (diag.sum() - 0.5 * (diag[0] + diag[-1]))
    # F[m] = running integral of h  (this is the triangle integral)
    F = np.concatenate(([0.0], np.cumsum(0.5 * dt * (h[1:] + h[:-1]))))
    return 2 * F                        # factor 2: the other triangle


def variance(p, C, tList):
    dt = tList[1] - tList[0]
    return tList + p['kappac'] * doubleIntegralCumulative(C, dt)


def _regressionEig(H, c_ops, rho0s, tList, a_m, ad_m, P_top, noise=True):
    """Backend 1: diagonalize the dense Liouvillian (cost ~ (4N)^6, memory ~ (4N)^4)."""
    spec = LiouvillianSpectrum(H, c_ops)
    identity = np.eye(spec.d)
    out = dict(aExp=[], Gaa=[], Gada=[], rho=[], topFockPop=0.0, traceError=0.0)
    for rho0 in rho0s:
        c = spec.coefficients(rho0)
        out['aExp'].append(spec.expectation(a_m, c, tList))
        out['rho'].append(spec.states(c, tList).T)                              # vec(rho(t_i)) as rows, shape (n, K)
        if noise:
            Gaa, Gada = spec.twoTime([a_m, ad_m], a_m, c, tList)   # <a(t'+s) a(t')>, <a^dag(t'+s) a(t')>
            out['Gaa'].append(Gaa)
            out['Gada'].append(Gada)
        out['topFockPop'] = max(out['topFockPop'], np.max(np.real(spec.expectation(P_top, c, tList))))
        out['traceError'] = max(out['traceError'], np.max(np.abs(spec.expectation(identity, c, tList) - 1)))
    out['spectralAbscissa'] = np.max(spec.lam.real)
    return out


def _regressionSparse(H, c_ops, rho0s, tList, a_m, ad_m, P_top, noise=True):
    """
    Backend 2: no diagonalization. Uses  Tr[A e^{Ls}(X)] = < e^{L^H s} vec(A^dagger) | vec(X) >,  so instead of
    propagating every vector B rho(t_i) one only has to propagate vec(a^dagger) and vec(a) with the adjoint Liouvillian
    L^H (one vector each), and rho0 with L (one vector per initial state). scipy's expm_multiply does this on the whole
    uniform time grid at once with sparse matrix-vector products, so the cost is ~ nnz(L) * ||L|| * tMax instead of
    (4N)^6, and the memory is only ~ (4N)^2 * n.  With noise=False only rho(t) is propagated (no two-time functions).
    """
    d, n = a_m.shape[0], len(tList)
    K, T = d * d, tList[-1]
    L = buildLiouvillian(H, c_ops)

    vec = lambda M: np.asarray(M).reshape(-1, order='F')
    rho_t = expm_multiply(L, np.stack([vec(r) for r in rho0s], axis=1), start=0, stop=T, num=n, endpoint=True)  # (n, K, 2)
    if noise:
        Lh = L.conj().T.tocsr()
        W = expm_multiply(Lh, np.stack([vec(ad_m), vec(a_m)], axis=1), start=0, stop=T, num=n, endpoint=True)   # (n, K, 2)
        # W[k, :, 0] = e^{L^H t_k} vec(a^dag)  -> A = a ;  W[k, :, 1] = e^{L^H t_k} vec(a)  -> A = a^dag

    uA, uP, uI = a_m.reshape(-1), P_top.reshape(-1), np.eye(d).reshape(-1)    # <O> = u_O . vec(rho)
    out = dict(aExp=[], Gaa=[], Gada=[], rho=[], topFockPop=0.0, traceError=0.0, spectralAbscissa=np.nan)
    for j in range(len(rho0s)):
        R = rho_t[:, :, j]                                                    # vec(rho(t_i)), shape (n, K)
        out['rho'].append(R)
        out['aExp'].append(R @ uA)
        out['topFockPop'] = max(out['topFockPop'], np.max(np.real(R @ uP)))
        out['traceError'] = max(out['traceError'], np.max(np.abs(R @ uI - 1)))
        if noise:
            BR = np.tensordot(a_m, R.T.reshape(d, d, n, order='F'), axes=(1, 0)).reshape(K, n, order='F')  # vec(a rho(t_i))
            out['Gaa'].append((W[:, :, 0].conj() @ BR).T)                     # G[i, k] = <a(t_i + t_k) a(t_i)>
            out['Gada'].append((W[:, :, 1].conj() @ BR).T)                    # G[i, k] = <a^dag(t_i + t_k) a(t_i)>
    return out


def reducedDynamics(rho, Ncav):
    """
    Reduced states from vec(rho(t_i)) (rows, shape (n, K), column-stacking). Hilbert-space order: cavity x inner qubit x
    outer qubit. Basis index 0 is the excited state (sigma_z = +1), index 1 the ground state.

    Returns a dict of real arrays of length n:
        innerPe, innerPg, innerCoh    inner qubit (the detector qubit; cavity and outer qubit traced out): populations
                                      and the coherence |rho_eg|
        outerPe, outerPg, outerCoh    outer qubit (the measured system; cavity and inner qubit traced out)
        photons                       <a^dagger a>
    """
    n, K = rho.shape
    d = int(round(np.sqrt(K)))
    r = rho.reshape(n, d, d).transpose(0, 2, 1)                  # r[i, row, col] = rho_i[row, col]
    r7 = r.reshape(n, Ncav, 2, 2, Ncav, 2, 2)                    # (i, cav, inner, outer, cav', inner', outer')
    rin = np.einsum('icsxcpx->isp', r7)
    rout = np.einsum('icxtcxq->itq', r7)
    rcav = np.einsum('icsxdsx->icd', r7)
    return dict(innerPe=np.real(rin[:, 0, 0]), innerPg=np.real(rin[:, 1, 1]), innerCoh=np.abs(rin[:, 0, 1]),
                outerPe=np.real(rout[:, 0, 0]), outerPg=np.real(rout[:, 1, 1]), outerCoh=np.abs(rout[:, 0, 1]),
                photons=np.real(np.einsum('icc,c->i', rcav, np.arange(Ncav))))


def regressionData(params, tMax, tRes, warn=True, method='sparse', init='vacuum', Ncav=None, noise=True, dynamics=False):
    """
    Solves the problem for both initial states of the outer qubit and returns everything needed for the SNR.

    Parameters:
        method (str):
            'sparse' (default): adjoint propagation with scipy's expm_multiply, no diagonalization. Fast and light on
                memory. Preferred for sweeps.
            'eig': diagonalization of the dense Liouvillian (quantum regression as sums of exponentials).
                Same results (agreement ~1e-10), but ~(4N)^6 in time and ~(4N)^4 in memory per parameter point.
        init (str or dict): initial state of the detector, see initialStates / INIT_STATES: 'vacuum' (default), 'steady',
            'qubit_excited', superpositions such as 'qubit_plus', 'jc_plus', ... or a custom dict.
        Ncav (int or None): cavity truncation (default: the global N). Weak drive needs only a few levels.
        noise (bool): False skips the two-time correlators (n x n arrays), which makes long runs cheap and light on memory.
            The noise is then pure shot noise, sigma^2 = tau, and Iaa / Iada / Caa / Cada are None.
        dynamics (bool): also return the reduced dynamics (populations, coherences, photon number), see reducedDynamics.

    Returns a dict with
        tList          time grid, shape (n,)
        aExp           <a>(t), shape (2, n)                 [index 0: outer qubit ground, 1: excited]
        Iaa, Iada      double integrals (square [0,tau]^2) of the connected correlators Caa, Cada, shape (2, n)
        Caa, Cada      the connected correlators themselves, shape (2, n, n), Caa[j, i, k] = Caa(t'=t_i, t=t_i+t_k)
        dynamics       dict of arrays of shape (2, n) (see reducedDynamics), or None
        topFockPop     largest population of the top cavity Fock level over the whole evolution (truncation check)
        traceError     largest |Tr rho(t) - 1| (check of the numerics)
        spectralAbscissa   'eig' only (nan otherwise): largest Re(lambda); should be 0 up to rounding
        init, Ncav, noiseIncluded
    """
    p = withDerived(params)
    ops = getOperators(Ncav)
    Nc = ops.N
    tList = np.linspace(0, tMax, int(tRes))
    n = len(tList)
    dt = tList[1] - tList[0]

    Delta_r, Delta_q, Delta_s = getDetunings(p, 'none', None)
    H = fullHamiltonian(p, ops)
    c_ops = makeCollapseOps(p, ops)

    a_m, ad_m = ops.a.full(), ops.ad.full()
    P_top = qt.tensor(qt.fock_dm(Nc, Nc - 1), qt.qeye(2), qt.qeye(2)).full()
    rho0s = initialStates(p, init, ops)

    if method == 'eig':
        raw = _regressionEig(H, c_ops, rho0s, tList, a_m, ad_m, P_top, noise=noise)
    elif method == 'sparse':
        raw = _regressionSparse(H, c_ops, rho0s, tList, a_m, ad_m, P_top, noise=noise)
    else:
        raise ValueError("method must be 'sparse' or 'eig'")

    aExp = np.array(raw['aExp'])
    if noise:
        ii, kk = np.indices((n, n))
        valid = (ii + kk) < n               # only t' + s <= tMax is on the grid
        idx = np.minimum(ii + kk, n - 1)
        Caa = np.zeros((2, n, n), dtype=complex)
        Cada = np.zeros((2, n, n), dtype=complex)
        Iaa = np.zeros((2, n), dtype=complex)
        Iada = np.zeros((2, n), dtype=complex)
        for j in range(2):
            Caa[j] = np.where(valid, raw['Gaa'][j] - aExp[j][idx] * aExp[j][ii], 0)
            Cada[j] = np.where(valid, raw['Gada'][j] - np.conj(aExp[j][idx]) * aExp[j][ii], 0)
            Iaa[j] = doubleIntegralCumulative(Caa[j], dt)
            Iada[j] = doubleIntegralCumulative(Cada[j], dt)
    else:
        Caa = Cada = Iaa = Iada = None

    dyn = None
    if dynamics:
        per = [reducedDynamics(raw['rho'][j], Nc) for j in range(2)]
        dyn = {k: np.array([per[0][k], per[1][k]]) for k in per[0]}

    topFockPop, traceError, spectralAbscissa = raw['topFockPop'], raw['traceError'], raw['spectralAbscissa']
    if warn:
        if topFockPop > 1e-4:
            warnings.warn(f"Population of the top cavity Fock level reaches {topFockPop:.1e}: "
                          f"the Fock space (N = {Nc}) may be too small, increase N / Ncav.")
        if traceError > 1e-6 or spectralAbscissa > 1e-8:
            warnings.warn(f"The numerics look inaccurate (max |Tr rho - 1| = {traceError:.1e}, "
                          f"max Re(lambda) = {spectralAbscissa:.1e}); with method='eig' the Liouvillian may be close "
                          f"to an exceptional point, so V is ill-conditioned.")
        wMax = max(abs(Delta_r), abs(Delta_q), abs(Delta_s), 2 * p['g'], 2 * abs(p['gd']))
        if wMax * dt > 1.0:
            warnings.warn(f"Time step dt = {dt:.3g} is coarse compared with the fastest scale ~{wMax:.3g} "
                          f"(omega*dt = {wMax * dt:.2f} > 1): the trapezoid integrals of <a> and of the correlators "
                          f"are under-resolved. Increase tRes or decrease tMax.")

    return dict(tList=tList, aExp=aExp, Caa=Caa, Cada=Cada, Iaa=Iaa, Iada=Iada, dynamics=dyn,
                topFockPop=topFockPop, traceError=traceError, spectralAbscissa=spectralAbscissa,
                init=init, Ncav=Nc, noiseIncluded=bool(noise))


def measurementTime(snr, tList, threshold=1.0):
    """
    First time at which SNR reaches `threshold` (default 1), or np.inf if it never does.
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


def cumtrapz0(y, dt):
    """Cumulative trapezoid integral of y on a uniform grid, starting from 0."""
    return np.concatenate(([0.0], np.cumsum(0.5 * dt * (y[1:] + y[:-1]))))


def snrFromData(params, data, phi='auto', phiRes=64):
    """
    Assembles SNR(tau) = |Delta M| / (sigma_0 + sigma_1) (Eq. 18) from the output of `regressionData`.

    Parameters:
        params (dict): parameter dictionary (uses kappac).
        data (dict): output of regressionData. If it was made with noise=False the noise is pure shot noise (sigma^2 = tau).
        phi (float or 'auto'): homodyne phase. 'auto' scans phi in [0, pi) with `phiRes` points and picks the one
            that gives the shortest measurement time tau_m (or, if SNR = 1 is never reached, the highest SNR peak).
        phiRes (int): number of phases in the scan.

    Returns:
        snr (ndarray): SNR(tau) on the time grid.
        info (dict): phi, tauM (np.inf if never reached), snrMax, tauAtMax, GammaM (slope of SNR^2 over the last
            30% of the time grid; meaningful in the QND-like regime), and, at the chosen phi, the arrays (length n)
                M0, M1     <M>(tau) for the outer qubit in ground / excited  (M = integrated quadrature signal)
                dM         M1 - M0  (signed);  rate = d(dM)/dtau, the instantaneous signal
                sigma0, sigma1   noise  sqrt(Var M) for ground / excited (shot noise + photon correlations)
                snrShot    SNR with sigma^2 = tau only (same phi): the shot-noise-limited reference
            plus noiseIncluded and the diagnostics of regressionData.
    """
    p = withDerived(params)
    kc = p['kappac']
    tList = data['tList']
    n = len(tList)
    dt = tList[1] - tList[0]
    noiseOn = data['Iaa'] is not None

    # complex integrals of <a>(t) for both outer-qubit states; D(tau) = int_0^tau (<a>_exc - <a>_gnd) dt
    Dj = [cumtrapz0(data['aExp'][j], dt) for j in range(2)]
    D = Dj[1] - Dj[0]

    def sigmas(phisCol):                                            # phisCol has shape (nphi, 1); returns (2, nphi, n)
        var = np.broadcast_to(tList[None, None, :], (2, phisCol.shape[0], n)).copy()
        if noiseOn:
            var = var + kc * (2 * np.real(np.exp(-2j * phisCol) * data['Iaa'][:, None, :])
                              + 2 * np.real(data['Iada'][:, None, :]))
        return np.sqrt(np.maximum(var, 0.0))

    def curves(phis):
        phisCol = np.atleast_1d(np.asarray(phis, dtype=float))[:, None]                 # (nphi, 1)
        dM = 2 * np.sqrt(kc) * np.real(np.exp(-1j * phisCol) * D[None, :])              # (nphi, n)
        sigma = sigmas(phisCol)
        den = sigma[0] + sigma[1]
        snr = np.zeros_like(dM)
        np.divide(np.abs(dM), den, out=snr, where=den > 0)
        return snr

    if isinstance(phi, str):
        if phi != 'auto':
            raise ValueError("phi must be a number or 'auto'")
        phis = np.linspace(0, np.pi, int(phiRes), endpoint=False)   # phi and phi+pi only differ by a sign
        allSnr = curves(phis)
        taus = np.array([measurementTime(s, tList) for s in allSnr])
        best = np.argmin(taus) if np.any(np.isfinite(taus)) else np.argmax(allSnr.max(axis=1))
        phiBest, snr = phis[best], allSnr[best]
    else:
        phiBest, snr = float(phi), curves(phi)[0]

    # signal and noise separately, at the chosen phase
    ph = np.exp(-1j * phiBest)
    M = [2 * np.sqrt(kc) * np.real(ph * Dj[j]) for j in range(2)]
    dMbest = M[1] - M[0]
    sig = sigmas(np.array([[phiBest]]))[:, 0, :]                                        # (2, n)
    rate = 2 * np.sqrt(kc) * np.real(ph * (data['aExp'][1] - data['aExp'][0]))
    snrShot = np.zeros(n)
    np.divide(np.abs(dMbest), 2 * np.sqrt(tList), out=snrShot, where=tList > 0)         # (sigma0 + sigma1) = 2 sqrt(tau)

    i0 = int(0.7 * n)
    GammaM = np.polyfit(tList[i0:], snr[i0:] ** 2, 1)[0]
    iMax = int(np.argmax(snr))

    info = dict(phi=phiBest, tauM=measurementTime(snr, tList), snrMax=snr[iMax], tauAtMax=tList[iMax],
                GammaM=GammaM, M0=M[0], M1=M[1], dM=dMbest, rate=rate, sigma0=sig[0], sigma1=sig[1], snrShot=snrShot,
                noiseIncluded=noiseOn, topFockPop=data['topFockPop'], traceError=data['traceError'],
                spectralAbscissa=data['spectralAbscissa'])
    return snr, info


def calculateSNR(params, phi, tMax, tRes, phiRes=64, returnInfo=False, warn=True, method='sparse',
                 init='vacuum', Ncav=None):
    """
    SNR(tau) of the integrated homodyne signal for distinguishing the outer qubit in |ground> from |excited>.
    Uses the exact quantum regression theorem (no QuTiP solvers).

    Parameters:
        params (dict): parameter dictionary.
        phi (float or 'auto'): homodyne phase; 'auto' picks the best one, see snrFromData.
        tMax (float): the SNR is computed for tau in [0, tMax]. Must be well above the measurement time.
        tRes (int): number of time steps. The double integral uses the trapezoid rule, so dt = tMax/(tRes-1) has to
            resolve the fastest oscillation in the correlation functions (roughly the qubit/cavity detunings).
        phiRes (int): number of phases scanned for phi='auto'.
        returnInfo (bool): also return the info dict (phi, tauM, snrMax, signal and noise arrays, ...).
        warn (bool): emit warnings for a too small Fock space or inaccurate numerics.
        method (str): 'sparse' (default, fast) or 'eig' (diagonalization), see regressionData.
        init (str or dict): initial state of the detector, see initialStates ('vacuum' (default), 'steady', superpositions, ...).
        Ncav (int or None): cavity truncation (default: global N).

    Returns:
        snr, tList  (and info if returnInfo=True)
    """
    p = withDerived(params)
    data = regressionData(p, tMax, tRes, warn=warn, method=method, init=init, Ncav=Ncav)
    snr, info = snrFromData(p, data, phi=phi, phiRes=phiRes)
    if returnInfo:
        return snr, data['tList'], info
    return snr, data['tList']



##############################################################################
## Sweeps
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
    scale = sweep[4] if len(sweep) > 4 else 'lin'
    key = SWEEP_ALIASES.get(name, name)
    if key in ('C', 'S', 'Gamma_2s', 'Gamma_2t'):
        raise KeyError(f"'{key}' is derived from other parameters (see withDerived) and is overwritten at every point, "
                       f"so sweeping it does nothing. Sweep theta_q/theta_s or Gamma_1*/Gamma_phi* instead.")
    if key not in params:
        raise KeyError(f"Cannot sweep '{name}': '{key}' is not a parameter. Known: {sorted(params)}")
    if scale == 'log':
        values = np.geomspace(lo, hi, num)
    elif scale == 'lin':
        values = np.linspace(lo, hi, num)
    else:
        raise ValueError(f"Unknown sweep scale '{scale}', use 'lin' or 'log'")
    return name, key, values


def sweepAxis(name, values, params):
    """Values and label to show on a plot axis. omegad -> Delta_r, omegaq -> omega_r - omega_q (as in your other plots)."""
    if name == 'omegad':
        return params['omega_r'] - values, r'$\Delta_r = \omega_r - \omega_d$'
    if name == 'omegaq':
        return params['omega_r'] - values, r'$\omega_r - \omega_q$'
    key = SWEEP_ALIASES.get(name, name)
    fallback = key.replace('_', r'\_') if USE_LATEX else key
    return values, PARAM_LABELS.get(key, fallback)


_threadLimit = None


def initWorker():
    """Runs once in every worker process: restrict BLAS/OpenMP to one thread, otherwise nJobs workers each start
    one thread per core and slow each other down (oversubscription)."""
    global _threadLimit
    try:
        from threadpoolctl import threadpool_limits
        _threadLimit = threadpool_limits(limits=1)
    except ImportError:
        pass


def sweepPoint(args):
    """One point of a sweep (top-level function so that it can be sent to worker processes)."""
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
        method (str): 'sparse' (default) or 'eig', see regressionData.
        init (str), Ncav (int): initial state of the detector and cavity truncation, see regressionData.

    Returns:
        results (dict) with arrays of shape (len(values2), len(values1)) (or (1, len(values1)) for a 1D sweep):
            tauM, snrMax, tauAtMax, phi, GammaM, topFockPop, and snr of shape (len(values2), len(values1), tRes),
            the sweep definitions (name1, values1, name2, values2), the time grid tList, and `best`: the sweep values
            (and tauM, phi) of the point with the shortest measurement time, or None if no point reached SNR = 1.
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
    res = {k: np.full(shape, np.nan) for k in ('tauM', 'snrMax', 'tauAtMax', 'phi', 'GammaM', 'topFockPop')}
    res['snr'] = np.full(shape + (int(tRes),), np.nan)
    for flat, out in enumerate(outs):
        j, i = divmod(flat, len(values1))
        if out is None:
            continue
        for k in ('tauM', 'snrMax', 'tauAtMax', 'phi', 'GammaM', 'topFockPop'):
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
        sweep, sweep2 (list): see above.
        phi (float or 'auto'): homodyne phase; 'auto' optimizes it at every point.
        tMax (float): maximum integration time tau. Choose it well above the measurement time you expect; points that do
            not reach SNR = 1 before tMax are left blank in the tau_m plots.
        tRes (int): number of time steps. dt = tMax/(tRes-1) must resolve the oscillations of the correlation functions.
        phiRes (int): phases scanned for phi='auto'.
        nJobs (int): worker processes for sweeps (see sweepMeasurementTime).
        method (str): 'sparse' (default, fast) or 'eig' (diagonalization), see regressionData.

    Returns:
        For ['none']: dict with snr, tList and the info of calculateSNR. For sweeps: the dict of sweepMeasurementTime.
        The figure, the parameters and the raw numbers (.npz) are written to the folder `calculateSNRPlot`.
    """
    p = withDerived(params)
    output_dir = Path("calculateSNRPlot")
    output_dir.mkdir(parents=True, exist_ok=True)

    ## No sweep: SNR(tau) at one point
    if sweep[0] == 'none':
        snr, tList, info = calculateSNR(p, phi, tMax, tRes, phiRes=phiRes, returnInfo=True, method=method,
                                         init=init, Ncav=Ncav)

        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.plot(tList, snr, color='blue', label=r'full (with correlations)')
        ax.plot(tList, info['snrShot'], color='orange', linestyle='-.',
                label=r'shot noise only ($\sigma^2=\tau$)')
        ax.legend(loc='best', fontsize=12)
        ax.hlines([0, 1], tList[0], tList[-1], colors=['k'], linestyles=['--'])
        if np.isfinite(info['tauM']):
            ax.axvline(info['tauM'], color='red', linestyle=':')
        ax.set_xlabel(r'$\tau$')
        ax.set_ylabel(r'SNR')
        tauText = rf"{info['tauM']:.3g}" if np.isfinite(info['tauM']) else r"\infty"
        ax.set_title(rf"$\tau_m = {tauText},\ \phi = {info['phi']:.2f}$")
        fig.tight_layout()
        fig.savefig(output_dir / "SNR.pdf")
        _finish(fig)

        writeParameters(output_dir / "SNRParameters.txt", ['none', np.nan, np.nan], p)
        print(f"tau_m = {info['tauM']:.4g}, phi = {info['phi']:.3f}, max SNR = {info['snrMax']:.3g} "
              f"at tau = {info['tauAtMax']:.3g}, slope of SNR^2 at late times = {info['GammaM']:.4g}")
        return dict(snr=snr, tList=tList, **info)

    ## Sweeps
    res = sweepMeasurementTime(p, sweep, sweep2=sweep2, phi=phi, tMax=tMax, tRes=tRes, phiRes=phiRes, nJobs=nJobs,
                               method=method, init=init, Ncav=Ncav)
    name1, name2 = res['name1'], res['name2']
    x, xLabel = sweepAxis(name1, res['values1'], p)
    ox = np.argsort(x)

    if name2 is None:
        base = f"SNR_{name1}"
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        snrMap = res['snr'][0][ox]
        mesh = ax1.pcolormesh(res['tList'], x[ox], snrMap, cmap="viridis", shading="auto", rasterized=True)
        fig.colorbar(mesh, ax=ax1, label=r'SNR')
        if np.nanmin(snrMap) < 1 < np.nanmax(snrMap):
            ax1.contour(res['tList'], x[ox], snrMap, levels=[1], colors='white')
        ax1.set_xlabel(r'$\tau$')
        ax1.set_ylabel(xLabel)

        tauRow = res['tauM'][0][ox]
        reached = np.isfinite(tauRow)
        ax2.plot(x[ox][reached], tauRow[reached], 'o-', color='blue', markersize=4)
        if np.any(~reached):   # SNR = 1 not reached before tMax: show these points on the upper edge
            ax2.plot(x[ox][~reached], np.full(np.count_nonzero(~reached), tMax), 'x', color='gray',
                     label=r'SNR $<1$ up to $\tau = t_{\max}$')
            ax2.legend(loc='best', fontsize=12)
        if res['best'] is not None:
            ax2.plot(x[ox][np.nanargmin(tauRow)], res['best']['tauM'], '*', color='red', markersize=15)
        ax2.set_ylim(0, 1.05 * tMax)
        ax2.set_xlabel(xLabel)
        ax2.set_ylabel(r'$\tau_m$')

    else:
        base = f"SNR_{name1}_{name2}"
        y, yLabel = sweepAxis(name2, res['values2'], p)
        oy = np.argsort(y)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        tauMap = np.ma.masked_invalid(res['tauM'][oy][:, ox])
        if tauMap.count() > 0:
            mesh = ax1.pcolormesh(x[ox], y[oy], tauMap, cmap="viridis_r", shading="auto", norm=LogNorm(),
                                  rasterized=True)
            fig.colorbar(mesh, ax=ax1, label=r'$\tau_m$')
            bj, bi = np.unravel_index(np.nanargmin(res['tauM'][oy][:, ox]), tauMap.shape)
            ax1.plot(x[ox][bi], y[oy][bj], '*', color='red', markersize=15)
        else:
            ax1.text(0.5, 0.5, 'SNR = 1 never reached\n(increase tMax)', ha='center', va='center',
                     transform=ax1.transAxes)

        mesh = ax2.pcolormesh(x[ox], y[oy], res['snrMax'][oy][:, ox], cmap="viridis", shading="auto", rasterized=True)
        fig.colorbar(mesh, ax=ax2, label=r'$\max_\tau$ SNR')

        for ax, title in ((ax1, r'$\tau_m$'), (ax2, r'maximal SNR')):
            ax.set_xlabel(xLabel)
            ax.set_ylabel(yLabel)
            ax.set_title(title)

    fig.tight_layout()
    fig.savefig(output_dir / f"{base}.pdf", dpi=300)
    _finish(fig)

    def rng(values):
        return [np.min(values), np.max(values)]
    writeParameters(output_dir / f"{base}Parameters.txt", [name1, *rng(res['values1'])], p,
                    sweep2=None if name2 is None else [name2, *rng(res['values2'])])
    np.savez(output_dir / f"{base}.npz", **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})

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
## Version 4: running, comparing and plotting cases
##
##   runCase(params, ...)            one calculation -> a "case" dict (SNR, signal, noise, reduced dynamics, ...)
##   runCases / scanCases            several cases at once (different parameters / initial states / settings)
##   compareCases(cases, panels)     overlay the cases in a grid of panels, saved to compareCases/
##   compareInitialStates            bullet 1: vacuum vs steady-state start (weak drive)
##   plotTimeEvolution               bullets 2, 5: P(e/g), coherences, photons, signal rate vs time (long times)
##   plotSignalNoise                 bullet 4: signal and noise separately vs tau
##   analyzeTimescales               bullet 3: Liouvillian spectrum and bare scales -> suggested tMax, dt
##   parameterLadder / compareLadder bullet 6: start minimal, add one ingredient at a time
##############################################################################

def localExponent(tList, y):
    """Local power-law exponent d ln y / d ln t on t[1:] (0.5 = sqrt(t), 1 = linear, 1.5 = t^1.5)."""
    t = np.asarray(tList[1:], dtype=float)
    v = np.asarray(y[1:], dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        lv = np.where(v > 0, np.log(v), np.nan)
        return t, np.gradient(lv, np.log(t))


def earlyExponent(tList, y, frac=0.1):
    """Power-law exponent of y(t) from a log-log fit over the first `frac` of the grid (excluding t = 0)."""
    k = max(4, int(frac * len(tList)))
    t, v = np.asarray(tList[1:k], float), np.asarray(y[1:k], float)
    ok = v > 0
    if ok.sum() < 3:
        return np.nan
    return np.polyfit(np.log(t[ok]), np.log(v[ok]), 1)[0]


def settlingTime(tList, y, tol=0.02):
    """First time after which y stays within tol * (total variation of y) of its final value; inf if never."""
    y = np.asarray(y, dtype=float)
    dev = np.abs(y - y[-1])
    scale = dev.max()
    if scale <= 1e-9 * max(np.max(np.abs(y)), 1e-300):        # constant up to rounding: settled from the start
        return tList[0]
    bad = np.nonzero(dev > tol * scale)[0]
    return tList[bad[-1] + 1] if bad[-1] + 1 < len(tList) else np.inf


def runCase(params, label=None, init='vacuum', tMax=10, tRes=200, phi='auto', phiRes=64, Ncav=None,
            method='sparse', noise=True, dynamics=True, warn=True):
    """
    One complete calculation, packaged for plotting and comparing (see compareCases).

    Parameters: see calculateSNR / regressionData. Additionally
        label (str): name used in legends (default: the initial state).
        noise (bool): False -> no correlators; only signal and dynamics (cheap: use it for long times). The SNR
            is then shot-noise limited and noise panels show sqrt(tau).
        dynamics (bool): also store the reduced dynamics (populations, coherences, photons).

    Returns a dict ("case") with: label, params, init, Ncav, tMax, tList, snr, phi, tauM, snrMax, tauAtMax, GammaM,
        M0, M1, dM, rate, sigma0, sigma1, snrShot, aExp, dynamics, earlyExponent, tSettleRate, and the diagnostics.
        Arrays indexed [0]/[1] refer to the outer qubit starting in ground / excited.
    """
    p = withDerived(params)
    data = regressionData(p, tMax, tRes, warn=warn, method=method, init=init, Ncav=Ncav, noise=noise, dynamics=dynamics)
    snr, info = snrFromData(p, data, phi=phi, phiRes=phiRes)
    case = dict(info)
    case.update(label=label if label is not None else f"init = {_initLabel(init)}", params=p, init=init, Ncav=data['Ncav'],
                tMax=tMax, tList=data['tList'], snr=snr, aExp=data['aExp'], dynamics=data['dynamics'])
    case['earlyExponent'] = earlyExponent(case['tList'], snr)
    case['tSettleRate'] = settlingTime(case['tList'], case['rate'])
    return case


def printCaseSummary(case):
    """One-paragraph numerical summary of a case."""
    tm = case['tauM']
    print(f"[{case['label']}] init={_initLabel(case['init'])}  phi={case['phi']:.3f}  "
          f"tau_m={'never (increase tMax)' if not np.isfinite(tm) else f'{tm:.4g}'}  max SNR={case['snrMax']:.3g}  "
          f"early SNR ~ tau^{case['earlyExponent']:.2f}  signal-rate settles at t={case['tSettleRate']:.3g}"
          f"{'' if case['noiseIncluded'] else '  (shot noise only)'}")


def runCases(params, variations, **common):
    """
    Runs several cases. `variations` is a list of dicts; each may contain
        'label'   legend text
        'params'  dict of parameter overrides for that case
        anything else is passed to runCase for that case only (init, tMax, tRes, Ncav, phi, noise, ...)
    `common` are runCase keyword arguments shared by all cases.
    """
    cases = []
    for v in variations:
        v = dict(v)
        label = v.pop('label', None)
        over = v.pop('params', {})
        kw = dict(common)
        kw.update(v)
        p = dict(params)
        p.update(over)
        cases.append(runCase(p, label=label, **kw))
        printCaseSummary(cases[-1])
    return cases


def scanCases(params, key, values, **common):
    """Runs one case per value of the parameter `key` (e.g. 'beta', 'kappa', 'gd', 'theta_s')."""
    variations = [dict(label=f"{key} = {v:.3g}", params={key: v}) for v in values]
    return runCases(params, variations, **common)


def _tex(s):
    return s.replace('_', r'\_') if (USE_LATEX and '$' not in s) else s


_STYLE = {0: '-', 1: '--'}                                     # outer qubit starts in |g> (solid) / |e> (dashed)


def _legend(ax, cases, colors, keys, fontsize=9):
    """
    Legend for one axis, built from proxy handles so that it always matches what is drawn:
      - one entry per case in the case's colour (only when several cases are overlaid),
      - a key for the line styles, in grey when several cases are overlaid, in the case's colour for a single case.
    keys: list of (linestyle or 'o', label, colour or None); colour 'k' is used for black reference lines.
    """
    single = len(cases) == 1
    handles = []
    if not single:
        for ci, c in enumerate(cases):
            handles.append(Line2D([], [], color=colors[ci % len(colors)], ls='-', lw=2.2, label=_tex(c['label'])))
    for ls, label, color in keys:
        col = color if color is not None else (colors[0] if single else '0.35')
        if ls == 'o':
            handles.append(Line2D([], [], color=col, marker='o', ls='', ms=5, label=label))
        else:
            handles.append(Line2D([], [], color=col, ls=ls, lw=1.8, label=label))
    ax.legend(handles=handles, fontsize=fontsize, loc='best', framealpha=0.85)


def _drawSNR(ax, c, col, first):
    ax.plot(c['tList'], c['snr'], color=col, ls='-')
    ax.plot(c['tList'], c['snrShot'], color=col, ls=':', lw=1.5)
    if np.isfinite(c['tauM']):
        ax.plot([c['tauM']], [1], 'o', color=col, ms=5)
    if first:
        ax.axhline(1, color='k', ls='--', lw=0.8)


def _drawSignal(ax, c, col, first):
    ax.plot(c['tList'], np.abs(c['dM']), color=col, ls='-')


def _drawMeans(ax, c, col, first):
    ax.plot(c['tList'], c['M0'], color=col, ls='-')
    ax.plot(c['tList'], c['M1'], color=col, ls='--')


def _drawNoise(ax, c, col, first):
    ax.plot(c['tList'], c['sigma0'], color=col, ls='-')
    ax.plot(c['tList'], c['sigma1'], color=col, ls='--')
    if first:
        ax.plot(c['tList'], np.sqrt(c['tList']), color='k', ls=':', lw=1)


def _drawRate(ax, c, col, first):
    ax.plot(c['tList'], c['rate'], color=col, ls='-')
    if np.isfinite(c['tSettleRate']):
        ax.axvline(c['tSettleRate'], color=col, ls=':', lw=1.0, alpha=0.8)
    if first:
        ax.axhline(0, color='k', lw=0.5)


def _drawExponent(ax, c, col, first):
    t, e = localExponent(c['tList'], c['snr'])
    ax.plot(t, e, color=col, ls='-')
    if first:
        for y0 in (0.5, 1.0):
            ax.axhline(y0, color='k', ls=':', lw=0.8)
        ax.set_ylim(-0.5, 3)


def _drawPair(key):
    def draw(ax, c, col, first):
        if c['dynamics'] is None:
            return
        for j in (0, 1):
            ax.plot(c['tList'], c['dynamics'][key][j], color=col, ls=_STYLE[j])
    return draw


_TAU, _TIME = r'$\tau$', r'time $t$'
_G, _E = r'$|g\rangle$', r'$|e\rangle$'
_PAIRKEYS = [('-', f'outer qubit starts in {_G}', None), ('--', f'outer qubit starts in {_E}', None)]
PANELS = {
    'snr':      dict(xlabel=_TAU, ylabel='SNR', title='SNR', draw=_drawSNR,
                     keys=[('-', 'SNR (with correlations)', None), (':', 'shot noise only', None),
                           ('o', r'$\tau_m$ (SNR = 1)', None), ('--', 'SNR = 1', 'k')]),
    'exponent': dict(xlabel=_TAU, ylabel=r'd ln SNR / d ln $\tau$', title='local exponent of the SNR', draw=_drawExponent,
                     keys=[('-', 'SNR exponent', None), (':', r'0.5 ($\sqrt{\tau}$) and 1 (linear)', 'k')]),
    'signal':   dict(xlabel=_TAU, ylabel=r'$|\Delta M|$', title='signal', draw=_drawSignal,
                     keys=[('-', r'$|\langle M\rangle_e-\langle M\rangle_g|$', None)]),
    'means':    dict(xlabel=_TAU, ylabel=r'$\langle M\rangle$', title='mean integrated signal', draw=_drawMeans,
                     keys=[('-', f'outer qubit {_G}', None), ('--', f'outer qubit {_E}', None)]),
    'noise':    dict(xlabel=_TAU, ylabel=r'$\sigma$', title='noise', draw=_drawNoise,
                     keys=[('-', rf'$\sigma$, outer qubit {_G}', None), ('--', rf'$\sigma$, outer qubit {_E}', None),
                           (':', r'$\sqrt{\tau}$ (shot noise)', 'k')]),
    'rate':     dict(xlabel=_TIME, ylabel=r'$d\Delta M/d\tau$', title='instantaneous signal rate', draw=_drawRate,
                     keys=[('-', r'$d\Delta M/d\tau$', None), (':', 'settling time', None)]),
    'outerPe':  dict(xlabel=_TIME, ylabel=r'$P_e$', title='outer qubit excited-state probability', draw=_drawPair('outerPe'), keys=_PAIRKEYS),
    'outerCoh': dict(xlabel=_TIME, ylabel=r'$|\rho_{eg}|$', title='outer qubit coherence', draw=_drawPair('outerCoh'), keys=_PAIRKEYS),
    'innerPe':  dict(xlabel=_TIME, ylabel=r'$P_e$', title='inner qubit excited-state probability', draw=_drawPair('innerPe'), keys=_PAIRKEYS),
    'innerCoh': dict(xlabel=_TIME, ylabel=r'$|\rho_{eg}|$', title='inner qubit coherence', draw=_drawPair('innerCoh'), keys=_PAIRKEYS),
    'photons':  dict(xlabel=_TIME, ylabel=r'$\langle a^\dagger a\rangle$', title='photon number', draw=_drawPair('photons'), keys=_PAIRKEYS),
}

CASE_PARAM_ORDER = ["omega_d", "omega_q", "omega_r", "omega_s", "beta", "g", "gd", "theta_q", "theta_s", "C", "S",
                    "kappac", "kappa", "Gamma_1s", "Gamma_phis", "Gamma_2s", "Gamma_1t", "Gamma_phit", "Gamma_2t"]


def _saveFigure(fig, outputDir, name, formats=('pdf', 'png')):
    os.makedirs(outputDir, exist_ok=True)
    for ext in formats:
        fig.savefig(os.path.join(outputDir, f"{name}.{ext}"), dpi=200 if ext == 'png' else 300)
    print(f"saved figure: {os.path.abspath(os.path.join(outputDir, name))}.{{{','.join(formats)}}}")


def writeCases(filename, cases):
    """Text file with the settings and parameters of every case."""
    with open(filename, 'w') as f:
        for c in cases:
            f.write(f"## {c['label']}\n")
            f.write(f"init = {_initLabel(c['init'])}, Ncav = {c['Ncav']}, tMax = {c['tMax']}, phi = {c['phi']:.4f}, "
                    f"tau_m = {c['tauM']:.5g}, noise included = {c['noiseIncluded']}\n")
            for k in CASE_PARAM_ORDER:
                if k in c['params']:
                    f.write(f"  {k} = {c['params'][k]}\n")
            f.write("\n")


def compareCases(cases, panels=('snr', 'signal', 'noise'), name='comparison', xscale='linear', logy=(), ncols=None,
                 panelSize=(5.8, 4.6), outputDir='compareCases', show=False, formats=('pdf', 'png')):
    """
    Overlays one or several cases in a grid of panels and saves it to outputDir/name.pdf and .png (settings in name.txt).
    Every panel has its own legend: coloured entries identify the cases, and the line-style key (solid / dashed / dotted)
    says what each style means in that panel.

    Parameters:
        cases: a case or a list of cases from runCase / runCases / scanCases / compareInitialStates / ...
        panels: any of 'snr', 'exponent', 'signal', 'means', 'noise', 'rate',
                'outerPe', 'outerCoh', 'innerPe', 'innerCoh', 'photons'   (see PANELS).
        xscale ('linear' or 'log'): time axis; 'log' shows the early-time power laws and the long-time plateau at once.
        logy (iterable of panel names): panels with a logarithmic y axis.
    """
    if isinstance(cases, dict):
        cases = [cases]
    unknown = [pn for pn in panels if pn not in PANELS]
    if unknown:
        raise KeyError(f"unknown panels {unknown}; available: {list(PANELS)}")
    ncols = ncols or min(3, len(panels))
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panelSize[0] * ncols, panelSize[1] * nrows), squeeze=False)
    colors = plt.get_cmap('tab10').colors
    for k, pn in enumerate(panels):
        ax = axes[k // ncols][k % ncols]
        spec = PANELS[pn]
        for ci, c in enumerate(cases):
            spec['draw'](ax, c, colors[ci % len(colors)], ci == 0)
        ax.set_xlabel(spec['xlabel'])
        ax.set_ylabel(spec['ylabel'])
        ax.set_title(spec['title'], fontsize=13)
        ax.set_xscale(xscale)
        if pn in logy:
            ax.set_yscale('log')
        _legend(ax, cases, colors, spec['keys'])
    for k in range(len(panels), nrows * ncols):
        axes[k // ncols][k % ncols].axis('off')
    fig.tight_layout()
    if outputDir:
        _saveFigure(fig, outputDir, name, formats)
        writeCases(os.path.join(outputDir, f"{name}.txt"), cases)
    _finish(fig)
    return cases


def _expandInits(inits):
    """A group name ('basic', 'qubit', 'cavity', 'entangled'), one initial state (name or dict) or a list of them."""
    if isinstance(inits, str):
        return INIT_GROUPS[inits] if inits in INIT_GROUPS else (inits,)
    if isinstance(inits, dict):
        return (inits,)
    return tuple(inits)


def compareInitialStates(params, inits=('vacuum', 'steady'), beta=None, panels=('snr', 'exponent', 'signal', 'noise'),
                         name=None, **kw):
    """
    Bullet 1: how does the initial state of the detector change the early-time behaviour?
    Expectation (weak drive): starting in the steady state there are no transients, signal ~ tau and noise ~ sqrt(tau),
    i.e. SNR ~ sqrt(tau) (local exponent 0.5) from the beginning.

    Parameters:
        inits: a list of initial states, or the name of a group in INIT_GROUPS:
                 'basic'      vacuum, steady, qubit_excited
                 'qubit'      vacuum, qubit_excited, qubit_plus, qubit_plus_i, qubit_mixed, steady
                 'cavity'     vacuum, cavity_fock1, cavity_superposition, cavity_coherent, cavity_thermal,
                              coherent_steady, steady
                 'entangled'  vacuum, jc_plus, jc_minus, steady
               Entries are names from INIT_STATES or dicts for custom states, e.g.
                 dict(label='alpha=2, qubit +', cavity=('coherent', 2.0), qubit=('bloch', np.pi/2, 0.0))
                 dict(label='|0,e>+i|1,g>', ket={(0, 'e'): 1, (1, 'g'): 1j})
        beta: override the drive amplitude (e.g. 0.1 for weak drive).
        name: file name (default 'initialStates', or 'initialStates_<group>' for a group).
        kw -> runCase (tMax, tRes, Ncav, ...).
    """
    group = inits if isinstance(inits, str) and inits in INIT_GROUPS else None
    name = name or ('initialStates' if group is None else f'initialStates_{group}')
    p = dict(params)
    if beta is not None:
        p['beta'] = beta
    cases = runCases(p, [dict(label=f"init = {_initLabel(i)}", init=i) for i in _expandInits(inits)], **kw)
    return compareCases(cases, panels=panels, name=name)


def plotDynamicsGrid(cases, name='timeEvolution', xscale='linear', outputDir='compareCases'):
    """
    Time evolution of the relevant operators for one or several cases (colour = case). Left / right column: the outer
    qubit (the measured system) starts in |g> / |e>. Every axis has its own legend.
        row 1  outer qubit: P_e (solid), P_g (dashed), coherence |rho_eg| (dotted)
        row 2  inner qubit (detector qubit; cavity and outer qubit traced out): P_e, P_g, |rho_eg|
        row 3  the same inner qubit, but only P_e and |rho_eg| (zoom: P_e is small for weak drive)
        row 4  cavity: <n> = <a^dag a> (solid) and the coherent part |<a>|^2 (dashed)
        row 5  signal: left, the homodyne signal rate <X>_j = 2 sqrt(kappac) Re(e^{-i phi}<a>_j) for |g> (solid),
               |e> (dashed) and their difference (dotted); right, the integrated signal <M>_j and Delta M
    """
    if isinstance(cases, dict):
        cases = [cases]
    if any(c['dynamics'] is None for c in cases):
        raise ValueError("these cases were run with dynamics=False")
    fig, axes = plt.subplots(5, 2, figsize=(12.5, 20), squeeze=False)
    colors = plt.get_cmap('tab10').colors
    start = [r'outer qubit starts in $|g\rangle$', r'outer qubit starts in $|e\rangle$']
    rows = [
        ('outer qubit', 'probability / coherence',
         [('-', r'$P_e$', None), ('--', r'$P_g$', None), (':', r'coherence $|\rho_{eg}|$', None)]),
        ('inner qubit (cavity and outer qubit traced out)', 'probability / coherence',
         [('-', r'$P_e$', None), ('--', r'$P_g$', None), (':', r'coherence $|\rho_{eg}|$', None)]),
        ('inner qubit, zoom', r'$P_e$, $|\rho_{eg}|$',
         [('-', r'$P_e$', None), (':', r'coherence $|\rho_{eg}|$', None)]),
        ('cavity', 'photons',
         [('-', r'$\langle n\rangle=\langle a^\dagger a\rangle$', None), ('--', r'$|\langle a\rangle|^2$ (coherent part)', None)]),
    ]
    for ci, c in enumerate(cases):
        col, t, dyn = colors[ci % len(colors)], c['tList'], c['dynamics']
        kc, ph = c['params']['kappac'], c['phi']
        for j in (0, 1):
            ax = axes[0][j]
            ax.plot(t, dyn['outerPe'][j], color=col, ls='-')
            ax.plot(t, dyn['outerPg'][j], color=col, ls='--')
            ax.plot(t, dyn['outerCoh'][j], color=col, ls=':')
            ax = axes[1][j]
            ax.plot(t, dyn['innerPe'][j], color=col, ls='-')
            ax.plot(t, dyn['innerPg'][j], color=col, ls='--')
            ax.plot(t, dyn['innerCoh'][j], color=col, ls=':')
            ax = axes[2][j]
            ax.plot(t, dyn['innerPe'][j], color=col, ls='-')
            ax.plot(t, dyn['innerCoh'][j], color=col, ls=':')
            ax = axes[3][j]
            ax.plot(t, dyn['photons'][j], color=col, ls='-')
            ax.plot(t, np.abs(c['aExp'][j]) ** 2, color=col, ls='--')
        X = [2 * np.sqrt(kc) * np.real(np.exp(-1j * ph) * c['aExp'][j]) for j in (0, 1)]
        ax = axes[4][0]
        ax.plot(t, X[0], color=col, ls='-')
        ax.plot(t, X[1], color=col, ls='--')
        ax.plot(t, X[1] - X[0], color=col, ls=':')
        ax = axes[4][1]
        ax.plot(t, c['M0'], color=col, ls='-')
        ax.plot(t, c['M1'], color=col, ls='--')
        ax.plot(t, c['dM'], color=col, ls=':')
    for r, (title, ylabel, keys) in enumerate(rows):
        axes[r][0].set_ylabel(ylabel)
        for j in (0, 1):
            axes[r][j].set_title(f"{title}\n{start[j]}", fontsize=11)
            _legend(axes[r][j], cases, colors, keys)
    axes[4][0].set_title('homodyne signal rate', fontsize=11)
    axes[4][0].set_ylabel(r'$\langle X\rangle=d\langle M\rangle/d\tau$')
    _legend(axes[4][0], cases, colors, [('-', rf'$\langle X\rangle$, outer qubit {_G}', None),
                                        ('--', rf'$\langle X\rangle$, outer qubit {_E}', None),
                                        (':', r'difference $e-g$', None)])
    axes[4][1].set_title('integrated signal', fontsize=11)
    axes[4][1].set_ylabel(r'$\langle M\rangle$')
    _legend(axes[4][1], cases, colors, [('-', rf'$\langle M\rangle$, outer qubit {_G}', None),
                                        ('--', rf'$\langle M\rangle$, outer qubit {_E}', None),
                                        (':', r'$\Delta M$', None)])
    for ax in axes.ravel():
        ax.set_xscale(xscale)
    for ax in axes.ravel():
        ax.set_xlabel(r'time $t$ ($=\tau$ for the signal)')
    fig.tight_layout()
    _saveFigure(fig, outputDir, name)
    writeCases(os.path.join(outputDir, f"{name}.txt"), cases)
    _finish(fig)
    return cases


def plotTimeEvolution(params, inits=('vacuum',), tMax=60, tRes=400, name='timeEvolution', xscale='linear',
                      noise=False, **kw):
    """
    Bullets 2 and 5: time evolution out to long times of P(e), P(g) and the coherences of the outer qubit and of the
    inner qubit (cavity and outer qubit traced out), the photon number, and the homodyne signal, for the outer qubit
    starting in |g> and in |e>. `inits` is one initial state or several (compared in one figure), see initialStates.
    noise=False (default) skips the correlators, which makes long runs cheap (the SNR is then shot-noise limited).
    Note: if S = 0 and Gamma_1t = 0 the outer qubit is conserved (P_e stays at 0 / 1); use theta_s != 0 or
    Gamma_1t > 0 to see it evolve.
    """
    inits = _expandInits(inits)
    cases = runCases(params, [dict(label=f"init = {_initLabel(i)}", init=i) for i in inits], tMax=tMax, tRes=tRes, noise=noise,
                     dynamics=True, **kw)
    plotDynamicsGrid(cases, name=name, xscale=xscale)
    return cases


def plotSignalNoise(params, init='vacuum', tMax=10, tRes=200, name='signalNoise',
                    panels=('means', 'signal', 'noise', 'snr'), xscale='linear', **kw):
    """Bullet 4: signal <M>_g, <M>_e, |Delta M| and noise sigma_g, sigma_e separately as functions of tau (plus the SNR)."""
    case = runCase(params, label=f"init = {_initLabel(init)}", init=init, tMax=tMax, tRes=tRes, dynamics=False, **kw)
    printCaseSummary(case)
    compareCases(case, panels=panels, name=name, xscale=xscale)
    return case


LADDER_ORDER = [
    ('internal loss kappa',   ['kappa']),
    ('inner dephasing',       ['Gamma_phis']),
    ('inner relaxation',      ['Gamma_1s']),
    ('outer dephasing',       ['Gamma_phit']),
    ('outer relaxation',      ['Gamma_1t']),
    ('inner mixing theta_q',  ['theta_q']),
    ('outer mixing theta_s',  ['theta_s']),
]


def parameterLadder(params, order=None):
    """
    Bullet 6: list of (label, params) that starts from a minimal model and adds one ingredient of the full model at a
    time (cumulatively). Minimal model: all frequencies, g, gd, beta, kappac of `params`, but no internal cavity loss
    (kappa = kappac), no qubit decoherence (all Gamma = 0) and no qubit mixing (theta = 0, so C = 1, S = 0: a pure
    dispersive coupling gd tz sz and no flip-flop). Stages that would not change anything are skipped.
    `order` is a list of (label, [keys]) like LADDER_ORDER.
    """
    order = LADDER_ORDER if order is None else order
    full = withDerived(params)
    cur = dict(full)
    cur.update(kappa=full['kappac'], Gamma_1s=0.0, Gamma_phis=0.0, Gamma_1t=0.0, Gamma_phit=0.0,
               theta_q=0.0, theta_s=0.0)
    stages = [('minimal', withDerived(cur))]
    for label, keys in order:
        if all(cur[k] == full[k] for k in keys):
            continue
        cur = dict(cur)
        for k in keys:
            cur[k] = full[k]
        stages.append(('+ ' + label, withDerived(cur)))
    return stages


def compareLadder(params, order=None, panels=('snr', 'signal', 'noise'), name='ladder', **kw):
    """Runs and overlays every stage of parameterLadder (kw -> runCase, e.g. init='steady', Ncav=6, tMax=10)."""
    stages = parameterLadder(params, order)
    cases = runCases(params, [dict(label=lab, params=p) for lab, p in stages], **kw)
    return compareCases(cases, panels=panels, name=name)


def analyzeTimescales(params, Ncav=6, name='timescales', plot=True, nShow=8, outputDir='compareCases'):
    """
    Bullet 3: which timescales does the problem have?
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
    ops = getOperators(Ncav)
    L = buildLiouvillian(fullHamiltonian(p, ops), makeCollapseOps(p, ops), dense=True)
    lam = la.eigvals(L)
    order = np.argsort(-lam.real)
    lam = lam[order]
    gamma, omega = -lam.real, lam.imag
    zero = gamma < 1e-9
    nZero = int(zero.sum())

    Delta_r, Delta_q, Delta_s = getDetunings(p, 'none', None)
    bare = [('kappa (cavity decay)', p['kappa']), ('Gamma_1s (inner T1 rate)', p['Gamma_1s']),
            ('Gamma_2s (inner T2 rate)', p['Gamma_2s']), ('Gamma_1t (outer T1 rate)', p['Gamma_1t']),
            ('Gamma_2t (outer T2 rate)', p['Gamma_2t']), ('|Delta_r|', abs(Delta_r)), ('|Delta_q|', abs(Delta_q)),
            ('|Delta_s|', abs(Delta_s)), ('g', p['g']), ('gd', p['gd']),
            ('2 gd C (qubit shift per outer state)', 2 * abs(p['gd'] * p['C'])), ('gd S (flip-flop)', abs(p['gd'] * p['S'])),
            ('sqrt(kappac) beta (drive)', np.sqrt(p['kappac']) * abs(p['beta']))]
    print(f"--- Timescales (Ncav = {Ncav}) ---")
    print("bare scales (rates and frequencies in the units of the parameters):")
    for lab, v in bare:
        print(f"   {lab:40s} {v:10.4g}   (1/x = {'inf' if v == 0 else f'{1 / v:.4g}'})")
    print(f"zero modes: {nZero}  (1 = unique steady state; more = conserved quantities / degenerate steady states)")
    nonzero = np.nonzero(~zero)[0]
    print(f"slowest {nShow} non-zero modes:  decay rate gamma, frequency omega, 1/gamma")
    slow = nonzero[np.argsort(gamma[nonzero])][:nShow]
    for i in slow:
        print(f"   gamma = {gamma[i]:10.4g}   omega = {omega[i]:10.4g}   1/gamma = {1 / gamma[i]:10.4g}")
    gammaSlow = float(gamma[slow[0]]) if len(slow) else np.nan

    rateCut = 2 * (p['kappa'] + p['Gamma_1s'] + 2 * p['Gamma_phis'] + p['Gamma_1t'] + 2 * p['Gamma_phit'] + 1e-12)
    relevant = (gamma > 1e-9) & (gamma <= rateCut)
    omegaMax = float(np.max(np.abs(omega[relevant]))) if relevant.any() else float(np.max(np.abs(omega)))
    tMaxSug = 5.0 / gammaSlow if np.isfinite(gammaSlow) else np.nan
    dtSug = 0.25 / omegaMax if omegaMax > 0 else np.nan
    tResSug = int(np.clip(np.ceil(tMaxSug / dtSug) + 1, 50, 2000)) if np.isfinite(tMaxSug * dtSug) else None
    print(f"suggestion: tMax ~ 5/gamma_slowest = {tMaxSug:.4g};  dt <~ 0.25/omega_max = {dtSug:.4g} "
          f"(omega_max = {omegaMax:.4g} among modes with gamma <= {rateCut:.3g})  ->  tRes ~ {tResSug}")
    print("(with noise=True the n x n correlators limit tRes to ~1500; use noise=False for longer runs)")

    if plot:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(omega[~zero], np.maximum(gamma[~zero], 1e-6), s=12, alpha=0.7, label='all non-zero modes')
        if len(slow):
            ax.scatter(omega[slow], gamma[slow], s=30, color='r', label=f'{len(slow)} slowest modes')
        ax.legend(fontsize=11)
        ax.set_yscale('log')
        ax.set_xlabel(r'oscillation frequency $\omega=\mathrm{Im}\,\lambda$')
        ax.set_ylabel(r'decay rate $\gamma=-\mathrm{Re}\,\lambda$')
        ax.set_title(r'Liouvillian spectrum', fontsize=14)
        fig.tight_layout()
        _saveFigure(fig, outputDir, name)
        _finish(fig)
    return dict(lam=lam, gammaSlowest=gammaSlow, nZeroModes=nZero, omegaMax=omegaMax,
                suggestedTMax=tMaxSug, suggestedTRes=tResSug)


##############################################################################
## Reference implementation with QuTiP (slow; kept only to validate the code above)
##############################################################################

def CalculateC_qutip(params, tList, phi, rho0='ground', sweep='none'):
    p = withDerived(params)
    c_ops = makeCollapseOps(p)

    initRhoState = initialDensityMatrix(rho0)

    if sweep == 'none':
        Delta_r, Delta_q, Delta_s = getDetunings(p, sweep, None)

        H = Hamiltonian(Delta_r, Delta_q, Delta_s, p)

        aT_at = qt.correlation_2op_2t(H, initRhoState, tList, tList, c_ops, a, a)
        adT_at = qt.correlation_2op_2t(H, initRhoState, tList, tList, c_ops, ad, a)
        #adt_aT = qt.correlation_2op_2t(H, initRhoState, tList, tList, c_ops, ad, a, reverse=True)
        #adt_adT = qt.correlation_2op_2t(H, initRhoState, tList, tList, c_ops, ad, ad, reverse=True)
        adt_aT = np.conj(adT_at)
        adt_adT = np.conj(aT_at)

        aVals = qt.mesolve(H, initRhoState, tList, c_ops, e_ops=[a]).expect[0]

        X = 2 * np.real(np.exp(-1j * phi) * aVals)

        n = len(tList)                                  # Matrix Looks like:    X X X X 
        prod = np.zeros((n, n))                         #                       X X X 0
        for i in range(n):                              #                       X X 0 0
            prod[i, : n - i] = X[i] * X[i:]             #                       X 0 0 0 

        return np.exp(-2j*phi) * aT_at + adT_at + adt_aT + np.exp(2j*phi) * adt_adT - prod


def calculateSNR_qutip(params, phi, tMax, tRes):
    p = withDerived(params)

    tList = np.linspace(0, tMax, tRes)

    densityList, expectList, sweepInfo = MEsolve(p, rho0='ground', tMax=tMax, tRes=tRes, e_ops=[a])
    groundExpectA = [expectList[0], sweepInfo[2]]

    densityList, expectList, sweepInfo = MEsolve(p, rho0='excited', tMax=tMax, tRes=tRes, e_ops=[a])
    excitedExpectA = [expectList[0], sweepInfo[2]]

    groundExpectM = expectationM(tList, groundExpectA, phi, p)
    excitedExpectM = expectationM(tList, excitedExpectA, phi, p)
    diffExpectM = np.abs(excitedExpectM - groundExpectM)

    Cground = CalculateC_qutip(p, tList, phi, rho0='ground')
    Cexcited = CalculateC_qutip(p, tList, phi, rho0='excited')

    stdGround = np.sqrt(variance(p, Cground, tList))
    stdExcited = np.sqrt(variance(p, Cexcited, tList))

    snr = np.zeros_like(tList)
    snr[1:] = np.real(diffExpectM[1:] / (stdGround[1:] + stdExcited[1:]))

    return snr, tList


def compareWithQutip(params, phi=0.3, tMax=8, tRes=20, method='sparse'):
    """
    Checks the new code (method='sparse' or 'eig') against the QuTiP reference on a small grid (this is slow because of
    qt.correlation_2op_2t, so keep tRes small). Prints the largest deviations; they should be at the level of
    the QuTiP solver tolerance (~1e-6 or better).
    """
    p = withDerived(params)
    data = regressionData(p, tMax, tRes, method=method)
    tList = data['tList']
    n = len(tList)
    ii, kk = np.indices((n, n))
    valid = (ii + kk) < n

    for j, label in enumerate(('ground', 'excited')):
        Cq = np.real(CalculateC_qutip(p, tList, phi, rho0=label))
        Cn = 2 * np.real(np.exp(-2j * phi) * data['Caa'][j]) + 2 * np.real(data['Cada'][j])
        print(f"{label}: max |C_qutip - C_eig| = {np.max(np.abs(Cq - Cn)[valid]):.2e}  "
              f"(max |C| = {np.max(np.abs(Cq[valid])):.2e})")

    snrQ, _ = calculateSNR_qutip(p, phi, tMax, tRes)
    snrE, _ = calculateSNR(p, phi, tMax, tRes, method=method)
    print(f"max |SNR_qutip - SNR_eig| = {np.max(np.abs(snrQ - snrE)):.2e}  (max SNR = {np.max(snrE):.3g})")


##############################################################################
## Parameters: edit these. Everything below the function definitions uses them.
##############################################################################
# all frequencies are in the RWA
params = {
    "omega_r": 0,    # frequency of the cavity
    "omega_q": 0,    # frequency of the inner qubit
    "omega_s": 2,    # frequency of the outer qubit
    "omega_d": 0,    # frequency of the drive

    "beta": 0.5,    # coherent drive amplitude

    "g": 20,          # light-matter coupling strength between the cavity and inner qubit
    "gd": 40,         # coupling strength between inner and outer qubit

    "theta_q": 0.2,  # mixing angle of the inner qubit
    "theta_s": 0.0,  # mixing angle of the outer qubit

    "kappac": 1,   # cavity coupling rate to the transmission line
    "kappa": 1,      # total cavity decay rate

    "Gamma_1s": 0.1,    # relaxation rate of inner qubit
    "Gamma_phis": 0.2,  # dephasing rate of inner qubit

    "Gamma_1t": 0.0,   # relaxation rate of outer qubit
    "Gamma_phit": 0.2,  # dephasing rate of outer qubit
}
# C, S, Gamma_2s and Gamma_2t are derived automatically (see withDerived),
# and the dissipators are rebuilt from these values inside each function.



## Running calculations
if __name__ == '__main__':   # the guard is needed for nJobs > 1 on Windows/macOS
    startTime = time.time()
    print("Starting the calculations...")

    # Switch the studies on/off. Everything below writes its figures to the folder `compareCases`.
    # The v4 tools take Ncav (cavity truncation): weak drive needs very few photons, so Ncav = 6 is fast.
    # Use the DEFAULT params for a strong-drive run and `weak` for the weak-drive studies.
    RUN = dict(
        timescales=False,       # bullet 3: Liouvillian spectrum, bare scales, suggested tMax and dt
        initialStates=False,    # bullet 1: vacuum vs steady-state start of the detector
        initialStatesMore=False,  # bullet 1 (extra): superposition / mixed / coherent / entangled starts of the detector
        timeEvolution=False,    # bullets 2, 5: P(e/g), coherences, <n>, signal (long times)
        signalNoise=False,      # bullet 4: signal and noise separately vs tau
        driveStrength=False,    # compare weak -> strong drive (any parameter: see scanCases)
        ladder=False,           # bullet 6: minimal model, then add ingredients one at a time
        snrSingle=False,       # the old SNR(tau) plot (with shot-noise reference), now with init / Ncav
    )
    weak = dict(params, beta=0.1)
    NC = 10
    tMax = 20
    tRes = 2000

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
        # custom states: any dict, see INIT_PRESETS. Mix names and dicts freely:
        # compareInitialStates(params, inits=['vacuum', 'qubit_plus',
        #                      dict(label='alpha=2 and qubit +', cavity=('coherent', 2.0), qubit=('bloch', np.pi/2, 0.0)),
        #                      dict(label='|0,e>+i|1,g>', ket={(0, 'e'): 1, (1, 'g'): 1j})],
        #                      tMax=tMax, tRes=tRes, Ncav=NC, name='initialStatesCustom')
        # how the superposition evolves in time (populations, coherences, <n>, signal):
        plotTimeEvolution(params, inits=('vacuum', 'qubit_plus', 'jc_plus'), tMax=tMax, tRes=tRes, Ncav=NC,
                          name='timeEvolutionSuperpositions')

    if RUN['timeEvolution']:
        # long run without the correlators (cheap). Vacuum start vs steady-state start in one figure:
        plotTimeEvolution(params, inits=('vacuum', 'steady'), tMax=tMax, tRes=tRes, Ncav=NC, name='timeEvolution')
        # With theta_s != 0 (flip-flop S) and Gamma_1t > 0 the outer qubit itself evolves, so P_e(t) of the
        # measured system is non-trivial:
        mixed = dict(params, theta_s=0.3, Gamma_1t=0.00)
        plotTimeEvolution(mixed, inits=('vacuum',), tMax=tMax, tRes=tRes, Ncav=NC, name='timeEvolutionOuterDecay')

    if RUN['signalNoise']:
        plotSignalNoise(params, init='steady', tMax=tMax, tRes=tRes, Ncav=NC)

    if RUN['driveStrength']:
        cases = scanCases(params, 'beta', [0.05, 0.1, 0.3, 1.0], init='steady', tMax=tMax, tRes=tRes, Ncav=10)
        compareCases(cases, panels=('snr', 'signal', 'noise', 'photons'), name='driveStrength')

    if RUN['ladder']:
        compareLadder(params, init='steady', tMax=tMax, tRes=tRes, Ncav=NC)

    if RUN['snrSingle']:
        # SNR(tau) at one point; phi='auto' optimizes the homodyne phase (use phi=0 for a fixed phase)
        calculateSNRPlot(params, sweep=['none'], phi='auto', tMax=tMax, tRes=tRes, init='steady', Ncav=NC)

    # 1D sweep: where is the measurement time shortest as a function of the drive frequency?
    #calculateSNRPlot(params, sweep=['omegad', -50, 50, 101], tMax=tMax, tRes=tRes, nJobs=4)

    # 2D sweep: any key of `params` can be swept, e.g. drive frequency and the qubit-qubit coupling
    #calculateSNRPlot(params, sweep=['g', 0.5, 10, 20], sweep2=['gd', 8, 15, 20], tMax=tMax, tRes=tRes, nJobs=4)
    # logarithmic spacing: sweep=['beta', 0.1, 10, 30, 'log']

    # Check against the (slow) QuTiP implementation on a small grid:
    compareWithQutip(params, phi=1.57, tMax=20, tRes=100)

    endTime = time.time()
    timeDifference = endTime - startTime
    minutes = timeDifference // 60
    seconds = timeDifference % 60
    print("Finished.")
    print(f"Time taken: {int(minutes)} m {int(seconds)} s")
    if SHOW_FIGURES:
        plt.show()      # shows all figures made in this run (close the windows to end the script)

    # density = calculateSteadyState(params, sweep=['omegad', -10, 10, 250])
    # calculateMeasurementRate(density, params)
    # calculateReflectionCompare(density, params)



## Look at :
## Early Time behavior
## No rotating wave approximation