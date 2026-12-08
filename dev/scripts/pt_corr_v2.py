from collections.abc import Iterable
from types import NoneType

import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.interpolate import CubicSpline, PchipInterpolator

from geff._docs.docs_pt import DOCS
from geff.bgtypes import BGSystem, Constant
from geff.mbm import GaugeSpec
from geff.utility.mode import approximate_conformal_time

__doc__ = DOCS["module"]


def _pm(x: float) -> str:
    """Helicity label '+' or '-'."""
    return "+" if x > 0 else "-"


class GaugeModeInterpolator:
    r"""
    Interpolates the gauge-field mode functions $\sqrt{2p}\,A_\mu(s,p)$ and $\sqrt{2/p}\,a(s)\dot{A}_\mu(s,p)$ of a
    `GaugeSpec` to arbitrary momenta $p$.

    Only the time dependence of a mode function enters the induced tensor power spectrum: a constant phase per
    momentum drops out of $|\int \mathrm{d}s\,(\dots)|^2$. The modes stored by `geff.mbm` carry such a phase,
    $e^{-ip\eta(t_{\rm init})}$ with $p\,\eta(t_{\rm init})\gg1$, so the phases of neighbouring grid modes are unrelated,
    and interpolating the phase in $p$ is meaningless unless the phase is constant in time.

    Each grid mode is therefore multiplied by $e^{-i\varphi_{\rm ref}(p)}\,e^{ip[\eta(s)-\eta(s_{\rm ref})]}$. Here
    $s_{\rm ref}(p)$ is the time of horizon crossing, $p=a(s_{\rm ref})H(s_{\rm ref})$ (or the last time for modes that never
    cross), $\varphi_{\rm ref}$ the phase of the mode at $s_{\rm ref}$, and the second factor removes the vacuum rotation
    relative to $s_{\rm ref}$. The result depends smoothly on $\ln p$ at fixed $s$. Its logarithmic modulus and its phase,
    unwrapped along $p$, are interpolated with PCHIP, and the rotation is restored exactly at the requested momentum.
    The returned mode functions have the correct time dependence up to a constant phase per momentum.

    The differences $\eta(s)-\eta(s_{\rm ref})$ are integrated directly in $e$-folds, which avoids the loss of precision of
    $p\,\eta$ for $p\,\eta\sim10^{28}$.
    """

    def __init__(self, spec: GaugeSpec, H: np.ndarray, helicities):
        r"""
        Prepare the interpolation.

        Parameters
        ----------
        spec : GaugeSpec
            the gauge-field mode functions
        H : NDArray
            the Hubble rate (numerical units) on the time grid of `spec`
        helicities : iterable of int
            the gauge-field helicities ($\pm1$) for which interpolants are prepared

        """
        N = np.asarray(spec["N"], dtype=float)
        p = np.asarray(spec["k"], dtype=float)

        self.lp = np.log(p)
        self.pmin = float(p.min())
        self.N = N

        # log(aH), made non-decreasing for the inversion p = aH
        self._lnaH = np.maximum.accumulate(N + np.log(H))

        self.eta = approximate_conformal_time(
            N, H, deg=1
        )  # np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]) + e[-1]/H[-1]
        self._leta = np.log(-self.eta)

        self._coef = {}
        for h in helicities:
            sfx = "p" if h > 0 else "m"
            A = np.asarray(spec["A" + sfx])
            dA = np.asarray(spec["dA" + sfx])
            fac = self._reference_factor(self.lp, A)
            At, dAt = A * fac, dA * fac
            self._coef[h] = [
                PchipInterpolator(self.lp, y, axis=0).c  # shape (4, n_p - 1, n_N)
                for y in (
                    np.log(np.abs(At)),
                    np.unwrap(np.angle(At), axis=0),
                    np.log(np.abs(dAt)),
                    np.unwrap(np.angle(dAt), axis=0),
                )
            ]

    def _tref(self, logp: np.ndarray) -> np.ndarray:
        r"""$e$-folds of horizon crossing $p = aH$ (the last time for modes that never cross)."""
        return np.interp(logp, self._lnaH, self.N, right=self.N[-1])

    def _eta_at(self, Nq: np.ndarray) -> np.ndarray:
        return -np.exp(np.interp(Nq, self.N, self._leta))

    def _rotation(self, logp: np.ndarray, cols: slice = slice(None)) -> np.ndarray:
        r"""$e^{ip[\eta(s)-\eta(s_{\rm ref})]}$ for momenta `logp` and the time columns `cols`, shape (m, n_cols)."""
        eta = self.eta[cols]
        return np.exp(logp)[:, None] * (
            eta[None, :] - self._eta_at(self._tref(logp))[:, None]
        )

    def _reference_factor(self, logp: np.ndarray, A: np.ndarray) -> np.ndarray:
        r"""$e^{-i\varphi_{\rm ref}}\,e^{ip[\eta(s)-\eta(s_{\rm ref})]}$ for the grid modes $A$ (shape (m, n_N))."""
        Nr = self._tref(logp)
        j1 = np.clip(np.searchsorted(self.N, Nr), 1, len(self.N) - 1)
        j0 = j1 - 1
        w = (Nr - self.N[j0]) / (self.N[j1] - self.N[j0])
        r = np.arange(len(logp))
        a0, a1 = A[r, j0], A[r, j1]
        phref = np.angle(a0) + w * np.angle(
            a1 * np.conj(a0)
        )  # phase unwrapped locally in time
        return np.exp(-1j * phref)[:, None] * np.exp(1j * self._rotation(logp))

    def _ppoly(self, c: np.ndarray, logp: np.ndarray, cols: slice) -> np.ndarray:
        i = np.clip(np.searchsorted(self.lp, logp) - 1, 0, len(self.lp) - 2)
        x = (logp - self.lp[i])[:, None]
        cc = c[:, i, cols]
        return ((cc[0] * x + cc[1]) * x + cc[2]) * x + cc[3]

    def __call__(self, h: int, logp: np.ndarray, cols: slice = slice(None)):
        r"""
        Mode functions at the momenta $p = e^{\rm logp}$.

        Parameters
        ----------
        h : int
            gauge-field helicity $\pm1$
        logp : NDArray
            $\ln p$, shape (m,)
        cols : slice
            the time indices of the `GaugeSpec` to return

        Returns
        -------
        A : NDArray
            $\sqrt{2p}\,A_h(s,p)$, shape (m, n_cols), up to a constant phase per momentum
        dA : NDArray
            $\sqrt{2/p}\,a(s)\dot{A}_h(s,p)$ with the same constant phase
        """
        lm, ph, dlm, dph = self._coef[h]
        back = self._rotation(logp, cols)

        absA = self._ppoly(lm, logp, cols)
        phA = self._ppoly(ph, logp, cols) - back
        absdA = self._ppoly(dlm, logp, cols)
        phdA = self._ppoly(dph, logp, cols) - back

        return np.exp(absA + 1j * phA), np.exp(absdA + 1j * phdA)


class OldInterpolator:
    def __init__(self, spec: GaugeSpec, helicities):
        self.lp = np.log(spec["k"])
        self.pmin = float(spec["k"].min())
        self._coef = {}
        for h in helicities:
            sfx = "p" if h > 0 else "m"
            At = np.asarray(spec["A" + sfx])
            dAt = np.asarray(spec["dA" + sfx])
            self._coef[h] = [
                PchipInterpolator(self.lp, y, axis=0).c  # shape (4, n_p - 1, n_N)
                for y in (
                    np.log(np.abs(At)),
                    np.unwrap(np.angle(At), axis=0),
                    np.log(np.abs(dAt)),
                    np.unwrap(np.angle(dAt), axis=0),
                )
            ]

    def _ppoly(self, c: np.ndarray, logp: np.ndarray, cols: slice) -> np.ndarray:
        i = np.clip(np.searchsorted(self.lp, logp) - 1, 0, len(self.lp) - 2)
        x = (logp - self.lp[i])[:, None]
        cc = c[:, i, cols]
        return ((cc[0] * x + cc[1]) * x + cc[2]) * x + cc[3]

    def __call__(self, h: int, logp: np.ndarray, cols: slice = slice(None)):
        lm, ph, dlm, dph = self._coef[h]
        absA = self._ppoly(lm, logp, cols)
        phA = self._ppoly(ph, logp, cols)
        absdA = self._ppoly(dlm, logp, cols)
        phdA = self._ppoly(dph, logp, cols)
        return np.exp(absA + 1j * phA), np.exp(absdA + 1j * phdA)


class WrongInterpolator:
    def __init__(self, spec: GaugeSpec, helicities):
        self.lp = np.log(spec["k"])
        self.pmin = float(spec["k"].min())
        self._coef = {}
        for h in helicities:
            sfx = "p" if h > 0 else "m"
            At = np.asarray(spec["A" + sfx])
            dAt = np.asarray(spec["dA" + sfx])
            self._coef[h] = [
                PchipInterpolator(self.lp, y, axis=0).c  # shape (4, n_p - 1, n_N)
                for y in (
                    np.abs(At),
                    np.arccos(At.real / abs(At)),
                    np.abs(dAt),
                    np.arccos(dAt.real / abs(dAt)),
                )
            ]

    def _ppoly(self, c: np.ndarray, logp: np.ndarray, cols: slice) -> np.ndarray:
        i = np.clip(np.searchsorted(self.lp, logp) - 1, 0, len(self.lp) - 2)
        x = (logp - self.lp[i])[:, None]
        cc = c[:, i, cols]
        return ((cc[0] * x + cc[1]) * x + cc[2]) * x + cc[3]

    def __call__(self, h: int, logp: np.ndarray, cols: slice = slice(None)):
        lm, ph, dlm, dph = self._coef[h]
        absA = self._ppoly(lm, logp, cols)
        phA = self._ppoly(ph, logp, cols)
        absdA = self._ppoly(dlm, logp, cols)
        phdA = self._ppoly(dph, logp, cols)
        return absA * np.exp(1j * phA), absdA * np.exp(1j * phdA)


class PowSpecT:
    r"""
    A class used to compute the tensor power spectrum including vacuum and gauge-field induced contributions.

    These main method of this module is `compute_pt`, which computes both the vacuum and gauge-field induced contribution
      to the tensor power spectrum, $\mathcal{P}_{T,\lambda}^{\mathrm{vac}}$ and $\mathcal{P}_{T,\lambda}^{\mathrm{ind}}$.

    Results are internally computed using numerical units, but are returned in physical units.
    """

    def __init__(self, insys: BGSystem, interpolator="new"):
        """
        Initialise the class from a GEF solution.

        Parameters
        ----------
        insys : BGSystem
            the GEF solution.
        """
        # Set GEF results to Hubble units.
        sys = BGSystem.from_system(insys, True)
        sys.units = False

        self.interpolator = interpolator

        # import the background evolution
        N = sys.N.value
        a = np.exp(N)
        H = sys.H.value

        self._omega = sys.omega

        # Set the range of modes
        self.maxk = max(a * H)
        self.mink = 1e4

        # Define Useful quantities

        self._t = sys.t.value
        self._N = N
        self._H = H
        self._xi = sys.xi.value

        # define interpolated quantities as needed
        self._af = CubicSpline(self._t, a)
        if isinstance(self._H, Constant):
            self._Hf = lambda t: self._H
        else:
            self._Hf = CubicSpline(self._t, H)
        self._HN = CubicSpline(self._N, self._H)
        self._khN = CubicSpline(N, sys.kh)

        # Obtain eta as a functio of time for phases
        def deta(t, y):
            return 1 / self._af(t)

        soleta = solve_ivp(
            deta, [min(self._t), max(self._t)], np.array([0]), t_eval=self._t
        )

        self._etaf = CubicSpline(self._t, soleta.y[0, :])

    def compute_pt(
        self,
        nmodes: int,
        spec: GaugeSpec,
        FastGW: bool = True,
        atols: tuple[float, float] = (1e-3, 1e-20),
        rtols: tuple[float, float] = (1e-4, 1e-4),
        momgrid: int = 100,
        k: np.ndarray | NoneType = None,
    ) -> tuple[np.ndarray, dict]:
        r"""
        Compute the full tensor power spectrum.

        The gauge-field mode functions $A_\mu(t,k)$ are taken from `spec`.
        The power spectrum is evaluated for `nmodes` log-spaced momenta $k \in [10^{4}a(0)H(0), 10 a(t_{\rm max}) H(t_{\rm max})]$,
        or for the momenta `k`, at the end of the time grid of `spec`.

        The induced contributions are returned per tensor helicity $\lambda$ and gauge-field channel,
        `PT[f"ind{lambda},{mu nu}"]` with `mu nu` in `"++"`, `"+-"`, `"--"`. The channel `"+-"` contains both orderings,
        $(\mu_1,\mu_2) = (+,-)$ and $(-,+)$, which are equal. The total is
        `PT["tot"] = PT["vac"] + 0.5*sum(PT[f"ind{lambda},{mu nu}"])`, i.e.
        $\mathcal{P}_T = \mathcal{P}_T^{\rm vac} + \frac12\sum_\lambda\mathcal{P}_{T,\lambda}^{\rm ind}$.

        Parameters
        ----------
        nmodes : int
            the number of momenta (ignored if `k` is given)
        spec : GaugeSpec
            the gauge-field mode functions
        FastGW : bool
            If `True`, only the channel of the gauge-field helicity amplified at the initial time
            (the sign of $\xi(t_0)$) is computed
        atols : list
            absolute tolerance for `compute_homogeneous` (index 0) and `compute_green` (index 1)
        rtols : list
            relative tolerance for `compute_homogeneous` (index 0) and `compute_green` (index 1)
        momgrid : int
            passed to `compute_ptind`
        k : NDArray or None
            momenta in the same (physical) units as the returned `ks`; if `None`, `nmodes` log-spaced momenta are used

        Returns
        -------
        ks : NDArray
            the momenta $k$
        PT : dict
            a dictionary containing all contributions to the tensor power spectrum and its total.
        """

        if k is None:
            k = np.logspace(np.log10(self.mink), np.log10(10 * self.maxk), nmodes)
        else:
            k = np.atleast_1d(np.asarray(k, dtype=float)) / self._omega
        ks, tstarts = self._find_tinit_bd(k, mode="k")

        Ngrid = np.asarray(spec["N"])
        tgrid = np.asarray(spec["t"])

        indend = int(np.argmin(abs(Ngrid - max(self._N))))

        sign = 1 if np.sign(self._xi[0]) >= 0 else -1
        if FastGW:
            channels = [(sign, sign)]
        else:
            # (-,+) equals (+,-) (exchange p <-> q, B -> -B on a symmetric grid) and is not recomputed
            channels = [(1, 1), (1, -1), (-1, -1)]

        if self.interpolator == "old":
            interp_spec = OldInterpolator(
                spec, helicities={h for c in channels for h in c}
            )
        elif self.interpolator == "wrong":
            interp_spec = WrongInterpolator(
                spec, helicities={h for c in channels for h in c}
            )
        else:
            interp_spec = GaugeModeInterpolator(
                spec, self._HN(Ngrid), helicities={h for c in channels for h in c}
            )

        indkeys = [f"ind{g},{mu}" for g in ("+", "-") for mu in ("++", "+-", "--")]
        PT = {key: np.zeros(len(ks)) for key in ["tot", "vac"] + indkeys}

        for i, k in enumerate(ks):
            tstart = tstarts[i]

            if k > 10 ** (5 / 2) * self.maxk:
                continue

            uk, _ = self.compute_homogeneous(
                k, tstart, tgrid, atol=atols[0], rtol=rtols[0]
            )
            Green = self.compute_green(
                k, uk, tstart, tgrid, indend, atol=atols[1], rtol=rtols[1]
            )

            PT["vac"][i] = self.compute_ptvac(k, uk[indend])

            Pind = self.compute_ptind(
                k, indend, Green, interp_spec, Ngrid, channels, momgrid
            )
            for (lgrav, l1, l2), val in Pind.items():
                PT[f"ind{_pm(lgrav)},{_pm(l1)}{_pm(l2)}"][i] += (
                    val if l1 == l2 else 2 * val
                )

        PT["tot"] = PT["vac"] + 0.5 * sum(PT[key] for key in indkeys)

        # this returns k with units restored. Needs to be matched by omega_GW
        return ks * self._omega, PT

    def compute_homogeneous(
        self,
        k: float,
        tvac: float,
        teval: np.ndarray | NoneType,
        atol: float = 1e-3,
        rtol: float = 1e-4,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Compute the evolution of a vacuum mode starting from Bunch&ndash;Davies vacuum.

        For a mode $u_0(t,k)$ with momentum $k$, initialise in Bunch&ndash;Davies when $k = 10^{5/2} a(t_{\rm vac})H(t_{\rm vac})$.
        Its evolution is obtained by solving `tensor_mode_eq` using `scipy.integrate.solve_ivp`.

        Parameters
        ----------
        k : float
           the momentum $k$.
        tvac : float
            the initial time, $t_{\rm init}$
        teval : NDArray or None
            time coordinates $t$ of $u_0(t,k)$ (`None`: same as class input `sys`)
        atol : float
            the absolute tolerance for `solve_ivp`
        rtol : float
            the relative tolerance for `solve_ivp`

        Returns
        -------
        u : NDArray
            the vacuum tensor modes, $\sqrt{2k}u(t, k)$
        duk : NDArray
            the derivative of the vacuum tensor modes, $a\sqrt{2/k}\dot{u}(t, k)$
        """

        if teval is None or len(teval) == 0:
            teval = self._t
        tend = max(teval)

        # conformal time needed for relative phases
        eta = self._etaf(teval)

        istart = 0
        while teval[istart] < tvac:
            istart += 1

        # define the ODE for the GW modes
        def ode(t, y):
            return self.tensor_mode_eq(y, k, self._Hf(t), self._af(t))

        # Initialise the modes in Bunch Davies
        Zini = np.array([1, -(10 ** (-5 / 2)), 0, -1])

        sol = solve_ivp(
            ode,
            [tvac, tend],
            Zini,
            t_eval=teval[istart:],
            method="RK45",
            atol=atol,
            rtol=rtol,
        )
        if not (sol.success):
            print("Something went wrong")

        # the mode was in vacuum before tvac
        vac = list(np.exp(-1j * eta[:istart] * k))
        dvac = list(-1j * np.exp(-1j * eta[:istart] * k))

        # Create an array tracking a modes evolution from Bunch Davies to late times. Ensure equal length arrays for every mode k
        uk = np.array(
            vac + list((sol.y[0, :] + 1j * sol.y[2, :]) * np.exp(-1j * k * eta[istart]))
        ) / self._af(teval)
        duk = np.array(
            dvac
            + list((sol.y[1, :] + 1j * sol.y[3, :]) * np.exp(-1j * k * eta[istart]))
        ) / self._af(teval)

        return uk, duk

    @staticmethod
    def tensor_mode_eq(y: np.ndarray, k: float, H: float, a: float) -> np.ndarray:
        r"""
        Mode equation for vacuum tensor modes.

        Parameters
        ----------
        y : NDArray
            the vacuum tensor mode and its derivatives.
            $a \sqrt{2k} u_0(t,k)$ and $ a^2\sqrt{2/k} \dot{u}_0(t, k)$
        k : float
            comoving momentum $k$
        H : float
            Hubble rate, $H(t)$
        a : float
            scale factor, $a(t)$

        Returns
        -------
        dydt : NDArray
            an array of time derivatives of y

        """
        dydt = np.zeros(y.shape)

        # real
        dydt[0] = H * y[0] + k / a * y[1]
        dydt[1] = -H * y[1] - k / a * y[0]

        # imaginary
        dydt[2] = H * y[2] + k / a * y[3]
        dydt[3] = -H * y[3] - k / a * y[2]

        return dydt

    def compute_green(
        self,
        k: float,
        uk: np.ndarray,
        tvac: float,
        teval: np.ndarray | NoneType,
        ind: int,
        atol: float = 1e-30,
        rtol: float = 1e-4,
    ) -> np.ndarray:
        r"""
        Compute the evolution of the Green function $G_k(t',t)$ for fixed $t'$.

        The evolution is obtained by solving `green_ode` from $t=t'$ backwards until $t_{\rm vac}$, defined through $k = 10^{5/2} a(t_{\rm end})H(t_{\rm vac})$.
        From $t_{\rm end}$ onwards, the Green function is instead computed from the mode $u_0(t, k)$. The method uses `scipy.integrate.solve_ivp`.

        Parameters
        ----------
        k : float
           the momentum $k$.
        uk : NDArray
            the mode function $u_0(t,k)$
        tvac : float
            the final time, $t_{\rm vac}$
        teval : NDArray or None
            time coordinates $t$ of $G_k(t',t)$ (`None`: same as class input `sys`)
        ind : int
            index of teval corresponding to $t'$
        atol : float
            the absolute tolerance for `solve_ivp`
        rtol : float
            the relative tolerance for `solve_ivp`

        Return
        ------
        GreenN : NDArray
            the Green function $-k G_k(t', t)$
        """
        if teval is None or len(teval) == 0:
            teval = self._t

        istart = 0
        while teval[istart] < tvac:
            istart += 1

        # G(k, t, t) = 0 by definition
        Aini = np.array([0, 1])

        # Solve the EoM for G backwards in time starting from G(k, t, t)
        def Aode(t, y):
            return -self.green_ode(y, k, self._Hf(-t), self._af(-t))

        solA = solve_ivp(
            Aode,
            [-teval[ind], -tvac],
            Aini,
            t_eval=-teval[istart : ind + 1][::-1],
            method="RK45",
            atol=atol,
            rtol=rtol,
        )

        # For numerical stability, only solve the EoM for the Green function until t' = tvac. Afterwards, compute it directly from the vacuum modes.
        GreenN = np.zeros(teval.shape)
        GreenN[istart : ind + 1] = solA.y[0, :][::-1]
        GreenN[:istart] = ((uk[ind].conjugate() * uk).imag * self._af(teval) ** 2)[
            :istart
        ]

        return GreenN

    @staticmethod
    def green_ode(y: np.ndarray, k: float, H: float, a: float) -> np.ndarray:
        r"""
        Evolve the re-scaled Green function for tensor modes in time.

        The re-scaled Green function is
        $$B_{t'}^k(t) = 2 k a(t)^2 \operatorname{Im} \left[ u_0^*(t', k) \, u_0(t,k) \right] = k G_k(t', t) \,.$$

        whose ODE is coupled to

        $$C_{t'}^k(t) = 2 a(t)^3 \operatorname{Im} \left[ u_0^*(t', k) \, {\dot{u}_0}(t,k) \right] \,.$$

        Parameters
        ----------
        y : NDArray
            the functions B and C
        k : float
            comoving momentum $k$
        H : float
            Hubble rate, $H(t)$
        a : float
            scale factor, $a(t)$

        Returns
        -------
        dydt : NDArray
            an array of time derivatives of A

        """
        dydt = np.zeros(y.shape)
        dydt[0] = 2 * H * y[0] + k / a * y[1]
        dydt[1] = -k / a * y[0]
        return dydt

    def _find_tinit_bd(
        self, init: np.ndarray, mode: str = "k"
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Determines the pair of $k$ and $t$ satisfying $k = 10^(5/2)a(t)H(t)$.

        Depending on `mode`, `init` may be a time coordinate (`mode='t'`), $e$-folds (`mode='N'`) or momentum (`mode='k'`).

        Parameters
        ----------
        init : array
            the input array (t, N, or k)
        mode : str
            indicate the type of `init`

        Returns
        -------
        ks : NDarray
            an array of momenta
        tstart : NDarray
            an array of times

        Raises
        ------
        KeyError
            if `mode` is not 't, 'k' or 'N'
        """

        pwr = 5 / 2

        t = self._t

        def logkH(t):
            return np.log(self._af(t) * self._Hf(t))

        if mode == "t":
            tstart = init
            logks = logkH(tstart)
            ks = 10 ** (pwr) * np.exp(logks)

        elif mode == "k":
            ks = init

            tstart = []
            for k in ks:
                ttmp = self._t[
                    min(
                        np.searchsorted(
                            10 ** (pwr) * np.exp(logkH(self._t)), k, "right"
                        ),
                        len(self._t) - 1,
                    )
                ]
                tstart.append(ttmp)
            tstart = np.array(tstart)

        elif mode == "N":
            tstart = CubicSpline(self._N, t)(init)
            ks = 10**pwr * np.exp(logkH(tstart))

        else:
            raise KeyError("'mode' must be 't', 'k' or 'N'")

        return ks, tstart

    def compute_ptvac(self, k: np.ndarray, uk: np.ndarray) -> np.ndarray:
        r"""
        Compute the vacuum power spectrum, $\mathcal{P}_{T,\lambda}^{\mathrm{vac}}(t,k)$.

        Parameters
        ----------
        k : NDArray
            momentum, $k$
        uk : NDArray
            vacuum tensor mode $u_0(t,k)$

        Return
        ------
        PTvac : NDArray
            the vacuum tensor power spectrum
        """
        PTvac = 2 * (k * self._omega) ** 2 / (np.pi**2) * abs(uk) ** 2
        return PTvac

    def compute_ptind(
        self,
        k: float,
        ind: int,
        GreenN: np.ndarray,
        interp_modes: GaugeModeInterpolator,
        Ngrid: np.ndarray,
        channels: Iterable[tuple[int, int]] = ((1, 1), (1, -1), (-1, 1), (-1, -1)),
        momgrid: int = 100,
    ) -> dict:
        r"""
        Compute the gauge-field induced power spectrum, $\mathcal{P}_{T,\lambda}^{\mathrm{ind}}(t,k)$, by channel.

        With $p = k(A+B)$, $q = |\bm{k}-\bm{p}| = k(A-B)$, $\hat{\bm{k}}\cdot\hat{\bm{p}} = \frac{1+4AB}{2(A+B)}$,
        $\hat{\bm{k}}\cdot\hat{\bm{q}} = \frac{1-4AB}{2(A-B)}$ and $\mathrm{d}^3p = 4\pi k\,pq\,\mathrm{d}A\,\mathrm{d}B$, the
        contribution of the gauge-field helicities $\mu_1$ (at $p$) and $\mu_2$ (at $q$) to the formula of the module
        documentation is
        $$\mathcal{P}^{\mathrm{ind}}_{T,\lambda,\mu_1\mu_2}(t,k) = \frac{k^6}{16\pi^4M_{\rm P}^4}\int_{1/2}^{\infty}\!\mathrm{d}A
            \int_{-1/2}^{1/2}\!\mathrm{d}B\,(A^2-B^2)^2\big(1+\lambda\mu_1\,\hat{\bm{k}}\cdot\hat{\bm{p}}\big)^2
            \big(1+\lambda\mu_2\,\hat{\bm{k}}\cdot\hat{\bm{q}}\big)^2\,|J_{\mu_1\mu_2}|^2\,,$$
        $$J_{\mu_1\mu_2} = \int\!\mathrm{d}N\,\frac{kG_k(t,s)}{a^3H}\Big[\hat{A}'_{\mu_1}(s,p)\hat{A}'_{\mu_2}(s,q)
            + \mu_1\mu_2\,\hat{A}_{\mu_1}(s,p)\hat{A}_{\mu_2}(s,q)\Big]\,\Theta\big(k_{\rm h}(s)-\max(p,q)\big)\,,$$
        with $\hat{A} = \sqrt{2p}\,A$ and $\hat{A}' = \sqrt{2/p}\,a\dot{A}$. The $A$ integral uses `momgrid` points log-spaced in
        $A-\frac12$ (trapezoidal rule), the $B$ integral `momgrid` Gauss&ndash;Legendre nodes, and the time integral the
        trapezoidal rule on `Ngrid` up to `Ngrid[ind]`. Momenta are limited to $p, q\in[p_{\rm min}, k_{\rm h}(t)]$, with
        $p_{\rm min}$ the smallest momentum of the mode-function grid.

        Parameters
        ----------
        k : float
            momentum $k$ (numerical units)
        ind : integer
            the power spectrum is computed at $t$ corresponding to `Ngrid[ind]`
        GreenN : NDArray
            the Green function $kG_k(t, s)$ with $s$ corresponding to `Ngrid`
        modes : GaugeModeInterpolator
            the gauge-field mode functions
        Ngrid : NDArray
            $e$-folds $\log a$ of the time grid of the mode functions
        channels : iterable of tuple
            the pairs $(\mu_1, \mu_2)$ to compute; both orderings of a mixed pair must be listed to obtain its full contribution
        momgrid : int
            the grid size for the momentum integrals.

        Returns
        -------
        PTind : dict
            $\mathcal{P}^{\mathrm{ind}}_{T,\lambda,\mu_1\mu_2}$ with keys $(\lambda, \mu_1, \mu_2)$, $\lambda=\pm1$
        """
        kh = self._khN(Ngrid)
        khmax = np.maximum.accumulate(kh)
        cutUV = kh[ind] / k
        cutIR = interp_modes.pmin / k

        out = {(lgrav, l1, l2): 0.0 for lgrav in (1, -1) for (l1, l2) in channels}

        ulow = np.log(max(max(0.5, cutIR) - 0.5, 1e-4))
        if cutUV - 0.5 <= np.exp(ulow):
            return out
        us = np.linspace(ulow, np.log(cutUV - 0.5), momgrid)

        # trapezoidal weights in N up to Ngrid[ind], times 1/(a^3 H)
        n = ind + 1
        wN = np.zeros(len(Ngrid))
        dN = np.diff(Ngrid[:n])
        wN[: n - 1] += dN / 2
        wN[1:n] += dN / 2
        Gw = GreenN * wN / (np.exp(3 * Ngrid) * self._HN(Ngrid))

        xg, wg = np.polynomial.legendre.leggauss(momgrid)
        helicities = {h for c in channels for h in c}
        acc = {key: np.zeros(momgrid) for key in out}

        for iA, u in enumerate(us):
            A = 0.5 + np.exp(u)
            Bmax = min(0.5, A - cutIR, cutUV - A)
            if Bmax <= 0:
                continue
            B, wB = Bmax * xg, Bmax * wg
            logp, logq = np.log(k * (A + B)), np.log(k * (A - B))

            # max(p, q) >= kA: no pair of this row is active before k_h(s) reaches kA
            n0 = min(int(np.searchsorted(khmax, k * A)), ind)
            cols = slice(n0, ind + 1)
            mask = np.maximum(A + B, A - B)[:, None] * k < kh[None, cols]

            Ap, Aq = {}, {}
            for h in helicities:
                Ap[h] = interp_modes(h, logp, cols)
                Aq[h] = interp_modes(h, logq, cols)

            cp = (1 + 4 * A * B) / (2 * (A + B))
            cq = (1 - 4 * A * B) / (2 * (A - B))
            jac = (A**2 - B**2) ** 2

            for l1, l2 in channels:
                A1, dA1 = Ap[l1]
                A2, dA2 = Aq[l2]
                J = np.sum(
                    np.where(mask, dA1 * dA2 + l1 * l2 * A1 * A2, 0) * Gw[None, cols],
                    axis=1,
                )
                J2 = jac * np.abs(J) ** 2
                for lgrav in (1, -1):
                    pol = (1 + lgrav * l1 * cp) ** 2 * (1 + lgrav * l2 * cq) ** 2
                    acc[(lgrav, l1, l2)][iA] = np.sum(wB * pol * J2)

        pref = k**6 * self._omega**4 / (16 * np.pi**4)
        return {key: pref * trapezoid(v * np.exp(us), us) for key, v in acc.items()}
