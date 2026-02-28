import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.integrate import solve_ivp, trapezoid

from geff._docs.docs_pt import DOCS
from geff.mbm import GaugeSpec
from geff.bgtypes import BGSystem, Constant

from typing import Tuple
from types import NoneType

__doc__ = DOCS["module"]

class PowSpecS:
    r"""
    A class used to compute the tensor power spectrum including vacuum and gauge-field induced contributions.

    These main method of this module is `compute_pt`, which computes both the vacuum and gauge-field induced contribution
      to the tensor power spectrum, $\mathcal{P}_{T,\lambda}^{\mathrm{vac}}$ and $\mathcal{P}_{T,\lambda}^{\mathrm{ind}}$.

    Results are internally computed using numerical units, but are returned in physical units.
    """
    def __init__(self, insys : BGSystem, naive=True, new=True):
        """
        Initialise the class from a GEF solution.

        Parameters
        ----------
        insys : BGSystem
            the GEF solution.
        """

        if not(new):
            
            self.time_integral = self.time_integral_oldsource

        #Set GEF results to Hubble units.
        sys = BGSystem.from_system(insys, True)
        sys.units = False

        self.store_auxiliaries(sys, naive)
        self.compute_fixed()
        
        #import the background evolution
        N = sys.N.value
        a = np.exp(N)
        H = sys.H.value

        self._omega = sys.omega
            
        #Set the range of modes
        self.maxk = max(a*H)
        self.mink = 1e4

        #Define Useful quantities

        self._t = sys.t.value
        self._N = N
        self._H = H
        self._xi= sys.xi.value

        #define interpolated quantities as needed
        self._af = CubicSpline(self._t, a)
        if isinstance(self._H, Constant):
            self._Hf = lambda t: self._H
        else:
            self._Hf = CubicSpline(self._t, H)
        self._HN = CubicSpline(self._N, self._H)
        self._xiN = CubicSpline(self._N, self._xi)
        self._khN = CubicSpline(N, sys.kh)

        self._zf = CubicSpline(self._t, a*sys.dphi.value/H)
        
        self._dampf = CubicSpline(self._t, self.zdot)

        #Obtain eta as a functio of time for phases
        def deta(t, y): return 1/self._af(t)
        
        soleta = solve_ivp(deta, [min(self._t), max(self._t)], np.array([0]), t_eval=self._t)

        self._etaf = CubicSpline(self._t, soleta.y[0,:])
        return
    
    def compute_ps(self, nmodes : int, spec : GaugeSpec, Nval=None, FastSpec : bool=True,
                    atols : list=[1e-3,1e-20], rtols : list=[1e-4,1e-4], momgrid : int=100
                    ) -> Tuple[np.ndarray,dict]:
        r"""
        Compute the full tensor power spectrum.

        The method lodes data on gauge modes $A_\lambda(t,k)$ from a file indicated by `mbm_file`.
        The power spectrum is evaluated fpr `nmodes` log-spaced momenta $k \in [10^{4}a(0)H(0), 10 a(t_{\rm max}) H(t_{\rm max})]$

        Parameters
        ----------
        nmodes : NDArray
            the number of momenta
        ModePath : str
            path to a file containing gauge-field mode functions
        FastGW : bool
            If `True`, only the expected dominant contributions to $\mathcal{P}_{T,\lambda}^{\mathrm{ind}}$ are computed
        atols : list
            absolute tolerance for `compute_homogeneous` (index 0) and `compute_green` (index 1)
        rtols : list
            relative tolerance for `compute_homogeneous` (index 0) and `compute_green` (index 1)
        momgrid : int
            passed to `compute_psind`
        
        Returns
        -------
        ks : NDArray
            the momenta $k$
        PT : dict
            a dictionary containing all contributions to the tensor power spectrum and its total.
        """

        k = np.logspace(np.log10(self.mink), np.log10(10*self.maxk), nmodes)
        ks, tstarts = self._find_tinit_bd(k, mode="k")
        
        Ngrid = spec["N"]
        tgrid = spec["t"]
        pgrid = spec["k"]

        GaugeModes = {"+":(spec["Ap"], spec["dAp"]), "-":(spec["Am"], spec["dAm"])}
        
        if Nval is None:
            indend = np.argmin(abs(Ngrid-max(self._N)))
            khend = self.maxk
        else:
            if min(Ngrid) < Nval < max(Ngrid):
                indend = np.argmin(abs(Ngrid-Nval))
                khend = np.exp(Nval)*self._HN(Ngrid)[indend]

            else:
                raise Exception("Nval is outside the limits of Ngrid")


        PS = {"tot":[], "vac":[], "ind++":[], "ind+-":[], "ind--":[]}#, "ind-,++":[], "ind-,+-":[], "ind-,--":[]}

        gaugepols=[(("+",1),("+",1)),
                    (("+",1),("-",-1)),
                        (("-",-1),("-",-1))]

        sign = np.sign(self._xi[0])

        for i, k in enumerate(ks):
            tstart = tstarts[i]

            if k > 10**(5/2)*khend:
                for key in PS.keys():
                    PS[key].append(0)
            else:
                uk, _, delta = self.compute_homogeneous(k, tstart, tgrid, atol=atols[0], rtol=rtols[0])
                Green = self.compute_green(k, uk, delta, tstart, tgrid, indend, atol=atols[1], rtol=rtols[1])
                
                PS["vac"].append(self.compute_psvac(k, uk[indend]))

                for mu in gaugepols:

                    Ax = GaugeModes[mu[0][0]][0]
                    dAx = GaugeModes[mu[0][0]][1]
                    lx = mu[0][1]
                    Ay = GaugeModes[mu[1][0]][0]
                    dAy = GaugeModes[mu[1][0]][1]
                    ly = mu[1][1]

                    if FastSpec and (lx != sign or ly != sign):
                        PS[f"ind{mu[0][0]}{mu[1][0]}"].append(0.)
                    else:
                        PS[f"ind{mu[0][0]}{mu[1][0]}"].append(
                            self.compute_psind(k, Ngrid, indend, Green, pgrid, lx, Ax, dAx, ly, Ay, dAy, momgrid) )

        PS["tot"] = np.zeros(ks.shape)
        for key in PS.keys():
            PS[key] = np.array(PS[key])
            if ("+" in key) or ("-" in key):
                PS["tot"] += PS[key]
            elif key=="vac":
                PS["tot"] += PS[key]

        #this returns k with units restored. Needs to be matched by omega_GW
        return ks*self._omega, PS
    
    def compute_homogeneous(self, k : float, tvac : float, teval : np.ndarray|NoneType, atol : float=1e-3, rtol : float=1e-4) -> Tuple[np.ndarray, np.ndarray]:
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

        if len(teval)==0:
            teval = self._t
        tend = max(teval)

        #conformal time needed for relative phases
        eta = self._etaf(teval)

        istart = 0
        while teval[istart]<tvac:
            istart+=1

        pcoeff, qcoeff, _, _, _, _ = self.get_coefficients(k)

        p = CubicSpline(self._t, pcoeff)
        q = CubicSpline(self._t, qcoeff)
        
        #define the ODE for the GW modes
        def ode(t, y): return self.scalar_mode_eq( y, k, p(t), q(t), self._af(t) )

        dDelta = lambda t, y: - p(t) / self._af(t)
        
        soldelta = solve_ivp(dDelta, [teval[0], tend], np.array([0]), t_eval=teval, method="RK45", atol=1e-8, rtol=1e-8)
        if not(soldelta.success):
            print("Delta: something went wrong")

        Delta = np.exp(soldelta.y[0,:].astype(float))
        
        #Initialise the modes in Bunch Davies
        Zini = np.array([1, 0, 0, -1])#np.array([1, -10**(-5/2), 0, -1])

        sol = solve_ivp(ode, [tvac, tend], Zini, t_eval=teval[istart:], method="RK45", atol=atol, rtol=rtol)
        if not(sol.success):
            print("Something went wrong")

        #the mode was in vacuum before tvac
        vac = list( np.exp(-1j*eta[:istart]*k) )
        dvac = list( -1j*np.exp(-1j*eta[:istart]*k) )

        #Create an array tracking a modes evolution from Bunch Davies to late times. Ensure equal length arrays for every mode k
        uk = np.array( vac + list( (sol.y[0,:] + 1j*sol.y[2,:])*np.exp(-1j*k*eta[istart]) ) )*np.sqrt(Delta)/self._zf(teval[0])#self._af(teval)
        duk = np.array( dvac + list( (sol.y[1,:] + 1j*sol.y[3,:])*np.exp(-1j*k*eta[istart]) ) )*np.sqrt(Delta)/self._zf(teval[0])

        return uk, duk, Delta
    
    @staticmethod
    def scalar_mode_eq(y : np.ndarray, k : float, p : float, q : float, a : float) -> np.ndarray:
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

        #real
        dydt[0] = (p/2*y[0] + k*y[1])/a
        dydt[1] = ( -p/2*y[1] - q/k*y[0] )/a

        #imaginary
        dydt[2] = (p/2*y[2] + k*y[3])/a
        dydt[3] = ( -p/2*y[3] - q/k*y[2] )/a

        return dydt
    
    def compute_green(self, k : float, uk : np.ndarray, Delta, tvac : float, teval : np.ndarray|NoneType, ind : int, atol : float=1e-30, rtol : float=1e-4) -> np.ndarray:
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
        if len(teval)==0:
            teval = self._t
            
        istart = 0
        while teval[istart]<tvac:
            istart+=1

        # G(k, t, t) = 0 by definition
        Aini = np.array([0, 1])

        pcoeff, qcoeff, _, _, _, _ = self.get_coefficients(k)

        p = CubicSpline(self._t, pcoeff)
        q = CubicSpline(self._t, qcoeff)

        # Solve the EoM for G backwards in time starting from G(k, t, t)
        def Aode(t, y): return -self.green_ode(y, k, p(-t), q(-t), self._af(-t))
        solA = solve_ivp(Aode, [-teval[ind], -tvac], Aini, t_eval=-teval[istart:ind+1][::-1],
                         method="RK45", atol=atol, rtol=rtol)

        #For numerical stability, only solve the EoM for the Green function until t' = tvac. Afterwards, compute it directly from the vacuum modes.
        GreenN = np.zeros(teval.shape)
        GreenN[istart:ind+1] = solA.y[0,:][::-1]
        #GreenN[:istart] = -((uk[ind].conjugate()*uk).imag/(Delta*self._zf(teval[0])**2))[:istart]
        GreenN[:istart] = -((uk[ind].conjugate()*uk).imag*self._zf(teval[0])**2/(Delta))[:istart]

        return GreenN
    
    @staticmethod
    def green_ode(y : np.ndarray, k : float, p : float, q : float, a : float) -> np.ndarray:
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
        dydt[0] =(p*y[0] + k*y[1])/a
        dydt[1] = -q/(k*a)*y[0]
        return dydt

    
    def _find_tinit_bd(self, init : np.ndarray, mode : str="k") -> Tuple[np.ndarray, np.ndarray]:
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

        pwr = 5/2

        t = self._t
        def logkH(t): return np.log(self._af(t)*self._Hf(t))
        if mode=="t":
            tstart = init
            logks = logkH(tstart)
            ks = 10**(pwr)*np.exp(logks)

        elif mode=="k":
            ks = init

            tstart = []
            for k in ks:
                ttmp  = self._t[np.searchsorted(10**(pwr)*np.exp(logkH(self._t)), k, "right")]
                tstart.append(ttmp)
            tstart = np.array(tstart)

        elif mode=="N":
            tstart = CubicSpline(self._N, t)(init)
            ks = 10**pwr*np.exp(logkH(tstart))

        else:
            raise KeyError("'mode' must be 't', 'k' or 'N'")

        return ks, tstart
        
    def compute_psvac(self, k : np.ndarray, uk : np.ndarray) -> np.ndarray:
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
        PTvac = (k*self._omega)**2/(2 * np.pi )**2 * abs(uk)**2
        return PTvac

    def compute_psind(self, k : float, Ngrid : np.ndarray, ind: int, GreenN : np.ndarray, pgrid : np.ndarray,
                                l1 : float, A1 : np.ndarray, dA1 : np.ndarray, l2 : float, A2 : np.ndarray, dA2 : np.ndarray,
                                momgrid : int=100) -> float:
        r"""
        Compute the vacuum power spectrum, $\mathcal{P}_{T,\lambda}^{\mathrm{vac}}(t,k)$.

        The integral is computed by integrating over the inner integral over the gauge-mode functions $A_\mu(s,p)$ using `scipy.integrate.trapezoid`.
        The external momentum integrals are also computed using `scipy.integrate.trapezoid` on a grid of momenta momgrid x momgrid. The mode functions
        are interpolated over momentum to match this grid.

        Parameters
        ----------
        k : float
            momentum $k$
        lgrav : NDArray
            helicity $\lambda$
        Ngrid : NDArray
            $e$-folds $\log a$
        ind : integer
            the power spectrum is computed at $t$ corresponding to `Ngrid[ind]`
        GreenN : NDArray
            the Green function $kG_k(t, s)$ with $s$ corresponding to `Ngrid`
        pgrid : NDArray
            momenta $p$ for the mode functions $A_\mu(s,p)$
        l1, l2 : float
            the gauge-field helicities $\mu_1$, $\mu_2$
        A1, A2 : float
            the gauge-field mode functions $\sqrt{2k} A_{\mu_1, \mu_2}(s, p)$
        dA1, dA2 : float
            the gauge-field mode function derivatives $a(s)\sqrt{2/k} \dot{A}_{\mu_1, \mu_2}(s, p)$
        momgrid : int
            the grid size for the momentum integrals.

        Returns
        -------
        PTind : float
            the gauge-field induced tensor power spectrum
        """

        cutUV = self._khN(Ngrid[ind])/k
        cutIR = min(pgrid)/k
        _, _, rv, rrho, r1pi, r2pi = self.get_coefficients(k)
        rvec = np.array([rv, rrho, r1pi, r2pi, self.rE2, self.rEB])
        rvec = CubicSpline(self._N, rvec.T)(Ngrid).T
        HN = self._HN(Ngrid)
        xiN = self._xiN(Ngrid)

        logAs = np.linspace(np.log(max(0.5, cutIR)), np.log(cutUV), momgrid)

        Ax_rad = PchipInterpolator(np.log(pgrid), abs(A1))
        Ax_phase = PchipInterpolator(np.log(pgrid), np.arccos(A1.real/abs(A1)))
        
        dAx_rad = PchipInterpolator(np.log(pgrid), abs(dA1))
        dAx_phase = PchipInterpolator(np.log(pgrid), np.arccos(dA1.real/abs(dA1)))

        Ay_rad = PchipInterpolator(np.log(pgrid), abs(A2))
        Ay_phase = PchipInterpolator(np.log(pgrid), np.arccos(A2.real/abs(A2)))
        
        dAy_rad = PchipInterpolator(np.log(pgrid), abs(dA2))
        dAy_phase = PchipInterpolator(np.log(pgrid), np.arccos(dA2.real/abs(dA2)))

        def Afuncx(x): return Ax_rad(x)*np.exp(1j*Ax_phase(x))
        def dAfuncx(x): return dAx_rad(x)*np.exp(1j*dAx_phase(x))

        def Afuncy(x): return Ay_rad(x)*np.exp(1j*Ay_phase(x))
        def dAfuncy(x): return dAy_rad(x)*np.exp(1j*dAy_phase(x))

        IntOuter = []
        for logA in logAs:
            A = np.exp(logA)
            Blow = (cutIR - A)
            Bhigh = (A - cutIR)
            if Bhigh>0.5:
                Blow = (A - cutUV)
                Bhigh = (cutUV - A)
                if Bhigh>0.5:
                    Blow = -0.5
                    Bhigh = 0.5
            Bs = np.linspace(Blow, Bhigh, momgrid)[1:-1]

            IntInner = np.zeros(Bs.shape)

            for j, B in enumerate(Bs):
                Ax = Afuncx(np.log(k*(A+B)))
                dAx = dAfuncx(np.log(k*(A+B)))
                Ay = Afuncy(np.log(k*(A-B)))
                dAy = dAfuncy(np.log(k*(A-B)))

                mom = abs( (1 + l1*l2)*A**2 - (1 - l1*l2)*B**2 - l1*l2/2 )
                z = max(A+B,A-B)
                mask = np.where(z<self._khN(Ngrid)/k, 1, 0)

                val = self.time_integral(k, A, B, Ngrid, HN, xiN, rvec, l1, l2, Ax, dAx, Ay, dAy)*mask#(dAx*dAy + l1*l2*Ax*Ay)*mask*k/(np.exp(3*Ngrid)*HN)
                timeintegrand = GreenN*val*mom
            
                timeintre = trapezoid(timeintegrand[:ind].real, Ngrid[:ind])
                
                timeintim = trapezoid(timeintegrand[:ind].imag, Ngrid[:ind])
                
                IntInner[j] = (timeintre**2 + timeintim**2)*A

  
            IntOuter.append(trapezoid(IntInner, Bs))
        IntOuter = np.array(IntOuter)

        PTind = trapezoid(IntOuter, logAs) / (2**9*np.pi**4)*(self._omega)**4 #(k**4)?

        return PTind
    
    @staticmethod
    def time_integral(k, A, B, N, H, xi, rvec, lx, ly, Ax, dAx, Ay, dAy):
        a = np.exp(N)

        wx = dAx
        wy = dAy

        Gxy = wx*Ay*ly
        Gyx = wy*Ax*lx
        Exy = wx*wy
        Bxy = Ax*Ay*lx*ly

        K1 = -rvec[0,:]*((lx - ly)*A + (lx + ly)*B)*(Gxy - Gyx) #k^4/(aH)
        K2 = rvec[1,:]*(Exy + Bxy)*k # k

        momfac = -(1 - 6*( (1 - lx*ly)*A**2 + (1 + lx*ly)*B**2 ) )/2
        
        K3 = -rvec[2,:] * momfac * (Exy + Bxy)/k#k
        K4 = rvec[3,:] * momfac * ( 2*a*H/k*(Exy + Bxy) - 2*xi*H*a/k*(Gxy + Gyx) - ((lx - ly)*A + (lx + ly)*B)*(Gxy - Gyx) ) #k^2/(aH) or k

        K5 = 4*rvec[4,:]*k/(a**2)*Exy #0

        K6 = -2*rvec[5,:]*k/(a**2)*(Gxy + Gyx) #k
        
        L = K1 + K2 + K3 + K4 + K5 + K6
        
        return L*k**2 / (a**3*H)
    
    @staticmethod
    def time_integral_oldsource(k, A, B, N, H, xi, rvec, lx, ly, Ax, dAx, Ay, dAy):
        a = np.exp(N)

        wx = dAx
        wy = dAy

        Gxy = wx*Ay*ly
        Gyx = wy*Ax*lx

        K4 = rvec[3,:]* (xi*H*a/k*(Gxy + Gyx)) #k^2/(aH) or k

        K6 = -2*rvec[5,:]*k/(a**2)*(Gxy + Gyx) #k
        
        L =  K4 + K6
        
        return L*k**2 / (a**3*H)
    
    def store_auxiliaries(self, sys, naive):
        self.aux = {"a":sys.a.value,
                "H":sys.H.value,
                "dphi":sys.dphi.value,
                "Hdot":sys.Hdot.value,
                "dI2":sys.beta.value,
                "ddI2":0,
                "dV":sys.dV(sys.phi),
                "ddV":sys.dV(1.), #Hotfix
                "ddphi":sys.ddphi.value,
                "omega":sys.omega,
                "mu":sys.mu
                } 
        if naive:
            newkeys = {"E":0,
                        "B":0,
                        "EB":0,
                        "Edot":0,
                        "Bdot":0,
                        "EBdot":0,
                        "G1":0}
        else:
            newkeys = {"E":sys.E.value,
                        "B":sys.B.value,
                        "EB":-sys.G.value,
                        "Edot":sys.Edot.value,
                        "Bdot":sys.Bdot.value,
                        "EBdot":-sys.Gdot.value,
                        "G1":sys.G1.value}

        self.aux.update(newkeys)

        return
    
    def compute_fixed(self):
        I1 = 1
        dI1 = 0
        ddI1 = 0

        a = self.aux["a"]
        H = self.aux["H"]
        dphi = self.aux["dphi"]
        Hdot = self.aux["Hdot"]
        dI2 = self.aux["dI2"]
        ddI2 = self.aux["ddI2"]
        dV = self.aux["dV"]
        ddV = self.aux["ddV"]
        ddphi = self.aux["ddphi"]
        
        E = self.aux["E"]
        B = self.aux["B"]
        EB = self.aux["EB"]
        #G1 = self.aux["G1"]
        Edot = self.aux["Edot"]
        Bdot = self.aux["Bdot"]
        EBdot = self.aux["EBdot"]
        omega = self.aux["omega"]
        ratio = self.aux["omega"]/self.aux["mu"]

        self.M11 = 1
        self.M12 = -H/Hdot*dphi*ratio/(omega*2)
        
        prefac = ratio**3 * a * H/(Hdot**2)

        t1 = dphi**2/6 * (dI1*E + dI2*EB)
        t2 = 1/3*I1*(E+B)*( H*dphi + dV + 1/6*dI1*ratio**2*(E + B) )

        self.M22 = - prefac * (t1 + t2)
        
        self.c1v = -H/(Hdot*a*omega)
        
        prefac =  H/Hdot**2
        t1 = dphi * (dV - 1/3*ratio**2*(1/2*dI1*(E-B) + dI2*EB))
        t2 = -2/3*I1*(E+B)*H*ratio**2
        self.c2v = prefac * (t1 + t2)

        self.c1rho = 0
        self.c2rho = 2/3*H/(Hdot*a*omega)
        
        self.c1pi = 0
        
        #Derivatives of Factors (k-Indep)
        
        t1 = (ddphi - dV)*dphi
        t2 = 1/6 * ratio**2 * (dI1*dphi*(E+B) + I1*(Edot+Bdot) )
        d2Hdt2 = -(1/2)*(t1 + t2) - 3*H*Hdot
        self.d2Hdt2 = d2Hdt2

        s1 = ( H*dphi + dV + 1/6*dI1*ratio**2*(E+B) )
        s2 = (dI1*E + dI2*EB)

        t11 = dphi**2/6*s2
        t12 = 1/3*I1*(E + B)*s1
        t1 = ( (H/Hdot)**2 + (Hdot**2 - 2*H*d2Hdt2)/Hdot**3)*(t11 + t12)

        t21 = dphi*ddphi/3*s2
        t22 = dphi**2/6*(ddI1*dphi*E + dI1*Edot + ddI2*dphi*EB + dI2*EBdot)
        t23 = 1/3*(dI1*dphi*(E+B) + I1*(Edot + Bdot) )*s1
        t24 = 1/3*I1*(E+B)*(H*ddphi + dphi*(Hdot + ddV + 1/6*ddI1*ratio**2*(E+B))
                            +1/6*dI1*ratio**2*(Edot + Bdot))
        t2 = H/Hdot**2*(t21 + t22 + t23 +t24)

        self.M22dot = -ratio**3*a*(t1 + t2)
        
        s1 = (dV - 1/3*ratio**2*( 1/2*dI1*(E - B) + dI2*EB ))
        s2 = -2/3*ratio**2*H*I1*(E + B)
        t1 = (Hdot**2 - 2*d2Hdt2*H)/Hdot**3 *(dphi*s1 + s2) #correct

        t21 =ddphi*s1 #correct
        t22 = dphi*(ddV*dphi - 
                    1/3*ratio**2*( 1/2*ddI1*dphi*(E - B) + 1/2*dI1*(Edot - Bdot) + ddI2*dphi*EB + dI2*EBdot ) ) #correct
        t23 = -2/3*ratio**2*(  Hdot*I1*(E + B) + H*dI1*dphi*(E + B) + H*I1*(Edot + Bdot)) # correct
        t2 =  H/Hdot**2*(t21 + t22 + t23) #correct

        self.c2vdot = t1 + t2 
        
        self.c2rhodot = 2/(3*omega*a) * (1 - H**2/Hdot - d2Hdt2*H/Hdot**2)
        
        self.rE2 = -a**2/3*dI1*dphi*H/Hdot
        
        self.rEB = -a**2/3*dI2*dphi*H/Hdot

        self.zdot = a*(dphi*(1-Hdot/H**2) + ddphi/H)

    def get_coefficients(self, k):
        I1 = 1
        dI1 = 0
        ddI1 = 0

        a = self.aux["a"]
        H = self.aux["H"]
        dphi = self.aux["dphi"]
        Hdot = self.aux["Hdot"]
        dI2 = self.aux["dI2"]
        ddI2 = self.aux["ddI2"]
        dV = self.aux["dV"]
        #ddV = self.aux["ddV"]
        #ddphi = self.aux["ddphi"]
        
        E = self.aux["E"]
        B = self.aux["B"]
        EB = self.aux["EB"]
        G1 = self.aux["G1"]
        Edot = self.aux["Edot"]
        Bdot = self.aux["Bdot"]
        #EBdot = self.aux["EBdot"]
        omega = self.aux["omega"]
        ratio = self.aux["omega"]/self.aux["mu"]
        f = self.aux["mu"]

        M11 = self.M11
        M12 = self.M12
        M22 = self.M22
        c1v = self.c1v
        c2v = self.c2v
        c1rho = self.c1rho
        c2rho = self.c2rho
        c1pi = self.c1pi
        
        M22dot = self.M22dot
        c2vdot = self.c2vdot
        c2rhodot = self.c2rhodot
        d2Hdt2 = self.d2Hdt2

        prefac = omega*a*H/Hdot
        bracket = (k/a)**2 + ratio**2 * 2/3*I1*B
        M21 = bracket*prefac
        
        prefac = 2/3*omega*a*H/Hdot
        bracket = (k/a)**2 + ratio**2 * I1*E
        c2pi = bracket*prefac
        
        t1 = (H**2/Hdot + (Hdot**2 - H*d2Hdt2)/Hdot**2)*((k/a)**2 + ratio**2*(2/3)*I1*B)
        t2 = H/Hdot * (-2*H*(k/a)**2 + ratio**2*(2/3) * (dI1*dphi*B + I1*Bdot) )

        M21dot = a*omega*(t1 + t2)
        
        t1 = c2pi*(H + Hdot/H - d2Hdt2/Hdot)
        t2 = 2/3*omega*a*H/Hdot*(-2*(k/a)**2*H + ratio**2 * (dI1*dphi*E + I1*Edot) ) #correct

        c2pidot = t1 + t2
        
        t1 = M21dot - H*M21 + 2*f/dphi*( -(k/a)**2 + dphi**2/2 - ratio**2*I1*B)*M22
        t2 = a**2*ratio**2*omega**2*I1*(E+2*B)*c2v/3

        t13 = (dI1*E + dI2*EB)*( (k/a)**2 + ratio**2*I1*B)
        t23 = -dphi**2/2*(dI1*E + 3*dI2*EB)
        t33 = -I1*dphi*(H*E + 2*G1)
        t3 = a**3*ratio**2*omega**3 * (t13 + t23 + t33)*c2rho/dphi

        dPhi = omega*a*t1 + t2 + t3
        
        t1 = M22dot + dphi/(2*f)*M21 - (3*H + 1/dphi*(dV + 1/2*ratio**2*dI1*(E+B) ))*M22
        t2 = -a/6*ratio**3*(dI1*(E - 2*B) + 3*dI2*EB)*c2v

        t13 = (dI1*E + dI2*EB)*(3*H + 1/dphi*( dV + 1/2*ratio**2*dI1*(E+B) ) )
        t23 = -dphi*((ddI1 - dI1**2/I1)*E + (ddI2 - dI1*dI2/I1)*EB)
        t33 = dphi*I1*E
        t3 = ratio**3*a**2*(t13 + t23 + t33)/2*c2rho*omega

        ddelphi = omega*a*(t1 + t2 + t3)
        
        t1 = a*omega*c2vdot - 2*a*omega*H*c2v + M21 -  6*f*H/dphi*M22
        t2 = omega**2*a**2*(- (k/a)**2 + I1*ratio**2*E + 3*H/dphi*ratio**2*(dI1*E + dI2*EB))*c2rho
        
        dv = t1 + t2 # correct
        
        t1 = a*omega*c2rhodot + 1/3*c2v - 2*f/(omega*a*dphi)*M22
        t2 = a*omega*(-2*H + dI1/I1*dphi + ratio**2/dphi*(dI1*E + dI2*EB) )*c2rho
        
        drho = t1 + t2
        
        t1 = a*omega*( c2pidot + 2*H*M21 )
        t2 = -2*omega*f*a*(dphi + 1/dphi*ratio**2*I1*E )*M22
        t3 = -a**2*omega**2 * ( 2/3*(k/a)**2 + (1/3)*ratio**2*I1*(E + 2*B) ) * c2v

        t14 = dphi*(dI1*E + 2*dI2*EB )
        t24 = 1/dphi*ratio**2*I1*E*(dI1*E + dI2*EB )
        t34 = 2*I1*(H*E + G1) # check G1
        t4 = c2rho*(t14 + t24 + t34)*a**3*omega**3*ratio**2

        d1pi = t1 + t2 + t3 + t4 
        
        detM = M11*M22 - M12*M21
        Minv11 = M22/detM
        Minv12 = -M12/detM
        Minv21 = -M21/detM
        Minv22 = M11/detM

        qcoeff = (-dPhi*Minv11 - ddelphi*Minv21)/omega**2
        
        pcoeff = (-dPhi*Minv12 - ddelphi*Minv22)/omega
        
        c1 = c1v
        c2 = c2v

        t1 = dv
        t2 = (Minv11*c1 + Minv12*c2)*dPhi
        t3 = (Minv21*c1 + Minv22*c2)*ddelphi

        rv = (t1 - t2 - t3)/omega
        
        c1 = c1rho
        c2 = c2rho

        t1 = drho
        t2 = (Minv11*c1 + Minv12*c2)*dPhi
        t3 = (Minv21*c1 + Minv22*c2)*ddelphi

        rrho = (t1 - t2 - t3)
        
        c1 = c1pi
        c2 = c2pi
        
        t1 = d1pi
        t2 = (Minv11*c1 + Minv12*c2)*dPhi
        t3 = (Minv21*c1 + Minv22*c2)*ddelphi

        r1pi = (t1 - t2 - t3)/omega**2
        
        r2pi = 2/3*a*(H/Hdot) * (k/a)**2

        return pcoeff, qcoeff, rv, rrho, r1pi, r2pi

    


