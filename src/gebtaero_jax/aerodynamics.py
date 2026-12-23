r"""Two-dimensional (strip) aerodynamic models, shared by the beam and the typical section.

The formulation follows Aeroelasticity.jl (T. McDonnell, BYU FLOW lab). An
airfoil section is described by its kinematics at the reference point

* ``u`` -- free-stream (chordwise) velocity,
* ``v`` -- normal velocity (``U theta + h_dot``, positive for upward lift),
* ``omega`` -- pitch rate, and the accelerations ``vdot``, ``omegadot``,

and by the section parameters ``a`` (reference point from mid-chord, in
semi-chords), ``b`` (semi-chord), ``a0`` (lift slope), ``alpha0`` (zero-lift
angle), ``cd0`` and ``cm0``. All loads are *per unit span*; ``N`` is the normal
force (~ lift) and ``M`` the moment about the reference point, both divided by
the Prandtl-Glauert factor ``beta``.

Unsteady models carry their own states and residuals:

* Wagner (Jones' two-term approximation of Wagner's function), 2 states,
* Peters' finite-state induced inflow, ``N`` states.

With ``a0 = 2 pi`` and ``beta = 1`` the quasi-steady and Peters loads are
identical to GEBTAero's ``aero_flag = 2, 3``.

Trailing-edge flap (quasi-steady and Peters models): ``c`` is the hinge from
mid-chord in semi-chords (positive aft) and ``flap = (delta, delta_dot,
delta_ddot)`` its angle (rad, positive trailing edge down) and derivatives.
The flap enters through the Glauert coefficients of its downwash (Peters 2008,
J. Fluids Struct. 24, Eqs. 20, 25, 26, 30). With ``a0 = 2 pi`` the loads equal
Theodorsen (1935, NACA Rep. 496) Eqs. XVIII and XX.

Tabulated section polars (steady model): lift, drag and quarter-chord moment
coefficients over angle of attack and Reynolds number ``rho U c / mu``
(Gudmundsson 2014, Eq. 15-24), read through their quintic B-spline (Eilers &
Marx 1996, Statist. Sci. 11, pp. 90, 101) at the strip angle and Reynolds number, as
strips read 2D viscous data at their local flow conditions (Sugar Gabor,
Koreanschi & Botez 2016, Chin. J. Aeronaut. 29, Sec. 2.3).
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
from scipy import ndimage

# Jones' approximation of Wagner's function
WAGNER_C1, WAGNER_C2, WAGNER_EPS1, WAGNER_EPS2 = 0.165, 0.335, 0.0455, 0.3


def peters_constants(n: int = 6):
    """``(A, b, c)`` matrices of Peters' finite-state inflow theory."""
    D = np.zeros((n, n))
    for m in range(1, n):
        D[m, m - 1] = 1.0 / (2.0 * (m + 1))
    for m in range(2, n + 1):
        D[m - 2, m - 1] = -1.0 / (2.0 * (m - 1))
    b = np.zeros(n)
    for k in range(1, n):
        b[k - 1] = (-1.0) ** (k - 1) * math.factorial(n + k - 1) / math.factorial(n - k - 1) / math.factorial(k) ** 2
    b[n - 1] = (-1.0) ** (n - 1)
    c = 2.0 / np.arange(1, n + 1)
    d = np.zeros(n)
    d[0] = 0.5
    A = D + np.outer(d, b) + np.outer(c, d) + 0.5 * np.outer(c, b)
    return jnp.asarray(A), jnp.asarray(b), jnp.asarray(c)


def _noncirculatory(a, b, rho, u, omega, vdot, omegadot):
    tmp2 = jnp.pi * rho * b**3
    N_nc = tmp2 * (vdot / b + u / b * omega - a * omegadot)
    M_nc = -tmp2 * (vdot / 2 + u * omega + b * (1.0 / 8 - a / 2) * omegadot)
    return N_nc, M_nc


def _finish(N, M, a, b, rho, u, cm0, beta):
    M = M + 2 * rho * b**2 * u**2 * cm0 + (b / 2 + a * b) * N
    return N / beta, M / beta


def flap_glauert(c):
    """Glauert coefficients ``w_0 .. w_3`` of the flap downwash ``U delta + b (x - c) delta_dot`` on ``c < x < 1``.

    Peters (2008) Eq. 26 with ``x = cos(phi)``. Returns ``(g, q)``, per ``U delta`` and per ``b delta_dot``;
    zero for ``c >= 1`` (no flap).
    """
    on = c < 1.0
    c = jnp.where(on, c, 0.0)  # finite derivatives where there is no flap
    p, s = jnp.arccos(c), jnp.sqrt(1.0 - c**2)
    g = jnp.stack([p, 2 * s, 2 * c * s, 2 * s * (4 * c**2 - 1) / 3]) / jnp.pi
    q = jnp.stack([s - c * p, p - c * s, 2 * s * (1 - c**2) / 3, 2 * c * s * (1 - c**2) / 3]) / jnp.pi
    return jnp.where(on, g, 0.0), jnp.where(on, q, 0.0)


def flap_downwash(c, b, u, flap):
    """Flap Glauert coefficients ``w_0 .. w_3`` and their time derivatives (``u`` constant)."""
    g, q = flap_glauert(c)
    d, dd, ddd = flap[0], flap[1], flap[2]
    return g * u * d + q * b * dd, g * u * dd + q * b * ddd


def _add_flap(c, b, rho, u, flap, w34, N_nc, M_nc):
    """Flap terms: 3/4-chord downwash ``w_0 + w_1 / 2``, apparent-mass lift (Peters 2008 Eq. 30) and moment about
    the quarter chord from the pressure expansion (Eqs. 19, 25, Kutta condition ``tau_s = tau_a``)."""
    w, wd = flap_downwash(c, b, u, flap)
    N_nc = N_nc + jnp.pi * rho * b**2 * (wd[0] - 0.5 * wd[2])
    M_nc = M_nc - jnp.pi * rho * b**2 * (0.5 * u * (w[1] + w[2]) + b * ((wd[1] - wd[3]) / 8 + 0.5 * (wd[0] - 0.5 * wd[2])))
    return w34 + w[0] + 0.5 * w[1], N_nc, M_nc


def steady_loads(a, b, a0, alpha0, cm0, rho, beta, u, v):
    """Steady thin-airfoil theory."""
    N = a0 * rho * b * u * (v - u * alpha0)
    return _finish(N, 0.0, a, b, rho, u, cm0, beta)


POLAR_DEGREE = 5  # B-spline degree of the tables: derivatives up to order 4 continuous (Eilers & Marx 1996, p. 90)


def polar_spline(*tables):
    """B-spline coefficients (degree ``POLAR_DEGREE``) of tables on a uniform grid (mirror ends), for
    :func:`polar_coefficients`."""
    return np.stack([ndimage.spline_filter(np.asarray(t, dtype=float), order=POLAR_DEGREE, mode="mirror") for t in tables])


def polar_coefficients(coef, grid, alpha, re, p=0):
    """Section coefficients of table ``p`` at angle of attack ``alpha`` (rad) and Reynolds number ``re``.

    ``coef`` ``(n_tables, n_coefficients, n_alpha, n_re)`` holds the B-spline coefficients of :func:`polar_spline` on
    the uniform grid ``grid = ((alpha_1, d_alpha), (log10 Re_1, d_log10 Re))``. Inputs are clipped two steps inside the
    table edges, where the spline needs no value beyond the table; ``re`` below 1 (an element without chord) reads as
    1, which keeps the derivatives finite. B-spline weights by the uniform-knot recurrence of Eilers & Marx (1996,
    Eq. 45).
    """
    q = POLAR_DEGREE
    top = jnp.array(coef.shape[2:], dtype=float) - (q + 1) / 2
    u = (jnp.stack([alpha, jnp.log10(jnp.maximum(re, 1.0))]) - grid[:, 0]) / grid[:, 1]
    u = jnp.clip(u, (q - 1) / 2, top)
    i = jnp.minimum(jnp.floor(u), top - 1)  # at the upper clip: the last interval, t = 1
    t, w = (u - i)[:, None], jnp.ones((2, 1))
    for d in range(1, q + 1):  # weights of degree d from those of degree d - 1
        m = jnp.arange(d + 1)
        w = ((d - m + t) * jnp.pad(w, ((0, 0), (1, 0))) + (m + 1 - t) * jnp.pad(w, ((0, 0), (0, 1)))) / d
    k = i.astype(int)[:, None] + jnp.arange(q + 1) - (q - 1) // 2
    return jnp.einsum("abk,a,b->k", jnp.asarray(coef)[p, :, k[0][:, None], k[1][None, :]], w[0], w[1])


def polar_loads(a, b, cl, cm, rho, u):
    """Steady loads from section coefficients: lift ``rho b u^2 cl`` at the quarter chord, moment ``2 rho b^2 u^2 cm``.
    No Prandtl-Glauert factor: the table holds its own Mach number."""
    return _finish(rho * b * u**2 * cl, 0.0, a, b, rho, u, cm, 1.0)


def quasisteady_loads(a, b, a0, alpha0, cm0, rho, beta, u, v, omega, vdot, omegadot, c=1.0, flap=None):
    """Quasi-steady thin-airfoil theory with apparent-mass terms."""
    return peters_loads(a, b, a0, alpha0, cm0, rho, beta, jnp.zeros(1), u, v, omega, vdot, omegadot, jnp.zeros(1), c, flap)


def legacy_quasisteady_loads(a, b, rho, u, v, omega):
    """GEBTAero ``aero_flag = 1``: quasi-steady theory without apparent mass."""
    N = 2 * jnp.pi * rho * b * u * (v + b * (0.5 - a) * omega)
    M = b * (0.5 + a) * N - 0.5 * jnp.pi * rho * u * b**3 * omega
    return N, M


def wagner_loads(a, b, a0, alpha0, cm0, rho, beta, u, v, omega, vdot, omegadot, lam):
    d = b / 2 - a * b
    phi0 = 1.0 - WAGNER_C1 - WAGNER_C2
    N_nc, M_nc = _noncirculatory(a, b, rho, u, omega, vdot, omegadot)
    N = a0 * rho * u * b * ((v + d * omega - u * alpha0) * phi0 + lam[0] + lam[1]) + N_nc
    return _finish(N, M_nc, a, b, rho, u, cm0, beta)


def wagner_residual(a, b, alpha0, u, v, omega, lam, lamdot):
    d = b / 2 - a * b
    w = v + d * omega - u * alpha0
    r1 = lamdot[0] + WAGNER_EPS1 * u / b * lam[0] - WAGNER_C1 * WAGNER_EPS1 * u / b * w
    r2 = lamdot[1] + WAGNER_EPS2 * u / b * lam[1] - WAGNER_C2 * WAGNER_EPS2 * u / b * w
    return jnp.stack([r1, r2])


def peters_loads(a, b, a0, alpha0, cm0, rho, beta, bbar, u, v, omega, vdot, omegadot, lam, c=1.0, flap=None):
    lam0 = 0.5 * jnp.dot(bbar, lam)
    N_nc, M_nc = _noncirculatory(a, b, rho, u, omega, vdot, omegadot)
    w34 = v + (b / 2 - a * b) * omega
    if flap is not None:
        w34, N_nc, M_nc = _add_flap(c, b, rho, u, flap, w34, N_nc, M_nc)
    N = a0 * rho * u * b * (w34 - lam0 - u * alpha0) + N_nc
    return _finish(N, M_nc, a, b, rho, u, cm0, beta)


def peters_residual(A, cbar, a, b, u, omega, vdot, omegadot, lam, lamdot, c=1.0, flap=None):
    # inflow driven by d/dt (w_0 + w_1 / 2) (Peters et al. 1995 Eq. 34)
    w34dot = vdot + u * omega + (b / 2 - a * b) * omegadot
    if flap is not None:
        wd = flap_downwash(c, b, u, flap)[1]
        w34dot = w34dot + wd[0] + 0.5 * wd[1]
    return A @ lamdot - cbar * w34dot + u / b * lam


def drag_per_span(b, rho, u, cd0):
    """Skin-friction drag per unit span (not affected by Prandtl-Glauert)."""
    return rho * b * u**2 * cd0


def prandtl_glauert(u, speed_of_sound):
    """``sqrt(1 - M^2)``; ``speed_of_sound <= 0`` disables compressibility."""
    mach2 = jnp.where(speed_of_sound > 0, (u / jnp.where(speed_of_sound > 0, speed_of_sound, 1.0)) ** 2, 0.0)
    return jnp.sqrt(1.0 - mach2)
