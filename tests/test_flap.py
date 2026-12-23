"""Trailing-edge flap: strip loads, inertia and the wing response, against the literature.

Sources: Peters, J. Fluids Struct. 24 (2008) Eqs. 20, 26, 32 (Glauert coefficients, C(k) of the finite-state model);
Theodorsen, NACA Rep. 496 (1935) p. 5 (T functions), p. 9 Eqs. XVIII, XX (lift, moment) and the equations of motion
(flap inertia); Wright & Cooper, Introduction to Aircraft Aeroelasticity and Loads, Eq. 5.32 (Glauert flap
coefficients); Hodges & Pierce, Introduction to Structural Dynamics and Aeroelasticity, Eqs. 3.46-3.51 (twist of a
uniform clamped wing).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.integrate

import gebtaero_jax as gx
from gebtaero_jax import aerodynamics as aero

RHO, U, B = 1.225, 50.0, 0.9  # kg/m^3, m/s, m


def theodorsen_T(c):
    """NACA Rep. 496 p. 5."""
    s, p = np.sqrt(1 - c**2), np.arccos(c)
    return {
        1: -s * (2 + c**2) / 3 + c * p,
        4: -p + c * s,
        7: -(1 / 8 + c**2) * p + c * s * (7 + 2 * c**2) / 8,
        8: -s * (2 * c**2 + 1) / 3 + c * p,
        10: s + p,
        11: p * (1 - 2 * c) + s * (2 - c),
    }


def theodorsen_loads(a, c, h, al, de, s, C):
    """Lift (up) and moment about a (nose up), NACA Rep. 496 Eqs. XVIII and XX, for e^{st} motion (h down)."""
    T = theodorsen_T(c)
    hd, hdd, ad, add, dd, ddd = s * h, s * s * h, s * al, s * s * al, s * de, s * s * de
    Q = U * al + hd + B * (0.5 - a) * ad + T[10] / np.pi * U * de + B * T[11] / (2 * np.pi) * dd
    P = -RHO * B**2 * (U * np.pi * ad + np.pi * hdd - np.pi * B * a * add - U * T[4] * dd - T[1] * B * ddd) \
        - 2 * np.pi * RHO * U * B * C * Q
    M = -RHO * B**2 * (np.pi * (0.5 - a) * U * B * ad + np.pi * B**2 * (1 / 8 + a**2) * add + (T[4] + T[10]) * U**2 * de
                       + (T[1] - T[8] - (c - a) * T[4] + 0.5 * T[11]) * U * B * dd - (T[7] + (c - a) * T[1]) * B**2 * ddd
                       - a * np.pi * B * hdd) + 2 * RHO * U * B**2 * np.pi * (a + 0.5) * C * Q
    return -P, M


def peters_harmonic(a, c, h, al, de, s, n=6):
    """Lift and moment of the Peters model with its inflow states solved for e^{st} motion (section kinematics)."""
    A, bbar, cbar = aero.peters_constants(n)
    kin = (U, U * al + s * h, s * al, s * s * h, s * s * al)  # u, v, omega, vdot (= h_ddot), omegadot
    flap = jnp.array([de, s * de, s * s * de])
    r0 = aero.peters_residual(A, cbar, a, B, kin[0], kin[2], kin[3], kin[4], jnp.zeros(n), jnp.zeros(n), c, flap)
    lam = -jnp.linalg.solve(s * A + U / B * jnp.eye(n), r0)
    N, M = aero.peters_loads(a, B, 2 * np.pi, 0.0, 0.0, RHO, 1.0, bbar, *kin, lam, c, flap)
    lam1 = jnp.linalg.solve(s * A + U / B * jnp.eye(n), cbar * s)  # unit 3/4-chord downwash
    return complex(N), complex(M), complex(1 - 0.5 * jnp.dot(bbar, lam1))  # C of the model, Peters 2008 Eq. 32


@pytest.mark.parametrize("c", [-0.5, 0.2, 0.6])
def test_glauert_coefficients_by_quadrature(c):
    """Closed forms against Peters (2008) Eqs. 20, 26 integrated numerically, x = cos(phi)."""
    g, q = aero.flap_glauert(c)
    for n in range(4):
        wt = (1 if n == 0 else 2) / np.pi
        for coef, w in ((g, lambda p: 1.0), (q, lambda p: np.cos(p) - c)):
            ref = wt * scipy.integrate.quad(lambda p: w(p) * np.cos(n * p), 0.0, np.arccos(c))[0]
            np.testing.assert_allclose(float(coef[n]), ref, atol=1e-13)


def test_no_flap_and_zero_flap_change_nothing():
    A, bbar, cbar = aero.peters_constants(6)
    args = (-0.3, B, 2 * np.pi, 0.01, 0.0, RHO, 1.0, bbar, U, 2.0, 0.3, 1.5, -0.7, jnp.linspace(0.1, 0.6, 6))
    ref = aero.peters_loads(*args)
    for c, flap in ((0.6, jnp.zeros(3)), (1.0, jnp.array([0.1, 2.0, -3.0]))):
        np.testing.assert_array_equal(aero.peters_loads(*args, c, flap), ref)


@pytest.mark.parametrize("E", [0.1, 0.25, 0.4])
def test_steady_flap_is_glauert(E):
    """Steady flap, loads at the quarter chord: lift and moment slopes of Wright & Cooper Eq. 5.32 with a1 = 2 pi."""
    N, M = aero.quasisteady_loads(-0.5, B, 2 * np.pi, 0.0, 0.0, RHO, 1.0, U, 0.0, 0.0, 0.0, 0.0, 1 - 2 * E,
                                  jnp.array([1.0, 0.0, 0.0]))
    q = 0.5 * RHO * U**2
    root = np.sqrt(E * (1 - E))
    np.testing.assert_allclose(N / (q * 2 * B), 2 * (np.arccos(1 - 2 * E) + 2 * root), rtol=1e-13)
    np.testing.assert_allclose(M / (q * 4 * B**2), -2 * (1 - E) * root, rtol=1e-13)


@pytest.mark.parametrize("a, c", [(-0.4, 0.5), (0.2, 0.7), (-0.1, -0.2)])
def test_harmonic_loads_are_theodorsen(a, c):
    """Plunge, pitch and flap together, k = 0.05 to 2: equal to Theodorsen's Eqs. XVIII, XX with the C(k) of the
    6-state model, so the only difference from the exact theory is that C(k)."""
    h, al, de = 0.03 + 0.01j, 0.02, -0.04j
    for k in (0.05, 0.2, 0.5, 1.0, 2.0):
        s = 1j * k * U / B
        N, M, C_model = peters_harmonic(a, c, h, al, de, s)
        np.testing.assert_allclose([N, M], theodorsen_loads(a, c, h, al, de, s, C_model), rtol=1e-11)


def wing(n, a=-0.2, chord=1.8, span=6.0, aero_model=gx.Aero.PETERS):
    cs = gx.CrossSection.from_isotropic(1.0e7, 0.0, 1.0e6).with_mass(30.0, 0.1, 5.0)
    return gx.straight_wing(cs, span, chord, a, n, aero=aero_model)


def test_full_span_flap_twist_is_hodges_pierce():
    """Steady full-span flap on a uniform clamped wing: tip twist of Hodges & Pierce Eq. 3.51 with the flap lift as
    the rigid angle (alpha_r = C_l,delta delta / a) and its quarter-chord moment as c_mac; relative error ~ 1 / n^2."""
    a, chord, span, GJ, c, de = -0.2, 1.8, 6.0, 1.0e6, 0.6, 1e-3
    e = chord / 2 * (a + 0.5)  # e: elastic axis aft of the quarter chord
    q = (1.0 / span) ** 2 * GJ / (chord * 2 * np.pi * e)  # lambda l = 1
    T = theodorsen_T(c)
    al_r = T[10] / np.pi * de
    cm = -np.sqrt(1 - c**2) * (1 + c) / 2 * de
    tip = (al_r + chord * cm / (2 * np.pi * e)) * (1 / np.cos(1.0) - 1)
    err = []
    for n in (10, 40):
        m = wing(n, a, chord, span).with_flap(range(n), c)
        x = gx.solve_static(m, gx.FlightCondition(velocity=np.sqrt(2 * q / RHO), flap=jnp.array([[de, 0.0, 0.0]])))
        err.append(float(gx.tip_twist(m, x)) / tip - 1)
    assert abs(err[1]) < 2e-3 and abs(err[1]) < abs(err[0]) / 10, err


def test_flap_inertia_is_a_distributed_load():
    """Wind off, small flap acceleration dd on every element: the same state as the loads of Theodorsen's h and
    alpha equations (p. 9) applied per unit span, up (-z_a) S dd and nose up (+y_a) -(I + b (c - a) S) dd. The flap
    loads follow the section, the applied ones do not: equal to first order."""
    n, a, c, S, I, dd = 8, -0.2, 0.6, 0.4, 0.05, 1e-3
    m = wing(n, aero_model=gx.Aero.NONE)
    x = gx.solve_static(m.with_flap(range(n), c, S, I), gx.FlightCondition(flap=jnp.array([[0.0, 0.0, dd]])))
    loads = gx.FlightCondition(dist_force=jnp.array([0.0, 0.0, -S * dd]),
                               dist_moment=jnp.array([0.0, -(I + 0.9 * (c - a) * S) * dd, 0.0]))
    np.testing.assert_allclose(x, gx.solve_static(m, loads), rtol=1e-6, atol=1e-6 * float(jnp.abs(x).max()))


def test_flaps_leave_the_open_loop_matrices_and_inputs_are_linear():
    """With flaps at rest K and M are those of the plain wing; a small static flap angle gives x = -K^-1 B0 delta."""
    n = 8
    m0 = wing(n)
    m = m0.with_flap(range(4, 8), 0.6, 0.4, 0.05).with_flap([2, 3], 0.5)
    fl = gx.FlightCondition(velocity=40.0)
    x = jnp.zeros(m.n_dof)
    for A, A0 in zip(gx.tangent_matrices(x, m, fl), gx.tangent_matrices(x, m0, fl)):
        np.testing.assert_array_equal(A, A0)
    B0, B1, B2 = gx.flap_input_matrices(x, m, fl)
    assert B0.shape == (m.n_dof, 2) and float(jnp.abs(B2).max()) > 0
    de = jnp.array([1e-6, -2e-6])
    xs = gx.solve_static(m, fl.replace(flap=jnp.stack([de, 0 * de, 0 * de], axis=1)))
    K, _ = gx.tangent_matrices(x, m, fl)
    np.testing.assert_allclose(xs, -jnp.linalg.solve(K, B0 @ de), rtol=1e-5, atol=1e-6 * float(jnp.abs(xs).max()))


def test_branch_numbers_its_flaps_after_the_parent():
    m = wing(4).with_flap([3], 0.6)
    joined = m.with_branch(wing(3).with_flap([0, 1], 0.5), node=2)
    assert joined.flap_id == (-1, -1, -1, 0, 1, 1, -1) and joined.n_flaps == 2


def test_flap_motion_must_match_the_flaps():
    """One row of FlightCondition.flap per flap; a model without flaps does not read it and has no input matrices."""
    m, m0 = wing(8).with_flap(range(4, 8), 0.6).with_flap([2, 3], 0.5), wing(8)
    x, fl = jnp.zeros(m.n_dof), gx.FlightCondition(velocity=40.0)
    for rows in (1, 3):
        with pytest.raises(ValueError):
            gx.residual(x, x, m, fl.replace(flap=jnp.full((rows, 3), 0.01)))
    np.testing.assert_array_equal(gx.residual(x, x, m0, fl.replace(flap=jnp.full((1, 3), 0.01))), gx.residual(x, x, m0, fl))
    assert all(B.shape == (m0.n_dof, 0) for B in gx.flap_input_matrices(x, m0, fl))
    with pytest.raises(AssertionError):
        m0.with_flap([], 0.6)


def test_tip_twist_gradient_wrt_hinge():
    """d(tip twist)/d(hinge position) through the equilibrium, against central differences."""
    n = 8

    def tip(c):
        m = wing(n).with_flap(range(n), c)
        x = gx.solve_static(m, gx.FlightCondition(velocity=40.0, flap=jnp.array([[0.01, 0.0, 0.0]])))
        return gx.tip_twist(m, x)

    h = 1e-5
    np.testing.assert_allclose(jax.grad(tip)(0.6), (tip(0.6 + h) - tip(0.6 - h)) / (2 * h), rtol=1e-6)
