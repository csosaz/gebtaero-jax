"""Tabulated section polars: steady strip loads from 2D section data at the strip angle and Reynolds number.

Sources: Sugar Gabor, Koreanschi & Botez, Chin. J. Aeronaut. 29 (2016) Sec. 2.3 (strips read 2D viscous data at their
local angle and Reynolds number); Eilers & Marx, Statist. Sci. 11 (1996) pp. 90, 101 (B-splines); Gudmundsson, General
Aviation Aircraft Design (2014) Eq. 15-24 (Re = rho V c / mu).
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

import gebtaero_jax as gx
from gebtaero_jax import aerodynamics as aero

DEG = np.pi / 180
ALPHA = np.arange(-30.0, 30.001, 0.5) * DEG  # rad
LOG_RE = np.arange(3.0, 9.001, 0.1)
A, L = np.meshgrid(ALPHA, LOG_RE, indexing="ij")
MU, RHO, U = 1.8e-5, 1.0, 30.0  # Pa s, kg/m^3, m/s; strip Re 1e6 to 2e6


def model(cs):
    """Tapered, twisted wing with a fin branch at node 4 (elements 8-10): strips of different angle and Re."""
    secs = [gx.WingSection(c, 0.1, 4.0, cs, gx.Frame.from_angles(twist=t), 4) for c, t in ((1.2, 2 * DEG), (0.8, -3 * DEG))]
    fin = gx.straight_wing(cs, 2.0, 0.6, n_elements=3, dihedral=60 * DEG, aero=gx.Aero.STEADY)
    return gx.Wing.from_sections(secs).discretize(gx.Aero.STEADY).with_branch(fin, node=4)


def stall(alpha_zero):
    """Smooth stall-like table: lift saturating at cl_max = 1 + 0.1 (log10 Re - 6), quadratic drag, moment."""
    cmax = 1.0 + 0.1 * (L - 6.0)
    return cmax * np.tanh(2 * np.pi * (A - alpha_zero) / cmax), 0.01 + 0.3 * A**2, -0.05 + 0.02 * np.sin(2 * A)


def test_spline_is_scipy_map_coordinates():
    rng = np.random.default_rng(0)
    T = rng.standard_normal((40, 30))
    grid = jnp.array([[-0.3, 0.02], [4.0, 0.1]])
    u = rng.uniform([2.0, 2.0], [36.0, 26.0], (200, 2))  # index coordinates, two steps inside the edges
    a, re = grid[0, 0] + grid[0, 1] * u[:, 0], 10 ** (grid[1, 0] + grid[1, 1] * u[:, 1])
    got = jax.vmap(aero.polar_coefficients, in_axes=(None, None, 0, 0))(aero.polar_spline(T)[None], grid, a, re)[:, 0]
    np.testing.assert_allclose(got, ndimage.map_coordinates(T, u.T, order=aero.POLAR_DEGREE, mode="mirror"), atol=1e-12)
    zero = jax.grad(lambda r: aero.polar_coefficients(aero.polar_spline(T)[None], grid, 0.0, r)[0])(0.0)
    assert np.isfinite(zero)  # an element without chord has Re = 0: reverse mode stays finite


def test_linear_tables_are_the_linear_model(goland_cs):
    """Tables linear in angle, with slope, drag and moment linear in log10 Re (both reproduced by the B-spline),
    two airfoils and a shift alpha0 per strip: the same state and strip coefficients as the linear model with each
    strip's a0, cd0 and cm0 at its own Reynolds number."""
    m = model(goland_cs)
    tables = np.array([[2 * np.pi, 0.08, 0.010, 0.002, -0.05, 0.01], [5.5, -0.10, 0.008, 0.001, 0.0, -0.02]])
    alpha0 = jnp.linspace(-0.02, 0.03, m.n_el)
    mp = m.replace(alpha0=alpha0)
    for (s, ds, cd, dcd, cm, dcm), el in zip(tables, (range(8), range(8, 11))):
        mp = mp.with_polar(el, ALPHA, LOG_RE, (s + ds * (L - 6)) * A, cd + dcd * (L - 6), cm + dcm * (L - 6))
    T, lr = tables[np.array(mp.polar_id)], np.log10(RHO * U * np.asarray(m.chord) / MU) - 6
    ml = m.replace(alpha0=alpha0, a0=jnp.asarray(T[:, 0] + T[:, 1] * lr), cd0=jnp.asarray(T[:, 2] + T[:, 3] * lr),
                   cm0=jnp.asarray(T[:, 4] + T[:, 5] * lr))
    fl = gx.FlightCondition(velocity=U, rho=RHO, alpha=3 * DEG, viscosity=MU)
    x, xl = gx.solve_static(mp, fl), gx.solve_static(ml, fl)
    np.testing.assert_allclose(x, xl, rtol=1e-10, atol=1e-10 * float(jnp.abs(xl).max()))
    for c, cl in zip(gx.strip_coefficients(mp, x, fl), gx.strip_coefficients(ml, xl, fl)):
        np.testing.assert_allclose(c, cl, rtol=1e-10, atol=1e-12)


def test_stall_table_and_gradient(goland_cs):
    """Stall-like tables: every strip reads its own table at its angle and Reynolds number, and d(tip twist)/d(alpha)
    through the equilibrium matches central differences."""
    m = model(goland_cs).with_polar(range(8), ALPHA, LOG_RE, *stall(-0.05)).with_polar(range(8, 11), ALPHA, LOG_RE, *stall(0.0))
    fl = gx.FlightCondition(velocity=U, rho=RHO, alpha=8 * DEG, viscosity=MU)
    x = gx.solve_static(m, fl)
    alpha, re, cl, cd, cm = gx.strip_coefficients(m, x, fl)
    zero = np.where(np.array(m.polar_id) == 0, -0.05, 0.0)
    cmax = 1.0 + 0.1 * (np.log10(re) - 6.0)
    np.testing.assert_allclose(cl, cmax * np.tanh(2 * np.pi * (alpha - zero) / cmax), atol=1e-6)
    np.testing.assert_allclose(cd, 0.01 + 0.3 * alpha**2, atol=1e-6)
    assert float((cl / cmax).max()) > 0.8  # strips well into the nonlinear range

    def tip(a):
        f = fl.replace(alpha=a)
        return gx.tip_twist(m, gx.solve_static(m, f))

    h = 1e-5
    np.testing.assert_allclose(jax.grad(tip)(8 * DEG), (tip(8 * DEG + h) - tip(8 * DEG - h)) / (2 * h), rtol=1e-6)


def test_branch_numbers_its_tables_after_the_parent(goland_cs):
    w = lambda n: gx.straight_wing(goland_cs, 2.0, 1.0, n_elements=n, aero=gx.Aero.STEADY)
    joined = w(4).with_polar([2, 3], ALPHA, LOG_RE, *stall(0.0)).with_branch(w(3).with_polar([0, 1], ALPHA, LOG_RE, *stall(0.0)), node=2)
    assert joined.polar_id == (-1, -1, 0, 0, 1, 1, -1) and joined.n_polars == 2
