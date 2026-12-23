"""Tabulated section polars: steady strip loads from 2D section data at the strip angle and Reynolds number.

Sources: Hodges & Pierce, Introduction to Structural Dynamics and Aeroelasticity, Sec. 3.2.1 (strip theory with table
look-up); Eilers & Marx, Statist. Sci. 11 (1996) pp. 90, 101 (B-splines); Gudmundsson, General Aviation Aircraft
Design (2014) Eq. 15-24 (Re = rho V c / mu); Etkin & Reid, Dynamics of Flight, Sec. 5.7 (angle of attack in a roll).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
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
    u = rng.uniform([2.0, 2.0], [37.0, 27.0], (200, 2))  # index coordinates, two steps inside the edges
    u = np.concatenate([u, [[2.0, 2.0], [37.0, 27.0], [2.0, 27.0], [37.0, 2.0]]])  # and the corners of that range
    read = lambda u: jax.vmap(aero.polar_coefficients, in_axes=(None, None, 0, 0))(
        aero.polar_spline(T)[None], grid, grid[0, 0] + grid[0, 1] * u[:, 0], 10 ** (grid[1, 0] + grid[1, 1] * u[:, 1]))[:, 0]
    np.testing.assert_allclose(read(u), ndimage.map_coordinates(T, u.T, order=aero.POLAR_DEGREE, mode="mirror"), atol=1e-12)
    out = rng.uniform([-5.0, -5.0], [45.0, 35.0], (200, 2))  # beyond it: the value at the nearest point of the range
    np.testing.assert_allclose(read(out), read(np.clip(out, 2.0, [37.0, 27.0])), atol=1e-12)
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


def test_strip_coefficients_are_the_loads_of_a_moving_wing(goland_cs):
    """Wing with tables and fin without, the frame moving at v_a: the force on each element, from its end loads, is
    the dynamic pressure x chord x length x the strip coefficients, lift normal to the flow and drag along it."""
    m = model(goland_cs).with_polar(range(8), ALPHA, LOG_RE, *stall(-0.05))
    m = m.replace(cd0=jnp.full(m.n_el, 0.02), alpha0=jnp.linspace(-0.02, 0.03, m.n_el))
    still = gx.FlightCondition(velocity=U, rho=RHO, alpha=5 * DEG, viscosity=MU)
    seen = []
    for fl in (still, still.replace(v_a=jnp.array([0.0, 0.3, 1.5]))):
        x = gx.solve_static(m, fl)
        alpha, _, cl, cd, _ = gx.strip_coefficients(m, x, fl)
        C = jax.vmap(lambda xe, Cab: gx.rotations.rotation_rodrigues(xe[3:6]) @ Cab)(gx.split_state(m, x)[1], m.Cab)
        start, end = gx.element_end_loads(m, x, fl)
        force = jnp.einsum("eij,ej->ei", C, start[:, :3] - end[:, :3])  # on the element, frame a: no weight, no inertia
        lift = jnp.cross(C[:, :, 0], fl.flow_direction)
        lift = lift / jnp.linalg.norm(lift, axis=1, keepdims=True)
        area = 0.5 * RHO * U**2 * m.chord * m.dL
        np.testing.assert_allclose(jnp.sum(force * lift, axis=1), area * cl, rtol=1e-9)
        np.testing.assert_allclose(-force @ fl.flow_direction, area * cd, rtol=1e-9)
        seen.append(alpha)
    assert float(jnp.abs(seen[1] - seen[0]).min()) > 0.02  # every strip reads the motion


def test_roll_changes_the_strip_angle_by_its_helix_angle():
    """Stiff straight wing at zero angle in a steady roll about the flow: each strip moves at omega x r, and its angle
    is that velocity along the lift direction / V, p y / V in size (Etkin & Reid Sec. 5.7)."""
    cs = gx.CrossSection.from_isotropic(1.0e12, 0.0, 1.0e12).with_mass(30.0, 0.1, 5.0)
    m = gx.straight_wing(cs, 6.0, 1.0, n_elements=6, aero=gx.Aero.STEADY)
    om = jnp.array([0.25, 0.0, 0.0])
    fl = gx.FlightCondition(velocity=U, rho=RHO, omega_a=om)
    alpha = gx.strip_coefficients(m, gx.solve_static(m, fl), fl)[0]
    lift = jnp.cross(m.Cab[:, :, 0], fl.flow_direction)
    np.testing.assert_allclose(alpha, -jnp.sum(jnp.cross(om, m.coord) * lift, axis=1) / U, rtol=1e-6)
    np.testing.assert_allclose(jnp.abs(alpha), 0.25 * jnp.abs(m.coord[:, 1]) / U, rtol=1e-6)


def test_tables_need_six_points_and_a_viscosity(goland_cs):
    w = gx.straight_wing(goland_cs, 2.0, 1.0, n_elements=4, aero=gx.Aero.STEADY)
    with pytest.raises(AssertionError):
        w.with_polar(range(4), ALPHA, LOG_RE[:5], *(t[:, :5] for t in stall(0.0)))
    m = w.with_polar(range(4), ALPHA, LOG_RE, *stall(0.0))
    for f in (gx.solve_static, lambda m, fl: gx.strip_coefficients(m, jnp.zeros(m.n_dof), fl)):
        with pytest.raises(ValueError):
            f(m, gx.FlightCondition(velocity=U, rho=RHO))


def test_branch_numbers_its_tables_after_the_parent(goland_cs):
    w = lambda n: gx.straight_wing(goland_cs, 2.0, 1.0, n_elements=n, aero=gx.Aero.STEADY)
    joined = w(4).with_polar([2, 3], ALPHA, LOG_RE, *stall(0.0)).with_branch(w(3).with_polar([0, 1], ALPHA, LOG_RE, *stall(0.0)), node=2)
    assert joined.polar_id == (-1, -1, 0, 0, 1, 1, -1) and joined.n_polars == 2
