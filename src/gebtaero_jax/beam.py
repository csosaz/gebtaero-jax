r"""Geometrically exact beam (GEBT mixed formulation) coupled with strip aerodynamics.

The whole aeroelastic system is written as a single *implicit* residual

.. math::  R(x, \dot x; p) = 0

where ``x`` gathers, for every element, the displacement ``u``, Rodrigues
rotation ``theta``, internal force ``F`` and moment ``M`` (frame ``a``/``B``),
linear and angular momenta ``P``/``H`` and, for Peters' model, the induced-flow
states ``lambda``; plus the root reactions and the tip displacement/rotation.

This mirrors ``Element.f90``/``System.f90`` of GEBT/GEBTAero, but none of the
hand-derived Jacobians are needed: the tangent stiffness ``dR/dx`` and the
mass matrix ``dR/dxdot`` are obtained with :func:`jax.jacfwd`, and every
quantity computed from them is differentiable with respect to the model
parameters ``p``.

State vector layout (``ne = 18 + n_states``)::

    x = [ root reactions (F0, M0)   : 6,
          element 1 : u, theta, F, M, P, H, lambda   : ne,
          ...
          element n,
          tip displacement / rotation (u_t, theta_t) : 6 ]
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from . import aerodynamics
from ._pytree import pytree_dataclass, static_field
from .rotations import E1, rotation_rodrigues
from .wing import Aero, BeamModel


@pytree_dataclass
class FlightCondition:
    """Flight / loading parameters (all differentiable).

    Parameters
    ----------
    velocity : free-stream velocity (m/s)
    rho : air density (kg/m^3)
    alpha : aircraft angle of attack (rad)
    beta : aircraft side-slip angle (rad)
    gravity : gravitational acceleration (m/s^2), 0 disables gravity
    gravity_axis : unit direction of gravity in frame a; None for ``z_a`` (down)
    omega_a : angular velocity of frame ``a`` (rad/s, frame a)
    v_a : linear velocity of the root/frame ``a`` (m/s, frame a)
    tip_force, tip_moment : dead loads applied at the tip (frame a)
    dist_force, dist_moment : uniform dead loads per unit span (frame a)
    node_force, node_moment : dead loads at the nodes after the root, shape ``(n_el, 3)`` each (frame a); the last
        row is the tip. None for no such loads
    load_factor : multiplies gravity, air density and applied loads (continuation)
    speed_of_sound : enables the Prandtl-Glauert correction when > 0
    flap : ``(n_flaps, 3)`` angle (rad), rate (rad/s) and acceleration (rad/s^2) of each flap of
        :meth:`BeamModel.with_flap`, positive trailing edge down; None for all zero. Not read by a model without
        flaps
    viscosity : dynamic viscosity of the air (Pa s), for the Reynolds number of the tables of
        :meth:`BeamModel.with_polar`
    tip_follower : if True the tip loads are follower loads given in the tip
        cross-section frame
    """

    velocity: float = 0.0
    rho: float = 1.225
    alpha: float = 0.0
    beta: float = 0.0
    gravity: float = 0.0
    gravity_axis: jnp.ndarray = None  # type: ignore[assignment]
    omega_a: jnp.ndarray = None  # type: ignore[assignment]
    v_a: jnp.ndarray = None  # type: ignore[assignment]
    tip_force: jnp.ndarray = None  # type: ignore[assignment]
    tip_moment: jnp.ndarray = None  # type: ignore[assignment]
    dist_force: jnp.ndarray = None  # type: ignore[assignment]
    dist_moment: jnp.ndarray = None  # type: ignore[assignment]
    node_force: jnp.ndarray = None  # type: ignore[assignment]
    node_moment: jnp.ndarray = None  # type: ignore[assignment]
    load_factor: float = 1.0
    speed_of_sound: float = 0.0
    flap: jnp.ndarray = None  # type: ignore[assignment]
    viscosity: float = None  # type: ignore[assignment]
    tip_follower: bool = static_field(default=False)

    def __post_init__(self):
        for name in ("omega_a", "v_a", "tip_force", "tip_moment", "dist_force", "dist_moment"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, jnp.zeros(3))
        if self.gravity_axis is None:
            object.__setattr__(self, "gravity_axis", jnp.array([0.0, 0.0, 1.0]))

    @property
    def flow_direction(self) -> jnp.ndarray:
        """Unit flight direction in frame ``a`` (``-wind``)."""
        a, b = self.alpha, self.beta
        return jnp.array([jnp.cos(a) * jnp.cos(b), jnp.sin(b), jnp.sin(a) * jnp.cos(b)])


def peters_matrices(n: int = 6):
    """Return ``(A, b, c)`` of Peters' finite-state inflow theory with ``n`` states."""
    return aerodynamics.peters_constants(n)


_PETERS = aerodynamics.peters_constants(6)


# --------------------------------------------------------------------------------------
# element
# --------------------------------------------------------------------------------------
def _unit(v):
    """Unit vector; zero for a zero vector (a strip along the flow has no lift direction)."""
    n2 = jnp.dot(v, v)
    return jnp.where(n2 > 0, v / jnp.sqrt(jnp.where(n2 > 0, n2, 1.0)), 0.0)


def _strip_axes(CTCab, xflow):
    """Lift and moment directions and angle of attack of a strip with deformed section axes ``CTCab``."""
    xB, yB = CTCab[:, 0], CTCab[:, 1]
    d_lift = _unit(jnp.cross(xB, xflow))
    d_mom = _unit(jnp.cross(xflow, d_lift))
    return d_lift, d_mom, jnp.arcsin(jnp.clip(jnp.dot(yB, d_lift), -1.0, 1.0))


def _element_data(model: BeamModel, flight: FlightCondition):
    """Per-element arrays for :func:`element_residual`, the flap motion of each element last."""
    el = (
        model.dL, model.Cab, model.coord, model.flex, model.minv, model.mass, model.chord, model.a,
        model.a0, model.alpha0, model.cm0, model.cd0, model.damping, model.flap_c, model.flap_S, model.flap_I,
        jnp.asarray(model.polar_id or (-1,) * model.n_el),
    )
    if not model.flap_id or flight.flap is None:
        return (*el, jnp.zeros((model.n_el, 3)))
    flap, ids = jnp.asarray(flight.flap), jnp.asarray(model.flap_id)
    if flap.shape != (model.n_flaps, 3):
        raise ValueError(f"FlightCondition.flap has shape {flap.shape}, this model needs ({model.n_flaps}, 3)")
    return (*el, flap[jnp.maximum(ids, 0)] * (ids >= 0)[:, None])


def element_residual(xe, xed, el, fl: FlightCondition, aero: int, ns: int, flaps: bool = False, polar=None):
    """Residual of one element.

    Returns ``(left, right, internal)``: the 12 equations attached to the
    element's start node, the 12 attached to its end node, and the
    ``6 + ns`` element-internal equations (kinematics and inflow dynamics).
    ``polar``: the model's ``(polar_coef, polar_grid)``, None without tables.
    """
    dL, Cab, coord, flex, minv, mass, chord, a, a0, alpha0, cm0, cd0, damp, fc, fS, fI, pid, flap = el
    flap_c, flap = (fc, flap) if flaps else (1.0, None)
    hL = 0.5 * dL
    u, th, F, M, P, H = (xe[3 * i : 3 * i + 3] for i in range(6))
    ud, thd = xed[0:3], xed[3:6]
    PHd = xed[12:18]
    Pd, Hd = PHd[:3], PHd[3:]
    FM = xe[6:12]
    PH = xe[12:18]

    CT, dCT = jax.jvp(rotation_rodrigues, (th,), (thd,))
    CTCab = CT @ Cab
    # strains, with optional stiffness-proportional damping (GXBeam): F = S (e + mu e_dot)
    strain = flex @ FM - damp * (flex @ xed[6:12])
    gam = strain[:3] + E1  # e1 + gamma
    kap = strain[3:]
    V = minv[:3] @ PH
    Om = minv[3:] @ PH

    om = fl.omega_a
    v_i = fl.v_a + jnp.cross(om, coord)

    # ---- equilibrium / compatibility at the two element ends ---------------------
    fu = CTCab @ F
    fm_c = hL * (CTCab @ jnp.cross(gam, F))
    fm = CTCab @ M
    fF_c = hL * (CTCab @ gam - Cab[:, 0])
    t = hL * (Cab @ kap)
    fT_c = t + 0.5 * jnp.cross(th, t) + 0.25 * th * jnp.dot(th, t)

    # ---- inertia --------------------------------------------------------------------
    CTCabP = CTCab @ P
    CTCabH = CTCab @ H
    dCTCabP = dCT @ (Cab @ P) + CTCab @ Pd
    dCTCabH = dCT @ (Cab @ H) + CTCab @ Hd
    iner_f = hL * (jnp.cross(om, CTCabP) + dCTCabP)
    iner_m = hL * (jnp.cross(om, CTCabH) + CTCab @ jnp.cross(V, P) + dCTCabH)

    # ---- external loads (per half element) ------------------------------------------
    lf = fl.load_factor
    f_ext = hL * lf * fl.dist_force
    m_ext = hL * lf * fl.dist_moment
    g = fl.gravity * lf
    mu = mass[0, 0]
    r_cg = CTCab @ jnp.array([0.0, mass[2, 3], mass[0, 4]]) / mu
    f_g = hL * mu * g * fl.gravity_axis
    f_ext = f_ext + f_g
    m_ext = m_ext + jnp.cross(r_cg, f_g)
    if flaps:  # flap rotation inertia (Theodorsen 1935, h and alpha equations p. 9): up S dd, nose up -(I + b (c - a) S) dd
        f_ext = f_ext + hL * fS * flap[2] * CTCab[:, 2]
        m_ext = m_ext - hL * (fI + 0.5 * chord * (fc - a) * fS) * flap[2] * CTCab[:, 0]

    internal_aero = jnp.zeros((ns,))
    if aero != Aero.NONE:
        rho = fl.rho * lf
        U = fl.velocity
        b = 0.5 * chord
        xflow = fl.flow_direction
        d_lift, d_mom, alpha = _strip_axes(CTCab, xflow)
        # section kinematics in Aeroelasticity.jl notation (u, v, omega, vdot, omegadot)
        omega = jnp.dot(CTCab @ Om, d_mom)
        hd = -jnp.dot(CTCab @ V, d_lift)
        Vd = minv[:3] @ PHd
        Omd = minv[3:] @ PHd
        omegad = jnp.dot(CTCab @ Omd, d_mom)
        vd = -jnp.dot(CTCab @ Vd, d_lift)
        v = U * alpha + hd
        beta = aerodynamics.prandtl_glauert(U, fl.speed_of_sound)
        if aero == Aero.QUASI_STEADY:
            N, Mo = aerodynamics.legacy_quasisteady_loads(a, b, rho, U, v, omega)
        elif aero == Aero.STEADY:
            N, Mo = aerodynamics.steady_loads(a, b, a0, alpha0, cm0, rho, beta, U, v)
            if polar is not None:  # tables: section coefficients at the strip angle and Reynolds number
                Us = jnp.where(U > 0, U, 1.0)
                cl, cd, cm = aerodynamics.polar_coefficients(*polar, v / Us - alpha0, fl.rho * Us * chord / fl.viscosity,
                                                             jnp.maximum(pid, 0))
                Np, Mp = aerodynamics.polar_loads(a, b, cl, cm, rho, U)
                N, Mo, cd0 = jnp.where(pid >= 0, Np, N), jnp.where(pid >= 0, Mp, Mo), jnp.where(pid >= 0, cd, cd0)
        elif aero == Aero.QUASI_STEADY_ADDED_MASS:
            N, Mo = aerodynamics.quasisteady_loads(a, b, a0, alpha0, cm0, rho, beta, U, v, omega, vd, omegad, flap_c, flap)
        elif aero == Aero.WAGNER:
            lam, lamd = xe[18 : 18 + ns], xed[18 : 18 + ns]
            N, Mo = aerodynamics.wagner_loads(a, b, a0, alpha0, cm0, rho, beta, U, v, omega, vd, omegad, lam)
            internal_aero = aerodynamics.wagner_residual(a, b, alpha0, U, v, omega, lam, lamd)
        else:  # PETERS
            A, bv, cv = _PETERS
            lam, lamd = xe[18 : 18 + ns], xed[18 : 18 + ns]
            N, Mo = aerodynamics.peters_loads(a, b, a0, alpha0, cm0, rho, beta, bv, U, v, omega, vd, omegad, lam, flap_c, flap)
            internal_aero = aerodynamics.peters_residual(A, cv, a, b, U, omega, vd, omegad, lam, lamd, flap_c, flap)
        D = aerodynamics.drag_per_span(b, rho, U, cd0)
        f_ext = f_ext + hL * (N * d_lift - D * xflow)
        m_ext = m_ext + hL * Mo * d_mom

    fu_ext = -iner_f + f_ext
    fm_ext = -iner_m + m_ext
    left = jnp.concatenate([fu + fu_ext, fm + fm_c + fm_ext, -u + fF_c, -th + fT_c])
    right = jnp.concatenate([-fu + fu_ext, -fm + fm_c + fm_ext, u + fF_c, th + fT_c])

    # ---- element kinematics ---------------------------------------------------------
    fP = v_i + jnp.cross(om, u) - CTCab @ V + ud
    fH = CTCab.T @ om - Om + Cab.T @ ((thd - 0.5 * jnp.cross(th, thd)) / (1.0 + 0.25 * jnp.dot(th, th)))
    internal = jnp.concatenate([fP, fH, internal_aero])
    return left, right, internal


# --------------------------------------------------------------------------------------
# system
# --------------------------------------------------------------------------------------
def split_state(model: BeamModel, x: jnp.ndarray):
    """Return ``(root(6), elements(n_el, ne), tip(6))`` views of a state vector (tip: the first free end)."""
    ne = model.n_elem_dof
    n = model.n_el
    return x[:6], x[6 : 6 + n * ne].reshape(n, ne), x[6 + n * ne : 12 + n * ne]


def free_ends(model: BeamModel, x: jnp.ndarray):
    """Displacements and Rodrigues rotations of the free ends, ``(n_free, 6)``, in the order of ``model.free_nodes``."""
    return x[6 + model.n_el * model.n_elem_dof :].reshape(-1, 6)


def _hinge_frame(model: BeamModel, i: int, th_node, th_end):
    """Hinge axis and two normals carried by the node, the axis and the first normal carried by the hinged end."""
    h = model.hinge_axis[i]
    e1 = jnp.cross(h, jnp.where(jnp.abs(h[0]) < 0.9, jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0])))
    e1 = e1 / jnp.linalg.norm(e1)
    Cn, Ce = rotation_rodrigues(th_node), rotation_rodrigues(th_end)
    return Cn @ h, Cn @ e1, Cn @ jnp.cross(h, e1), Ce @ h, Ce @ e1


def _hinge(model: BeamModel, i: int, end_in, end_out):
    """Six equations of hinge ``i``: equal displacements, the hinge axis shared by both sides, and the moment about
    it carried by the hinged end equal to the spring moment ``hinge_k`` x angle."""
    hn, a1, a2, he, b1 = _hinge_frame(model, i, end_in[3:], -end_out[9:12])
    angle = jnp.arctan2(jnp.dot(a2, b1), jnp.dot(a1, b1))
    turn = jnp.stack([jnp.dot(a1, he), jnp.dot(a2, he), jnp.dot(hn, end_out[3:6]) - model.hinge_k[i] * angle])
    return jnp.concatenate([end_in[:3] + end_out[6:9], turn])


def _node_equations(model: BeamModel, x, L, R, load, Ft, Mt):
    """Equations at the nodes of a branched model, in node order.

    Root: the reaction balances every element that starts there, and those elements start with zero displacement.
    Other nodes: balance of the incoming end, the outgoing ends and the loads; then one continuity block per outgoing
    end (rigid joint or hinge), and the free-end unknowns where no element starts.
    """
    n = model.n_el
    out = [[e for e in range(n) if model.start[e] == j] for j in range(n + 1)]
    free = {j: i for i, j in enumerate(model.free_nodes)}
    hinged = {e: i for i, e in enumerate(model.hinge)}
    tips = free_ends(model, x)
    rows = [sum(L[e][:6] for e in out[0]) - x[:6]]
    rows += [_hinge(model, hinged[e], jnp.zeros(6), L[e]) if e in hinged else L[e][6:] for e in out[0]]
    for j in range(1, n + 1):
        eq = R[j - 1][:6] + sum((L[e][:6] for e in out[j]), jnp.zeros(6))
        if load is not None:
            eq = eq + load[j - 1]
        if j == model.free_nodes[0]:
            eq = eq + jnp.concatenate([Ft, Mt])
        rows.append(eq)
        if j in free:
            rows.append(R[j - 1][6:] - tips[free[j]])
        rows += [_hinge(model, hinged[e], R[j - 1][6:], L[e]) if e in hinged else R[j - 1][6:] + L[e][6:] for e in out[j]]
    return jnp.concatenate(rows)


def _element_fn(model: BeamModel, flight: FlightCondition):
    """:func:`element_residual` for this model, after checking its options against the aero model."""
    aero = Aero(model.aero)
    if model.flap_id and aero not in (Aero.NONE, Aero.QUASI_STEADY_ADDED_MASS, Aero.PETERS):
        raise ValueError("flap loads are implemented for the quasi-steady and Peters models only")
    if model.polar_id and aero != Aero.NONE and (aero != Aero.STEADY or flight.viscosity is None):
        raise ValueError("tables need the steady model and FlightCondition.viscosity")
    polar = (model.polar_coef, model.polar_grid) if model.polar_id else None
    return partial(element_residual, aero=model.aero, ns=model.n_states, flaps=bool(model.flap_id), polar=polar)


def residual(x: jnp.ndarray, xdot: jnp.ndarray, model: BeamModel, flight: FlightCondition) -> jnp.ndarray:
    """Full aeroelastic residual ``R(x, xdot)`` (root clamped; loads at the nodes, bars, branches and hinges)."""
    root, E, tip = split_state(model, x)
    _, Ed, _ = split_state(model, xdot)
    L, R, I = jax.vmap(_element_fn(model, flight), in_axes=(0, 0, 0, None))(E, Ed, _element_data(model, flight), flight)

    lf = flight.load_factor
    Ft, Mt = lf * flight.tip_force, lf * flight.tip_moment
    if flight.tip_follower:
        Ctip = rotation_rodrigues(tip[3:]) @ model.Cab[model.free_nodes[0] - 1]
        Ft, Mt = Ctip @ Ft, Ctip @ Mt

    load = None
    if flight.node_force is not None or flight.node_moment is not None or model.bar_node:
        load = jnp.zeros((model.n_el, 6))  # force and moment at the nodes after the root
        if flight.node_force is not None:
            load = load.at[:, :3].add(lf * flight.node_force)
        if flight.node_moment is not None:
            load = load.at[:, 3:].add(lf * flight.node_moment)
        if model.bar_node:
            force, moment, _ = bar_forces(model, x)
            load = load.at[jnp.asarray(model.bar_node) - 1].add(jnp.concatenate([force, moment], axis=1))
            for i, far in enumerate(model.bar_to):  # far end on another node: the opposite force there
                if far:
                    load = load.at[far - 1, :3].add(-force[i])
    if model.start:
        return jnp.concatenate([_node_equations(model, x, L, R, load, Ft, Mt), I.ravel()])
    eq_root = L[0] + jnp.concatenate([-root, jnp.zeros(6)])  # clamped: u = theta = 0
    eq_mid = R[:-1] + L[1:]
    eq_tip = R[-1] + jnp.concatenate([Ft, Mt, -tip])
    if load is not None:
        eq_mid = eq_mid.at[:, :6].add(load[:-1])
        eq_tip = eq_tip.at[:6].add(load[-1])
    return jnp.concatenate([eq_root, eq_mid.ravel(), eq_tip, I.ravel()])


def _deformed_axes(model: BeamModel, E):
    """Deformed section axes of every element (frame a)."""
    return jax.vmap(lambda xe, Cab: rotation_rodrigues(xe[3:6]) @ Cab)(E, model.Cab)


def element_end_loads(model: BeamModel, x: jnp.ndarray, flight: FlightCondition):
    """Force and moment carried across the start and the end of every element of a static solution: the resultant of
    the loads beyond that end, towards the free ends, the moment taken about that end.

    Returns ``(start, end)``, each ``(n_el, 6)`` = (F1, F2, F3, M1, M2, M3) in the element's deformed section axes
    (``x_b`` along the beam: F1 axial, M1 torsion). These are the end terms of the element equations, so at every node
    the incoming end balances the outgoing starts and the node loads.
    """
    _, E, _ = split_state(model, x)
    L, R, _ = jax.vmap(_element_fn(model, flight), in_axes=(0, 0, 0, None))(E, jnp.zeros_like(E), _element_data(model, flight), flight)
    C = _deformed_axes(model, E)
    local = jax.vmap(lambda c, v: jnp.concatenate([c.T @ v[:3], c.T @ v[3:6]]))
    return local(C, L[:, :6]), local(C, -R[:, :6])


def strip_coefficients(model: BeamModel, x: jnp.ndarray, flight: FlightCondition):
    """Angle of attack less ``alpha0`` (rad), Reynolds number (NaN without ``viscosity``) and steady section
    coefficients of every strip at a steady state: ``(alpha, re, cl, cd, cm)``, each ``(n_el,)``. The angle is the one
    the steady model reads: that of the section to the flow, less the velocity of the strip along its lift direction /
    ``velocity`` (frame motion ``omega_a``, ``v_a``). Coefficients from the tables where the model has them, else
    ``a0 alpha``, ``cd0`` and ``cm0`` (lift and moment divided by the Prandtl-Glauert factor). Flap loads are not
    included."""
    _, E, _ = split_state(model, x)
    C = _deformed_axes(model, E)
    d_lift, _, alpha = jax.vmap(_strip_axes, in_axes=(0, None))(C, flight.flow_direction)
    V = jnp.einsum("eij,ej->ei", model.minv[:, :3], E[:, 12:18])  # strip velocity, section axes
    v = flight.velocity * alpha - jnp.einsum("eij,ej,ei->e", C, V, d_lift)  # as element_residual
    alpha = v / jnp.where(flight.velocity > 0, flight.velocity, 1.0) - model.alpha0
    re = flight.rho * flight.velocity * model.chord / (jnp.nan if flight.viscosity is None else flight.viscosity)
    beta = aerodynamics.prandtl_glauert(flight.velocity, flight.speed_of_sound)
    c = jnp.stack([model.a0 * alpha / beta, model.cd0, model.cm0 / beta], axis=1)
    if model.polar_id:
        if flight.viscosity is None:
            raise ValueError("tables need FlightCondition.viscosity")
        pid = jnp.asarray(model.polar_id)
        read = jax.vmap(aerodynamics.polar_coefficients, in_axes=(None, None, 0, 0, 0))
        c = jnp.where((pid >= 0)[:, None], read(model.polar_coef, model.polar_grid, alpha, re, jnp.maximum(pid, 0)), c)
    return alpha, re, c[:, 0], c[:, 1], c[:, 2]


def tangent_matrices(x: jnp.ndarray, model: BeamModel, flight: FlightCondition):
    """Linearisation about a steady state: ``K = dR/dx`` and ``M = dR/dxdot``."""
    xd = jnp.zeros_like(x)
    K = jax.jacfwd(residual, argnums=0)(x, xd, model, flight)
    M = jax.jacfwd(residual, argnums=1)(x, xd, model, flight)
    return K, M


def flap_input_matrices(x: jnp.ndarray, model: BeamModel, flight: FlightCondition):
    """Derivatives of the residual about a steady state with respect to the flap angles, rates and accelerations.

    Returns ``(B0, B1, B2)``, each ``(n_dof, n_flaps)``: ``K dx + M dxdot + B0 delta + B1 delta_dot + B2 delta_ddot = 0``.
    """
    if not model.n_flaps:
        return (jnp.zeros((model.n_dof, 0)),) * 3
    f0 = jnp.zeros((model.n_flaps, 3)) if flight.flap is None else jnp.asarray(flight.flap)
    J = jax.jacfwd(lambda f: residual(x, jnp.zeros_like(x), model, flight.replace(flap=f)))(f0)
    return J[:, :, 0], J[:, :, 1], J[:, :, 2]


def zero_state(model: BeamModel) -> jnp.ndarray:
    return jnp.zeros(model.n_dof)


# --------------------------------------------------------------------------------------
# post-processing helpers
# --------------------------------------------------------------------------------------
def _ends(model: BeamModel, x: jnp.ndarray):
    """Displacement and rotation at the start and at the end of every element: ``u0, th0, u1, th1``, each ``(n_el, 3)``."""
    _, E, _ = split_state(model, x)

    def ends(xe, dL, Cab, flex):
        th = xe[3:6]
        CTCab = rotation_rodrigues(th) @ Cab
        gam = flex[:3] @ xe[6:12] + E1
        kap = flex[3:] @ xe[6:12]
        hL = 0.5 * dL
        du = hL * (CTCab @ gam - Cab[:, 0])
        t = hL * (Cab @ kap)
        dth = t + 0.5 * jnp.cross(th, t) + 0.25 * th * jnp.dot(th, t)
        return xe[0:3] - du, th - dth, xe[0:3] + du, th + dth

    return jax.vmap(ends)(E, model.dL, model.Cab, model.flex)


def node_displacements(model: BeamModel, x: jnp.ndarray):
    """Nodal displacements and Rodrigues rotations (``n_el + 1`` nodes, frame a)."""
    _, _, u1, t1 = _ends(model, x)
    if model.start:  # branched: every node after the root is the end of one element
        return jnp.concatenate([jnp.zeros((1, 3)), u1]), jnp.concatenate([jnp.zeros((1, 3)), t1])
    tip = split_state(model, x)[2]
    u_nodes = jnp.concatenate([jnp.zeros((1, 3)), u1[:-1], tip[None, :3]])
    th_nodes = jnp.concatenate([jnp.zeros((1, 3)), t1[:-1], tip[None, 3:]])
    return u_nodes, th_nodes


def hinge_angles(model: BeamModel, x: jnp.ndarray):
    """Turn of every hinged element about its hinge axis, relative to the node that carries it (rad)."""
    _, t0, _, t1 = _ends(model, x)
    out = []
    for i, e in enumerate(model.hinge):
        j = model.start[e]
        _, a1, a2, _, b1 = _hinge_frame(model, i, t1[j - 1] if j else jnp.zeros(3), t0[e])
        out.append(jnp.arctan2(jnp.dot(a2, b1), jnp.dot(a1, b1)))
    return jnp.stack(out)


def node_positions(model: BeamModel, x: jnp.ndarray | None = None):
    """Undeformed (``x=None``) or deformed nodal positions in frame ``a``."""
    pts = model.node_p0()
    if x is None:
        return pts
    u, _ = node_displacements(model, x)
    return pts + u


def bar_forces(model: BeamModel, x: jnp.ndarray):
    """Loads of the pin-ended bars on their nodes and the bar tensions (see :meth:`BeamModel.with_bar`).

    Returns ``(force (m, 3), moment about the node (m, 3), tension (m,))`` in frame a, N and N m; the tension is
    ``k`` x (current length - undeformed length), negative in compression, along the current line of the bar.
    A bar whose far end is another node (``bar_to``) pulls that node with the opposite force.
    """
    nodes = jnp.asarray(model.bar_node)
    pts = model.node_p0()
    p0 = pts[nodes]
    u, th = node_displacements(model, x)
    arm = jax.vmap(lambda t, r: rotation_rodrigues(t) @ r)(th[nodes], model.bar_arm)  # node to attachment, deformed
    far0 = jnp.stack([pts[t] if t else model.bar_anchor[i] for i, t in enumerate(model.bar_to)])
    far = jnp.stack([pts[t] + u[t] if t else model.bar_anchor[i] for i, t in enumerate(model.bar_to)])
    d = p0 + u[nodes] + arm - far
    length = jnp.linalg.norm(d, axis=1)
    tension = model.bar_k * (length - jnp.linalg.norm(p0 + model.bar_arm - far0, axis=1))
    force = -(tension / length)[:, None] * d
    return force, jnp.cross(arm, force), tension


def convert_state(x: jnp.ndarray, model_from: BeamModel, model_to: BeamModel) -> jnp.ndarray:
    """Map a state between models that differ only by their aerodynamic states (e.g. Peters -> wind-off).

    Structural unknowns are copied; aerodynamic states are dropped or set to zero.
    """
    root, E, _ = split_state(model_from, x)
    tip = free_ends(model_from, x).ravel()
    ns = model_to.n_states
    Es = E[:, :18]
    if ns:
        Es = jnp.concatenate([Es, jnp.zeros((E.shape[0], ns))], axis=1)
    return jnp.concatenate([root, Es.ravel(), tip])
