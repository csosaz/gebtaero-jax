"""Wing geometry (frames, sections) and its discretisation into beam elements.

Frame ``a`` is the aircraft frame attached to the wing root: ``x_a`` points
forward (flight direction), ``y_a`` along the right wing and ``z_a`` down.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum

import jax
import jax.numpy as jnp
import numpy as np

from . import aerodynamics
from ._pytree import pytree_dataclass, static_field
from .cross_section import CrossSection, mass_matrix


class Aero(IntEnum):
    """Strip aerodynamic model.

    Values 0-3 are GEBTAero's ``aero_flag``; 4-5 come from Aeroelasticity.jl.
    """

    NONE = 0
    QUASI_STEADY = 1  # GEBTAero legacy quasi-steady (no apparent mass)
    QUASI_STEADY_ADDED_MASS = 2  # = Aeroelasticity.jl ``QuasiSteady``
    PETERS = 3  # Peters finite-state inflow (6 states) = Aeroelasticity.jl ``Peters{6}``
    STEADY = 4  # Aeroelasticity.jl ``Steady`` thin-airfoil theory
    WAGNER = 5  # Aeroelasticity.jl ``Wagner`` (Jones approximation, 2 states)


N_INFLOW_STATES = 6
N_AERO_STATES = {Aero.PETERS: N_INFLOW_STATES, Aero.WAGNER: 2}


@pytree_dataclass
class Frame:
    """Undeformed cross-section frame ``b`` expressed in frame ``a`` (``Cab``; columns = x_b, y_b, z_b)."""

    Cab: jnp.ndarray

    @staticmethod
    def from_axis(axis=(0.0, 1.0, 0.0), twist=0.0) -> Frame:
        """GEBTAero's ``Frame(Axis, Twist)``.

        ``x_b`` is the (normalised) wing axis oriented outboard (+y_a),
        ``y_b = x_b x z_a`` (towards the leading edge for an unswept wing),
        ``z_b = x_b x y_b``, then a rotation ``twist`` (rad) about ``x_b``.
        """
        axis = jnp.asarray(axis, dtype=float)
        xb = jnp.where(axis[1] > 0, axis, -axis)
        xb = xb / jnp.linalg.norm(xb)
        za = jnp.array([0.0, 0.0, 1.0])
        yb = jnp.cross(xb, za)
        yb = yb / jnp.linalg.norm(yb)
        zb = jnp.cross(xb, yb)
        a = jnp.cos(0.5 * twist)
        w = xb * jnp.sin(0.5 * twist)
        yb = yb + 2 * a * jnp.cross(w, yb) + 2 * jnp.cross(w, jnp.cross(w, yb))
        zb = zb + 2 * a * jnp.cross(w, zb) + 2 * jnp.cross(w, jnp.cross(w, zb))
        return Frame(jnp.stack([xb, yb, zb], axis=1))

    @staticmethod
    def from_angles(sweep=0.0, dihedral=0.0, twist=0.0) -> Frame:
        """Convenience: wing axis from sweep (positive aft) and dihedral (positive up), in rad."""
        axis = jnp.array(
            [-jnp.sin(sweep), jnp.cos(sweep) * jnp.cos(dihedral), -jnp.sin(dihedral)]
        )
        return Frame.from_axis(axis, twist)

    @property
    def axis(self):
        return self.Cab[:, 0]


@pytree_dataclass
class WingSection:
    """A straight wing segment between two key points (GEBTAero ``WingSection``).

    Parameters
    ----------
    chord : chord length (m)
    a : Theodorsen parameter, position of the reference axis from mid-chord in
        semi-chords (positive towards the trailing edge)
    length : segment length (m)
    cross_section : :class:`CrossSection`
    frame : :class:`Frame`
    n_elements : number of finite elements in the segment
    a0, alpha0, cm0, cd0 : section lift slope, zero-lift angle, moment and drag
        coefficients (Aeroelasticity.jl section parameters)
    damping : (6,) stiffness-proportional structural damping coefficients
        (GXBeam convention), zero by default
    """

    chord: float
    a: float
    length: float
    cross_section: CrossSection
    frame: Frame
    n_elements: int = static_field(default=10)
    a0: float = 2.0 * np.pi
    alpha0: float = 0.0
    cm0: float = 0.0
    cd0: float = 0.0
    damping: jnp.ndarray = None  # type: ignore[assignment]


@pytree_dataclass
class BeamModel:
    """Discretised wing: one entry per finite element (all arrays have leading dim ``n_el``)."""

    dL: jnp.ndarray  # (n,) element lengths
    Cab: jnp.ndarray  # (n,3,3) undeformed element frames
    coord: jnp.ndarray  # (n,3) element mid-points relative to the root
    flex: jnp.ndarray  # (n,6,6) flexibility matrices
    mass: jnp.ndarray  # (n,6,6) mass matrices
    chord: jnp.ndarray  # (n,)
    a: jnp.ndarray  # (n,)
    root: jnp.ndarray  # (3,) root position in frame a
    a0: jnp.ndarray = None  # type: ignore[assignment]  # (n,) lift slope
    alpha0: jnp.ndarray = None  # type: ignore[assignment]
    cm0: jnp.ndarray = None  # type: ignore[assignment]
    cd0: jnp.ndarray = None  # type: ignore[assignment]
    damping: jnp.ndarray = None  # type: ignore[assignment]  # (n,6)
    bar_anchor: jnp.ndarray = None  # type: ignore[assignment]  # (m,3) fixed ends of the bars, frame a
    bar_arm: jnp.ndarray = None  # type: ignore[assignment]  # (m,3) node to attachment point, undeformed, frame a
    bar_k: jnp.ndarray = None  # type: ignore[assignment]  # (m,) axial stiffness E A / L (N/m)
    hinge_axis: jnp.ndarray = None  # type: ignore[assignment]  # (h,3) hinge axes, undeformed, frame a
    hinge_k: jnp.ndarray = None  # type: ignore[assignment]  # (h,) torsional spring of each hinge (N m/rad)
    flap_c: jnp.ndarray = None  # type: ignore[assignment]  # (n,) flap hinge from mid-chord, semi-chords; 1 = no flap
    flap_S: jnp.ndarray = None  # type: ignore[assignment]  # (n,) flap static moment about its hinge per span (kg)
    flap_I: jnp.ndarray = None  # type: ignore[assignment]  # (n,) flap moment of inertia about its hinge per span (kg m)
    polar_coef: jnp.ndarray = None  # type: ignore[assignment]  # (p,3,n_alpha,n_re) B-spline coefficients of cl, cd, cm
    polar_grid: jnp.ndarray = None  # type: ignore[assignment]  # (2,2) first value and step of alpha (rad), log10 Re
    aero: int = static_field(default=int(Aero.PETERS))
    flap_id: tuple = static_field(default=())  # flap of every element, -1 for none; () = no flaps
    polar_id: tuple = static_field(default=())  # table of every element, -1 for none; () = no tables
    bar_node: tuple = static_field(default=())  # node of each bar (1 .. n_el)
    bar_to: tuple = static_field(default=())  # node of the far end of each bar; 0 = the fixed point bar_anchor
    start: tuple = static_field(default=())  # start node of every element; () = a chain (element i starts at node i)
    hinge: tuple = static_field(default=())  # elements whose start is hinged to its node

    def __post_init__(self):
        n = self.dL.shape[0]
        for k, shape in (("bar_anchor", (0, 3)), ("bar_arm", (0, 3)), ("bar_k", (0,)), ("hinge_axis", (0, 3)), ("hinge_k", (0,))):
            if getattr(self, k) is None:
                object.__setattr__(self, k, jnp.zeros(shape))
        defaults = {"a0": 2 * np.pi, "alpha0": 0.0, "cm0": 0.0, "cd0": 0.0, "flap_c": 1.0, "flap_S": 0.0, "flap_I": 0.0}
        for k, v in defaults.items():
            if getattr(self, k) is None:
                object.__setattr__(self, k, jnp.full((n,), v))
        if self.damping is None:
            object.__setattr__(self, "damping", jnp.zeros((n, 6)))

    @property
    def n_el(self) -> int:
        return int(self.dL.shape[0])

    @property
    def n_states(self) -> int:
        return N_AERO_STATES.get(Aero(self.aero), 0)

    @property
    def n_flaps(self) -> int:
        return max(self.flap_id, default=-1) + 1

    @property
    def n_polars(self) -> int:
        return 0 if self.polar_coef is None else int(self.polar_coef.shape[0])

    @property
    def n_elem_dof(self) -> int:
        return 18 + self.n_states

    @property
    def n_dof(self) -> int:
        return 6 + self.n_el * self.n_elem_dof + 6 * len(self.free_nodes)

    @property
    def free_nodes(self) -> tuple:
        """Nodes where no element starts (the free ends), in node order. Node ``j >= 1`` is the end of element ``j - 1``."""
        if not self.start:
            return (self.n_el,)
        starts = set(self.start)
        return tuple(j for j in range(1, self.n_el + 1) if j not in starts)

    def node_p0(self) -> jnp.ndarray:
        """Undeformed node positions ``(n_el + 1, 3)`` in frame a."""
        step = self.dL[:, None] * self.Cab[:, :, 0]
        if not self.start:
            return jnp.concatenate([self.root[None], self.root + jnp.cumsum(step, axis=0)])
        pts = [self.root]
        for e, s in enumerate(self.start):
            pts.append(pts[s] + step[e])
        return jnp.stack(pts)

    @property
    def minv(self) -> jnp.ndarray:
        return jnp.linalg.inv(self.mass)

    def with_aero(self, aero: Aero | int) -> BeamModel:
        return self.replace(aero=int(aero))

    def with_point_mass(self, s, mass, offset=(0.0, 0.0), inertia=(0.0, 0.0, 0.0), exact=False) -> BeamModel:
        """Add a concentrated mass (motor, boom, pod, store) to the element containing arclength ``s``.

        The mass is smeared over that element (consistent with the element's one-point quadrature). With
        ``exact=True`` it is shared between the two elements whose mid-points bracket ``s`` so that its centre of
        gravity stays at ``s`` whatever the mesh (all in the first or last element beyond their mid-points).

        Parameters
        ----------
        s : arclength from the root along the beam (m)
        mass : kg
        offset : ``(y_b, z_b)`` position of its CG in the cross-section frame (m), ``y_b`` towards the
            leading edge
        inertia : own mass moments of inertia ``(I_xx, I_yy, I_zz)`` about its CG, frame b (kg m^2)
        """
        edges = jnp.concatenate([jnp.zeros(1), jnp.cumsum(self.dL)])
        e = jnp.clip(jnp.searchsorted(edges, s, side="right") - 1, 0, self.n_el - 1)
        onehot = (jnp.arange(self.n_el) == e).astype(float)  # trace-safe (works inside jit/grad)
        if exact:
            mid = jnp.cumsum(self.dL) - 0.5 * self.dL
            onehot = jax.vmap(lambda col: jnp.interp(s, mid, col))(jnp.eye(self.n_el))
        y, z = offset
        Ixx, Iyy, Izz = inertia
        M = mass_matrix(mass, mass * z**2, mass * y**2, mass * y * z, -y, z)
        M = M + jnp.diag(jnp.array([0.0, 0.0, 0.0, Ixx, Iyy, Izz]))
        return self.replace(mass=self.mass + onehot[:, None, None] * M[None] / self.dL[:, None, None])

    def with_bar(self, node: int, anchor, k, attach=None, to_node: int = 0) -> BeamModel:
        """Add a pin-ended bar (axial stiffness only) between a node and a fixed point or another node; call again
        for more bars.

        Parameters
        ----------
        node : index of the node that carries the bar, 1 .. n_el (see :meth:`node_arclength`)
        anchor : (3,) position of the fixed end in frame a (m); None when ``to_node`` is given
        k : axial stiffness of the bar, ``E A / L`` (N/m)
        attach : (3,) undeformed position in frame a of the bar's end on the beam, rigidly tied to the node;
            the node itself by default
        to_node : node that carries the far end of the bar, in place of a fixed point
        """
        assert 1 <= node <= self.n_el and 0 <= to_node <= self.n_el, "the bar must be carried by nodes after the root"
        p0 = self.node_p0()[node]
        arm = jnp.zeros(3) if attach is None else jnp.asarray(attach, dtype=float) - p0
        anchor = jnp.zeros(3) if to_node else anchor
        return self.replace(
            bar_node=(*self.bar_node, int(node)),
            bar_to=(*self.bar_to, int(to_node)),
            bar_anchor=jnp.concatenate([self.bar_anchor, jnp.asarray(anchor, dtype=float)[None]]),
            bar_arm=jnp.concatenate([self.bar_arm, arm[None]]),
            bar_k=jnp.concatenate([self.bar_k, jnp.asarray(k, dtype=float).reshape(1)]),
        )

    def with_flap(self, elements, c, S=0.0, I=0.0) -> BeamModel:
        """Add a trailing-edge flap on the given elements; call again for more flaps (numbered 0, 1, ... in call
        order). Flap ``k`` moves with ``FlightCondition.flap[k]`` = (angle, rate, acceleration), positive trailing
        edge down. Its mass must already be in the cross-section mass; ``S`` and ``I`` add the inertia of its
        rotation (Theodorsen 1935, NACA Rep. 496, p. 9). Strip loads: quasi-steady and Peters models only.

        Parameters
        ----------
        elements : indices of the elements that carry the flap (e.g. those whose mid-points lie in a span range)
        c : hinge position from mid-chord in semi-chords, positive aft (``1 - 2 E`` for a flap of chord ratio E)
        S : static moment of the flap about its hinge per unit span (kg), positive with its mass aft of the hinge
        I : moment of inertia of the flap about its hinge per unit span (kg m)
        """
        ids = list(self.flap_id or (-1,) * self.n_el)
        e = np.asarray(elements, dtype=int)
        assert len(e) and all(ids[i] < 0 for i in e), "a flap needs elements, each with one flap at most"
        for i in e:
            ids[i] = self.n_flaps
        put = lambda arr, v: arr.at[e].set(v)
        return self.replace(flap_id=tuple(ids), flap_c=put(self.flap_c, c), flap_S=put(self.flap_S, S),
                            flap_I=put(self.flap_I, I))

    def with_polar(self, elements, alpha, log10_re, cl, cd, cm) -> BeamModel:
        """Read the steady loads of the given elements from tables of section lift, drag and quarter-chord moment
        coefficients; call again for other airfoils, on the same grid (tables numbered 0, 1, ... in call order).

        The tables ``(n_alpha, n_re)`` are read through their quintic B-spline at the strip angle less ``alpha0`` and
        the strip Reynolds number (``FlightCondition.viscosity``). Steady model only; ``a0``, ``cd0`` and ``cm0`` of
        these elements are unused and no Prandtl-Glauert factor is applied (the table holds its own Mach number).
        Angles and Reynolds numbers are clipped two steps inside the edges of the grids, which need six points each.

        Parameters
        ----------
        elements : indices of the elements that carry this airfoil
        alpha : uniform grid of angle of attack (rad)
        log10_re : uniform grid of log10 of the Reynolds number
        cl, cd, cm : coefficient tables
        """
        grid = np.array([[g[0], (g[-1] - g[0]) / (len(g) - 1)] for g in (np.asarray(alpha, float), np.asarray(log10_re, float))])
        assert all(np.allclose(np.diff(g), d) for g, d in zip((alpha, log10_re), grid[:, 1])), "uniform grids only"
        coef = aerodynamics.polar_spline(cl, cd, cm)[None]
        assert min(coef.shape[2:]) > aerodynamics.POLAR_DEGREE, "each grid needs POLAR_DEGREE + 1 points"
        if self.polar_coef is not None:
            assert np.allclose(grid, self.polar_grid) and coef.shape[1:] == self.polar_coef.shape[1:], "one grid per model"
            coef = np.concatenate([self.polar_coef, coef])
        ids, e = list(self.polar_id or (-1,) * self.n_el), [int(i) for i in elements]
        assert all(ids[i] < 0 for i in e), "an element reads one table at most"
        for i in e:
            ids[i] = self.n_polars
        return self.replace(polar_id=tuple(ids), polar_coef=jnp.asarray(coef), polar_grid=jnp.asarray(grid))

    def with_branch(self, other: BeamModel, node: int, hinge_axis=None, hinge_k=0.0) -> BeamModel:
        """Join another beam to a node: its first element starts at that node and its last node is a new free end.

        The joint is rigid (the two beams keep their angle) unless ``hinge_axis`` is given: the branch then turns
        about that axis, which is carried by the node, against a torsional spring. Add point masses to each beam
        before joining. Elements, and so nodes, of ``other`` are numbered after those of this model.

        Parameters
        ----------
        other : the beam to join, a chain as built by :func:`straight_wing` or :meth:`Wing.discretize`; its own
            root position is ignored
        node : node of this model that carries it, 0 .. n_el (0: clamped at the root)
        hinge_axis : (3,) hinge axis in frame a, undeformed; None for a rigid joint
        hinge_k : torsional stiffness of the hinge (N m/rad); 0 for a free hinge
        """
        assert 0 <= node <= self.n_el and other.aero == self.aero and not other.start and not other.bar_node
        n = self.n_el
        shift = self.node_p0()[node] - self.root
        cat = lambda a, b: jnp.concatenate([a, b])
        new = {k: cat(getattr(self, k), getattr(other, k)) for k in ("dL", "Cab", "flex", "mass", "chord", "a", "a0", "alpha0",
                                                                    "cm0", "cd0", "damping", "flap_c", "flap_S", "flap_I")}
        new["coord"] = cat(self.coord, other.coord + shift)
        after = lambda mine, its, count: (*(mine or (-1,) * n), *(i + count if i >= 0 else -1 for i in (its or (-1,) * other.n_el)))
        if self.flap_id or other.flap_id:  # the branch's flaps are numbered after these
            new["flap_id"] = after(self.flap_id, other.flap_id, self.n_flaps)
        if self.polar_id or other.polar_id:  # and its tables, on the same grid
            new["polar_id"] = after(self.polar_id, other.polar_id, self.n_polars)
            both = [m for m in (self, other) if m.polar_id]
            assert len(both) == 1 or np.allclose(self.polar_grid, other.polar_grid), "one grid per model"
            new["polar_coef"] = jnp.concatenate([m.polar_coef for m in both])
            new["polar_grid"] = both[0].polar_grid
        new["start"] = (*(self.start or range(n)), int(node), *range(n + 1, n + other.n_el))
        if hinge_axis is not None:
            axis = jnp.asarray(hinge_axis, dtype=float)
            new["hinge"] = (*self.hinge, n)
            new["hinge_axis"] = cat(self.hinge_axis, (axis / jnp.linalg.norm(axis))[None])
            new["hinge_k"] = cat(self.hinge_k, jnp.asarray(hinge_k, dtype=float).reshape(1))
        return self.replace(**new)

    def node_arclength(self) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(np.asarray(self.dL))])


@pytree_dataclass
class Wing:
    """Chain of :class:`WingSection` clamped at the root (GEBTAero ``Wing``)."""

    sections: tuple
    root: jnp.ndarray = None  # type: ignore[assignment]
    name: str = static_field(default="wing")

    def __post_init__(self):
        if self.root is None:
            object.__setattr__(self, "root", jnp.zeros(3))
        object.__setattr__(self, "sections", tuple(self.sections))

    @staticmethod
    def from_sections(sections: Sequence[WingSection], root=None, name: str = "wing") -> Wing:
        return Wing(tuple(sections), jnp.zeros(3) if root is None else jnp.asarray(root, float), name)

    def key_points(self) -> jnp.ndarray:
        kps = [self.root]
        for s in self.sections:
            kps.append(kps[-1] + s.frame.axis * s.length)
        return jnp.stack(kps)

    @property
    def weight(self):
        return 9.81 * sum(s.length * s.cross_section.mass_per_length for s in self.sections)

    @property
    def surface(self):
        return sum(s.length * s.chord for s in self.sections)

    def discretize(self, aero: Aero | int = Aero.PETERS) -> BeamModel:
        """Mesh every section into ``n_elements`` equal elements."""
        dL, Cab, coord, flex, mass, chord, a = [], [], [], [], [], [], []
        a0, alpha0, cm0, cd0, damp = [], [], [], [], []
        start = jnp.zeros(3)
        for s in self.sections:
            n = s.n_elements
            seg = s.frame.axis * s.length
            frac = (jnp.arange(n) + 0.5) / n
            dL.append(jnp.full((n,), s.length / n))
            Cab.append(jnp.broadcast_to(s.frame.Cab, (n, 3, 3)))
            coord.append(start[None, :] + frac[:, None] * seg[None, :])
            flex.append(jnp.broadcast_to(s.cross_section.flexibility, (n, 6, 6)))
            mass.append(jnp.broadcast_to(s.cross_section.mass, (n, 6, 6)))
            chord.append(jnp.full((n,), s.chord))
            a.append(jnp.full((n,), s.a))
            a0.append(jnp.full((n,), s.a0))
            alpha0.append(jnp.full((n,), s.alpha0))
            cm0.append(jnp.full((n,), s.cm0))
            cd0.append(jnp.full((n,), s.cd0))
            d = jnp.zeros(6) if s.damping is None else jnp.broadcast_to(jnp.asarray(s.damping, float), (6,))
            damp.append(jnp.broadcast_to(d, (n, 6)))
            start = start + seg
        cat = lambda xs: jnp.concatenate([jnp.asarray(x, dtype=float) for x in xs], axis=0)
        return BeamModel(
            dL=cat(dL),
            Cab=cat(Cab),
            coord=cat(coord),
            flex=cat(flex),
            mass=cat(mass),
            chord=cat(chord),
            a=cat(a),
            root=jnp.asarray(self.root, dtype=float),
            a0=cat(a0),
            alpha0=cat(alpha0),
            cm0=cat(cm0),
            cd0=cat(cd0),
            damping=cat(damp),
            aero=int(aero),
        )


def straight_wing(
    cross_section: CrossSection,
    span: float,
    chord: float,
    a: float = 0.0,
    n_elements: int = 10,
    sweep: float = 0.0,
    dihedral: float = 0.0,
    twist: float = 0.0,
    aero: Aero | int = Aero.PETERS,
    **section_kw,
) -> BeamModel:
    """One-liner for the common uniform cantilever wing.

    Extra keywords (``a0``, ``alpha0``, ``cm0``, ``cd0``, ``damping``) are
    forwarded to :class:`WingSection`.
    """
    frame = Frame.from_angles(sweep, dihedral, twist)
    sec = WingSection(chord, a, span, cross_section, frame, n_elements, **section_kw)
    return Wing.from_sections([sec]).discretize(aero)
