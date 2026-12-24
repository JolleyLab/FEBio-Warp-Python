"""From a FEBio <material> in the central model to a material of this layer.

This is the one place where the model (febio_warp.model, FEBio names and
records as read from a .feb file) meets the material layer (model.py,
compose.py). Compile, the coverage report and the verification tests all go
through `bind_material`, so a FEBio material type is interpreted in one way.

FEBio counterpart: the material factory and FEMaterial::Init, which build a
material object from the input, validate its parameters and evaluate its
material axes
(https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEMaterial.cpp,
 https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEElasticMixture.cpp).

What is interpreted
    type                the registered model with that FEBio type string
    "solid mixture"     its <solid> children, composed with compose.solid_mixture;
                        children are labelled solid[0], solid[1], ... in file
                        order, so a parameter is named "solid[0].E". The
                        mixture's own mat_axis is composed with the axes of
                        each solid, as FEMaterial::GetLocalCS does
    "uncoupled solid mixture"
                        its <solid> children, all uncoupled, composed with
                        compose.uncoupled_solid_mixture; the mixture's own k
                        and pressure_model. A child may leave its k out
                        (FEBio wants it zero there)
    "prestrain elastic", "uncoupled prestrain elastic"
                        the <elastic> child at F Fp (prestrain.py), with the
                        generator "prestrain gradient": `ramp`, and `F0` as
                        nine numbers or as a map of one matrix per element
                        (<ElementData data_type="mat3">); or the generator
                        "in-situ stretch", a stretch along the fiber of the
                        child, one number or one per element. The child's
                        parameters are named "elastic.E"
    float parameters    by FEBio tag; range-checked as FEBio does at Init. One
                        an input leaves out takes FEBio's default where the
                        model records it (`param_defaults`)
    lc="id"             the parameter follows that load controller of the model
                        (FEBio: the curve value multiplies the parameter)
    density             kept on the material; no constitutive kernel reads it
    mat_axis            type "vector" (a, d), built as FEMat3dVectorMap does;
                        type "local" (three node numbers), one frame per
                        element as FEMat3dLocalElementMap builds it, filled
                        per part (element_maps). A part's <ElementData
                        type="mat_axis"> record replaces either, as in FEBio
    fiber               of a fiber material: type "vector" (<vector>) or
                        "angles" (<theta>, <phi> in degrees), a unit vector in
                        the frame of mat_axis; or "local", from one node of
                        each element to another
    pressure_model      of an uncoupled model, mixture or prestrain wrapper: any
                        of FEBio's four names (or 0 to 3), replacing the value
                        the model is built with (FEBio's constructor default)
    options             other int / bool / enum parameters must match the
                        option the model was built with

Anything else is returned as an issue under its FEBio name and is not
dropped, in keeping with the coverage report: a material with an issue of
status "not yet supported" does not run.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import warp as wp

from . import model as material_model
from . import models  # noqa: F401  (registers the models)
from . import prestrain as prestrain_material
from . import viscoelastic as viscoelastic_material
from .compose import UNCOUPLED_MIXTURE_TYPE, solid_mixture, uncoupled_solid_mixture
from .geometry import axes_from_element_vectors, axes_from_vectors
from .history import has_history
from .voigt import VI, VJ, zeros66
from .volumetric import PRESSURE_MODELS

NOT_SUPPORTED = "not yet supported"
NO_EFFECT = "no effect here"
IMPLEMENTED = "implemented"

# Tags a FEBio material may carry that are not constitutive parameters.
_STRUCTURAL = {"density", "mat_axis", "solid"}


@dataclass
class MaterialIssue:
    """One finding about a material, for the coverage report."""

    category: str  # "material" or "material parameter"
    febio_name: str
    status: str
    note: str = ""


@dataclass
class BoundMaterial:
    """A FEBio material resolved against the material layer.

    `material` is the layer's Material (model, parameter values, density and
    load curves). `geometry` holds the fields the model declares, as read from
    the input (for example {"mat_axis": 3x3}).
    """

    name: str
    febio_type: str
    material: material_model.Material
    geometry: dict = field(default_factory=dict)
    #: FEBio's material setting `tangent_scale`, for the models that have it
    #: (isotropic Lee-Sacks). It changes the tangent FEBio gives Newton and
    #: not the stress; an element applies it only where a run follows FEBio's
    #: iteration path (BrickDomain.apply_tangent_scale).
    tangent_scale: float = 1.0
    #: Geometry fields the input gives as a map over the elements, by the
    #: name of the <ElementData> record: {"prestrain": "F0_map"}. Filled per
    #: part by `with_element_axes`.
    maps: dict = field(default_factory=dict)

    @property
    def model(self) -> material_model.MaterialModel:
        return self.material.model

    @property
    def density(self) -> float:
        return self.material.density

    @property
    def time_dependent(self) -> bool:
        return bool(self.material.schedules)

    def param_values(self, time: float = 0.0) -> list:
        """Parameter values at `time`, in the order of the model's vector."""
        values = self.material.params_at(time)
        return [float(values[k]) for k in self.model.param_names]

    def geometry_array(self, count: int) -> np.ndarray:
        """(count, geometry_size) geometry rows, one per element or point."""
        return self.model.pack_geometry(count, **{k: np.asarray(v).ravel() for k, v in self.geometry.items()})

    def stress_and_tangent(self) -> Callable:
        """Cauchy stress and 6x6 spatial tangent in one call, for an element."""
        return one_pass(self.model)

    @property
    def has_history(self) -> bool:
        """True for a material an element calls through `model.update`, with
        a committed state per integration point (materials/history.py)."""
        return has_history(self.model)


_ONE_PASS = {}


def one_pass(model: material_model.MaterialModel) -> Callable:
    """`stress_and_tangent(F, g, p)` for any solid model.

    The model's own one-pass function where it has one. Otherwise the 6x6 is
    built from six tangent actions, as the exchange kernel does; the
    conformance checks compare the two routes for models that have both.
    """
    if has_history(model):
        raise TypeError(f"{model.name}: a model with history has no stress without a committed state; call its update")
    if model.stress_and_tangent is not None:
        return model.stress_and_tangent
    if model.name in _ONE_PASS:
        return _ONE_PASS[model.name]
    cauchy, action = model.cauchy, model.spatial_tangent_action

    def stress_and_tangent(F: Any, g: Any, p: Any):
        """Cauchy stress and the spatial tangent, column b being c : d for the
        b-th symmetric unit tensor d."""
        sigma = cauchy(F, g, p)
        half = F.dtype(0.5)
        c = zeros66(F)
        # Shear columns use (e_k e_l + e_l e_k) / 2, so the entry is c_ijkl
        # itself (FEBio's tens4ds convention), not engineering shear.
        for b in range(6):
            d = wp.matrix(shape=(3, 3), dtype=F.dtype)
            d[VI[b], VJ[b]] = d[VI[b], VJ[b]] + half
            d[VJ[b], VI[b]] = d[VJ[b], VI[b]] + half
            cd = action(F, d, g, p)
            for a in range(6):
                c[a, b] = cd[VI[a], VJ[a]]
        return sigma, c

    func = wp.func(stress_and_tangent, name=f"one_pass_{model.name}")
    _ONE_PASS[model.name] = func
    return func


def _with_pressure_model(model, value, issues, where):
    """`model` built with the pressure model the input names, or None.

    FEBio counterpart: FEUncoupledMaterial's enum parameter `pressure_model`
    ("default", "NIKE3D", "Abaqus", "Abaqus (GOH)", indices 0 to 3; the input
    may also give the index, FEFileSection::parseEnumParam). Its constructor
    sets 0, and a class may set another (FEHolzapfelGasserOgden sets 3); the
    input's value replaces it. The option selects code (volumetric.py), so
    a model with another value is a model of its own: the name carries the
    value, since the domains keep their kernels by the model's name.
    """
    text = str(value).strip()
    names = list(PRESSURE_MODELS)
    if text.isdigit() and int(text) < len(names):
        text = names[int(text)]
    if text not in PRESSURE_MODELS:
        issues.append(
            MaterialIssue(
                "material parameter",
                f"{where}.pressure_model",
                NOT_SUPPORTED,
                f"{value!r}; FEBio names {', '.join(names)} (or 0 to 3)",
            )
        )
        return None
    options = dict(model.options)
    if options.get("pressure_model") == text:
        return model
    options["pressure_model"] = text
    return replace(
        model,
        name=f"{model.name}__pressure_model_{PRESSURE_MODELS[text]}",
        options=tuple(options.items()),
    )


def _resolve_viscoelastic(record, issues, where, maps):
    """A "viscoelastic" record: the child under <elastic>, g0, and the
    relaxation terms g1..g6 and t1..t6, of which the model keeps those up to
    the last one whose coefficient is not zero (materials/viscoelastic.py)."""
    values, curves, geometry, density = {}, {}, {}, 0.0
    failed = None, values, curves, geometry, density
    label = viscoelastic_material.CHILD
    child = record.child(label)
    if child is None:
        issues.append(MaterialIssue("material", where, NOT_SUPPORTED, "no <elastic> material"))
        return failed
    inner: dict = {}
    cm, cv, cc, cg, _ = _resolve(child, issues, path=f"{label}.", maps=inner)
    if cm is None:
        return failed
    if has_history(cm) or cm.formulation != "coupled":
        issues.append(
            MaterialIssue(
                "material",
                where,
                NOT_SUPPORTED,
                "the <elastic> material must be a coupled material without history",
            )
        )
        return failed
    maps.update({name: (f"{label}.{geometry_field}", source) for name, (geometry_field, source) in inner.items()})
    own = {"g0": 1.0}
    own.update({f"g{i}": 0.0 for i in range(1, viscoelastic_material.MAX_TERMS + 1)})
    own.update({f"t{i}": 1.0 for i in range(1, viscoelastic_material.MAX_TERMS + 1)})
    given = {}
    for c in record.children:
        if c.tag == label:
            continue
        if c.tag == "density":
            density = float(c.value)
        elif c.tag in own:
            if c.attrs.get("type"):
                # g0 may be a mapped parameter in FEBio (FEParamDouble).
                issues.append(MaterialIssue("material parameter", f"{where}.{c.tag}", NOT_SUPPORTED, "a map"))
                continue
            given[c.tag] = float(c.value)
            if "lc" in c.attrs:
                curves[c.tag] = int(c.attrs["lc"])
        else:
            issues.append(MaterialIssue("material parameter", f"{where}.{c.tag}", NOT_SUPPORTED))
    own.update(given)
    # The terms kept: up to the last with a coefficient that is not zero, or
    # that follows a load curve. At least one, so that the state has a shape.
    used = [i for i in range(1, viscoelastic_material.MAX_TERMS + 1) if own[f"g{i}"] != 0.0 or f"g{i}" in curves]
    terms = max(used) if used else 1
    model = viscoelastic_material.viscoelastic(cm, terms)
    values.update({name: own[name] for name in model.param_names if name in own})
    curves = {name: lc for name, lc in curves.items() if name in values}
    values.update({f"{label}.{k}": v for k, v in cv.items()})
    curves.update({f"{label}.{k}": v for k, v in cc.items()})
    geometry.update({f"{label}.{k}": v for k, v in cg.items()})
    return model, values, curves, geometry, density


def _resolve_prestrain(record, issues, where, maps):
    """A "prestrain elastic" or "uncoupled prestrain elastic" record: the
    child under <elastic>, and the generator under <prestrain>."""
    values, curves, geometry, density = {"ramp": 1.0}, {}, {}, 0.0
    failed = None, values, curves, geometry, density
    uncoupled = record.attrs.get("type") == prestrain_material.UNCOUPLED_TYPE
    child = record.child(prestrain_material.CHILD)
    if child is None:
        issues.append(MaterialIssue("material", where, NOT_SUPPORTED, "no <elastic> material"))
        return failed
    label = prestrain_material.CHILD
    inner: dict = {}
    cm, cv, cc, cg, _ = _resolve(child, issues, path=f"{label}.", maps=inner)
    if cm is None:
        return failed
    # A field the child takes per element is the child's, under its label.
    maps.update({name: (f"{label}.{geometry_field}", source) for name, (geometry_field, source) in inner.items()})
    if (cm.formulation == "uncoupled") != uncoupled:
        issues.append(
            MaterialIssue(
                "material",
                where,
                NOT_SUPPORTED,
                "the uncoupled form takes an uncoupled <elastic> material, and the other form a coupled one",
            )
        )
        return failed
    model = prestrain_material.prestrain_elastic(cm)
    values.update({f"{label}.{k}": v for k, v in cv.items()})
    curves.update({f"{label}.{k}": v for k, v in cc.items()})
    geometry.update({f"{label}.{k}": v for k, v in cg.items()})
    geometry[prestrain_material.FIELD] = np.eye(3)
    options = dict(model.options)
    for c in record.children:
        if c.tag == label:
            continue
        if c.tag == "density":
            density = float(c.value)
        elif c.tag == "k" and uncoupled:
            values["k"] = float(c.value)
            if "lc" in c.attrs:
                curves["k"] = int(c.attrs["lc"])
        elif c.tag == "pressure_model" and uncoupled:
            model = _with_pressure_model(model, c.value, issues, where) or model
        elif c.tag in options:
            if str(c.value).strip() != str(options[c.tag]):
                issues.append(
                    MaterialIssue(
                        "material parameter",
                        f"{where}.{c.tag}",
                        NOT_SUPPORTED,
                        f"{c.value!r}; this model is built with {options[c.tag]!r}",
                    )
                )
        elif c.tag == "prestrain" and c.attrs.get("type") == prestrain_material.IN_SITU_TYPE:
            # FEInSituStretchGradient: Fp = lam A + li (I - A), A = a (x) a
            # with a the fiber of the child, li = 1 / sqrt(lam) when
            # isochoric (FEBio's default) and 1 otherwise. It is a prestrain
            # gradient F0 with ramp 1, built here from the stretch and the
            # fiber: per part where either differs by element (element_maps).
            fiber_field = f"{label}.fiber"
            if fiber_field not in geometry:
                issues.append(
                    MaterialIssue(
                        "material parameter",
                        f"{where}.prestrain",
                        NOT_SUPPORTED,
                        "in-situ stretch needs an <elastic> material with a fiber",
                    )
                )
                continue
            stretch, isochoric, bad = 1.0, True, False
            for g in c.children:
                if g.tag == "stretch" and g.attrs.get("type") == "map":
                    stretch = str(g.value).strip()
                elif g.tag == "stretch" and not g.attrs.get("type") and "lc" not in g.attrs:
                    stretch = float(g.value)
                elif g.tag == "isochoric":
                    isochoric = bool(int(g.value))
                else:
                    issues.append(MaterialIssue("material parameter", f"{where}.prestrain.{g.tag}", NOT_SUPPORTED))
                    bad = True
            if bad:
                continue
            maps[f"{where}.prestrain"] = (
                prestrain_material.FIELD,
                (prestrain_material.IN_SITU_TYPE, stretch, isochoric, fiber_field),
            )
            if not isochoric and density:
                issues.append(
                    MaterialIssue(
                        "material parameter",
                        f"{where}.density",
                        NO_EFFECT,
                        "FEBio divides the density by det Fp, the in-situ stretch; it is not divided here, which "
                        "matters only with inertia or a body force",
                    )
                )
        elif c.tag == "prestrain":
            kind = c.attrs.get("type")
            if kind != prestrain_material.GRADIENT_TYPE:
                issues.append(
                    MaterialIssue(
                        "material parameter",
                        f"{where}.prestrain type {kind!r}",
                        NOT_SUPPORTED,
                        f'only "{prestrain_material.GRADIENT_TYPE}" and "{prestrain_material.IN_SITU_TYPE}" are read',
                    )
                )
                continue
            for g in c.children:
                if g.tag == "ramp":
                    values["ramp"] = float(g.value)
                    if "lc" in g.attrs:
                        curves["ramp"] = int(g.attrs["lc"])
                elif g.tag == "F0" and g.attrs.get("type") == "map":
                    # One matrix per element, from mesh data, for each part
                    # the material is on (element_prestrain).
                    maps[f"{where}.F0"] = (prestrain_material.FIELD, str(g.value).strip())
                elif g.tag == "F0" and not g.attrs.get("type"):
                    F0 = np.asarray(g.value, dtype=float).ravel()
                    if F0.size != 9 or "lc" in g.attrs:
                        issues.append(
                            MaterialIssue(
                                "material parameter",
                                f"{where}.prestrain.F0",
                                NOT_SUPPORTED,
                                "nine numbers, no load curve",
                            )
                        )
                    else:
                        geometry[prestrain_material.FIELD] = F0.reshape(3, 3)  # FEBio reads a mat3d row by row
                else:
                    issues.append(MaterialIssue("material parameter", f"{where}.prestrain.{g.tag}", NOT_SUPPORTED))
        else:
            issues.append(MaterialIssue("material parameter", f"{where}.{c.tag}", NOT_SUPPORTED))
    if uncoupled and "k" not in values:
        issues.append(MaterialIssue("material parameter", f"{where}.k", NOT_SUPPORTED, "missing"))
    # FEPrestrainElastic::Density: the density of the input divided by
    # det Fp. It is a number of the material here, so it follows the ramp
    # of the input and not a load curve on it. The mass does not use it:
    # where it would, `prestrain_changes_volume` refuses the input.
    Fp = np.eye(3) + values["ramp"] * (geometry[prestrain_material.FIELD] - np.eye(3))
    Jp = float(np.linalg.det(Fp))
    if abs(Jp - 1.0) > 1e-12 and density:
        density = density / Jp
    return model, values, curves, geometry, density


#: Marks a fiber given by two nodes of each element (<fiber type="local">).
LOCAL_FIBER = "local"
LOCAL_AXES = "local axes"  # <mat_axis type="local">, filled per part (element_maps)


def _local_axes_nodes(record):
    """The three node numbers of <mat_axis type="local">, with FEBio's rule
    for the ones left at zero, or None with the reason.

    FEBio counterpart: FEMat3dLocalElementMap (FECore/FEMat3dValuator.cpp),
    parameter `local` (three one-based node numbers of the element). Init:
    all three zero or less gives 1, 2, 4; the third zero or less takes the
    second.
    """
    raw = record.get("local", None)
    if raw is None:
        raw = record.value
    try:
        nodes = [int(v) for v in np.asarray(raw, dtype=float).ravel()]
    except (TypeError, ValueError):
        return None, "three node numbers are expected"
    if len(nodes) != 3:
        return None, "three node numbers are expected"
    if all(n <= 0 for n in nodes):
        nodes = [1, 2, 4]
    if nodes[2] <= 0:
        nodes[2] = nodes[1]
    if nodes[0] <= 0 or nodes[1] <= 0 or nodes[0] == nodes[1]:
        return None, "the first two node numbers must differ and start from 1"
    return tuple(nodes), ""


def local_element_axes(X, connectivity, nodes):
    """Axes per element, as FEMat3dLocalElementMap::operator() builds them.

    a = x(n2) - x(n1), normalized; d = x(n3) - x(n1), or (0, 1, 0) when n3
    is n2 (then (1, 0, 0) if |d . a| > 0.999); c = a x d, b = c x a, both
    normalized; the frame is the columns a, b, c. Reference positions.

    Args:
        X: (N, 3) reference positions of the mesh nodes.
        connectivity: (E, n) zero-based node indices of the elements.
        nodes: The three one-based node numbers of the element (after
            _local_axes_nodes).

    Returns:
        (E, 3, 3) frames. Raises ValueError where a frame is degenerate.
    """
    n1, n2, n3 = (n - 1 for n in nodes)
    X = np.asarray(X, dtype=float)
    a = X[connectivity[:, n2]] - X[connectivity[:, n1]]
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    if n3 != n2:
        d = X[connectivity[:, n3]] - X[connectivity[:, n1]]
    else:
        d = np.tile([0.0, 1.0, 0.0], (len(a), 1))
        d[np.abs(a[:, 1]) > 0.999] = [1.0, 0.0, 0.0]
    c = np.cross(a, d)
    b = np.cross(c, a)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    nc = np.linalg.norm(c, axis=1, keepdims=True)
    if not (np.all(nb > 0.0) and np.all(nc > 0.0) and np.all(np.isfinite(a))):
        raise ValueError("a degenerate frame: the nodes are on one line")
    return np.stack([a, b / nb, c / nc], axis=2)


def _fiber_vector(record):
    """The unit vector of a <fiber> property, or None with the reason.

    FEBio counterparts: FEConstValueVec3 ("vector") and
    FESphericalAnglesVectorGenerator ("angles": theta from the local x axis
    in the x-y plane, phi from the local z axis, in degrees, 0 and 90 where
    not given), normalized as FEVec3dValuator::unitVector does.
    """
    kind = record.attrs.get("type")
    if any("lc" in c.attrs or c.attrs.get("type") for c in record.children):
        return None, "a load curve or a map on the fiber"
    if kind == "vector":
        child = record.child("vector")
        value = child.value if child is not None else record.value
        try:
            vector = np.asarray(value, dtype=float).ravel()
        except (TypeError, ValueError):
            return None, "three numbers are expected"
        if vector.size != 3:
            return None, "three numbers are expected"
    elif kind == "angles":
        theta = np.radians(float(record.get("theta", 0.0)))
        phi = np.radians(float(record.get("phi", 90.0)))
        vector = np.array([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])
    elif kind == "local":
        # FELocalVectorGenerator: from node n1 to node n2 of each element
        # (one-based, in the element's node order), 1 and 2 where both are
        # left at zero. It differs by element, so it is filled per part
        # (element_maps).
        try:
            nodes = [int(v) for v in np.asarray(record.get("local", [0, 0])).ravel()]
        except (TypeError, ValueError):
            return None, "two node numbers are expected"
        if len(nodes) != 2:
            return None, "two node numbers are expected"
        if nodes[0] <= 0 and nodes[1] <= 0:
            nodes = [1, 2]
        if nodes[0] <= 0 or nodes[1] <= 0 or nodes[0] == nodes[1]:
            return None, "two different node numbers from 1 are expected"
        return (LOCAL_FIBER, nodes[0], nodes[1]), ""
    else:
        return None, 'only "vector", "angles" and "local" are read'
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        return None, "a zero vector"
    return vector / norm, ""


def _resolve(record, issues, path="", maps=None, bulk_modulus_optional=False):
    """Model, values, load-curve ids, geometry and density of one material record.

    `record` is a model Record with attrs["type"] and the parameters as
    children. Returns None for the model when the type cannot be resolved.
    `maps` collects the geometry fields the input gives as a map over the
    elements: {FEBio name of the parameter: (geometry field, ElementData name)}.
    """
    maps = {} if maps is None else maps
    febio_type = record.attrs.get("type")
    where = f"{path}{febio_type}"
    values, curves, geometry, density = {}, {}, {}, 0.0

    if febio_type in prestrain_material.TYPES:
        return _resolve_prestrain(record, issues, where, maps)
    if febio_type == viscoelastic_material.TYPE:
        return _resolve_viscoelastic(record, issues, where, maps)

    if febio_type in ("solid mixture", UNCOUPLED_MIXTURE_TYPE):
        uncoupled = febio_type == UNCOUPLED_MIXTURE_TYPE
        solids = record.all("solid")
        parts = []
        for i, child in enumerate(solids):
            label = f"solid[{i}]"
            inner: dict = {}
            sub = _resolve(child, issues, path=f"{label}.", maps=inner, bulk_modulus_optional=uncoupled)
            if sub[0] is None:
                return None, values, curves, geometry, density
            # A field a solid takes per element is that solid's, under its label.
            maps.update({name: (f"{label}.{field_}", source) for name, (field_, source) in inner.items()})
            cm, cv, cc, cg, _ = sub
            parts.append((label, cm))
            values.update({f"{label}.{k}": v for k, v in cv.items()})
            curves.update({f"{label}.{k}": v for k, v in cc.items()})
            geometry.update({f"{label}.{k}": v for k, v in cg.items()})
        pressure_model = None
        for c in record.children:
            if c.tag == "density":
                density = float(c.value)
            elif c.tag == "k" and uncoupled:
                values["k"] = float(c.value)
                if "lc" in c.attrs:
                    curves["k"] = int(c.attrs["lc"])
            elif c.tag == "pressure_model" and uncoupled:
                # The mixture's own; applied once the mixture is composed.
                pressure_model = c.value
            elif c.tag == "mat_axis":
                # The mixture's own axes Qp. FEBio composes them with those
                # of each solid, Qp Q (FEMaterial::GetLocalCS); a fiber
                # material has none of its own, so its fiber is Qp f.
                kind = c.attrs.get("type")
                if kind != "vector" or c.child("a") is None or c.child("d") is None:
                    issues.append(MaterialIssue("material parameter", f"{where}.mat_axis type {kind!r}", NOT_SUPPORTED))
                    continue
                Qp = axes_from_vectors(
                    np.asarray(c.child("a").value, dtype=float), np.asarray(c.child("d").value, dtype=float)
                )
                used = False
                for label, cm in parts:
                    for f in cm.geometry:
                        if f.name.endswith("mat_axis"):
                            key = f"{label}.{f.name}"
                            geometry[key] = Qp @ np.asarray(geometry.get(key, np.eye(3)), dtype=float).reshape(3, 3)
                            used = True
                if not used:
                    issues.append(
                        MaterialIssue("material parameter", f"{where}.mat_axis", NO_EFFECT, "isotropic solids")
                    )
            elif c.tag != "solid":
                issues.append(MaterialIssue("material parameter", f"{where}.{c.tag}", NOT_SUPPORTED))
        if uncoupled and "k" not in values:
            issues.append(MaterialIssue("material parameter", f"{where}.k", NOT_SUPPORTED, "missing"))
        if len(parts) < 2:
            issues.append(
                MaterialIssue(
                    "material",
                    where,
                    NOT_SUPPORTED,
                    "a solid mixture needs two or more solids",
                )
            )
            return None, values, curves, geometry, density
        try:
            names = ", ".join(m.name for _, m in parts)
            if uncoupled:
                model = uncoupled_solid_mixture(f"uncoupled_mixture({names})", parts)
                if pressure_model is not None:
                    model = _with_pressure_model(model, pressure_model, issues, where)
                    if model is None:
                        return None, values, curves, geometry, density
            else:
                model = solid_mixture(f"mixture({names})", parts)
        except ValueError as err:
            issues.append(MaterialIssue("material", where, NOT_SUPPORTED, str(err)))
            return None, values, curves, geometry, density
        return model, values, curves, geometry, density

    try:
        model = material_model.by_febio_type(febio_type)
    except KeyError:
        issues.append(MaterialIssue("material", where, NOT_SUPPORTED))
        return None, values, curves, geometry, density

    options = dict(model.options)
    declares_axes = any(f.name == "mat_axis" for f in model.geometry)
    declares_fiber = any(f.name == "fiber" for f in model.geometry)
    for c in record.children:
        tag = c.tag
        if tag == "fiber" and declares_fiber:
            vector, note = _fiber_vector(c)
            if vector is None:
                kind = c.attrs.get("type")
                issues.append(MaterialIssue("material parameter", f"{where}.fiber type {kind!r}", NOT_SUPPORTED, note))
            elif isinstance(vector, tuple):
                # One direction per element: a placeholder here, the values
                # from the mesh for each part the material is on.
                geometry["fiber"] = np.array([1.0, 0.0, 0.0])
                maps[f"{where}.fiber"] = ("fiber", vector)
            else:
                geometry["fiber"] = vector
        elif tag in model.param_names:
            values[tag] = float(c.value)
            if "lc" in c.attrs:
                curves[tag] = int(c.attrs["lc"])
        elif tag == "density":
            density = float(c.value)
        elif tag == "tangent_scale":
            # FEBio (FEIsotropicLeeSacks::Tangent) multiplies c0 by it in the
            # tangent only, so it changes how Newton converges and not what
            # it converges to. Kept on the bound material (bind_material)
            # and applied by a run, as in FEBio, unless the run asks for the
            # exact tangent (the choice material_tangent of build_system).
            if float(c.value) != 1.0:
                built = model.newton_tangent_correction is not None
                issues.append(
                    MaterialIssue(
                        "material parameter",
                        f"{where}.tangent_scale",
                        IMPLEMENTED if built else NO_EFFECT,
                        "scales the Newton tangent only, in FEBio; applied by the brick domain (hex8, penta6 and tet4 "
                        'solids, shells) in a run, as in FEBio. A run built with material_tangent="exact" uses the exact '
                        "tangent in its place, and iteration counts and step sizes can then differ"
                        if built
                        else "scales the Newton tangent only in FEBio; the exact tangent is used here, "
                        "so iteration counts and step sizes can differ",
                    )
                )
        elif tag == "mat_axis" and c.attrs.get("type") == "local" and declares_axes and not declares_fiber:
            nodes, note = _local_axes_nodes(c)
            if nodes is None:
                issues.append(
                    MaterialIssue("material parameter", f"{where}.mat_axis type 'local'", NOT_SUPPORTED, note)
                )
            elif path:
                # Inside a mixture or a wrapper the frame would be composed
                # with the parent's (FEMaterial::GetLocalCS); not built.
                issues.append(
                    MaterialIssue(
                        "material parameter",
                        f"{where}.mat_axis type 'local'",
                        NOT_SUPPORTED,
                        "read on a material of its own, not inside a mixture or a wrapper",
                    )
                )
            else:
                # One frame per element: a placeholder here, the frames from
                # the mesh for each part the material is on (element_maps).
                geometry["mat_axis"] = np.eye(3)
                maps[f"{where}.mat_axis"] = ("mat_axis", (LOCAL_AXES, *nodes))
        elif tag == "mat_axis":
            kind = c.attrs.get("type")
            if kind != "vector" or c.child("a") is None or c.child("d") is None:
                issues.append(
                    MaterialIssue(
                        "material parameter",
                        f"{where}.mat_axis type {kind!r}",
                        NOT_SUPPORTED,
                    )
                )
            elif declares_fiber:
                # FEBio does not read it there (the input is refused): the
                # frame of a fiber comes from the mixture it is in, or from
                # the element (ElementData of type mat_axis).
                issues.append(
                    MaterialIssue(
                        "material parameter",
                        f"{where}.mat_axis",
                        NOT_SUPPORTED,
                        "FEBio reads no mat_axis on a fiber material; give it on the mixture",
                    )
                )
            elif declares_axes:
                geometry["mat_axis"] = axes_from_vectors(
                    np.asarray(c.child("a").value, dtype=float),
                    np.asarray(c.child("d").value, dtype=float),
                )
            else:
                issues.append(
                    MaterialIssue(
                        "material parameter",
                        f"{where}.mat_axis",
                        NO_EFFECT,
                        "isotropic model",
                    )
                )
        elif tag == "pressure_model" and model.formulation == "uncoupled":
            model = _with_pressure_model(model, c.value, issues, where) or model
        elif tag in options:
            if str(c.value).strip() != str(options[tag]):
                issues.append(
                    MaterialIssue(
                        "material parameter",
                        f"{where}.{tag}",
                        NOT_SUPPORTED,
                        f"{c.value!r}; this model is built with {options[tag]!r}",
                    )
                )
        else:
            issues.append(MaterialIssue("material parameter", f"{where}.{tag}", NOT_SUPPORTED))
    # A parameter the input leaves out takes the value FEBio's constructor
    # gives it, for the models that record one (`param_defaults`: the unused
    # terms of Ogden). For the others the default is not applied yet.
    defaults = dict(model.param_defaults)
    if bulk_modulus_optional and model.formulation == "uncoupled":
        # A solid of an uncoupled mixture: FEUncoupledMaterial's k is 0
        # unless the input gives it, and it is not used (FEUncoupledMaterial::Init).
        defaults.setdefault("k", 0.0)
    if declares_fiber and "fiber" not in geometry and not any(c.tag == "fiber" for c in record.children):
        issues.append(MaterialIssue("material parameter", f"{where}.fiber", NOT_SUPPORTED, "missing"))
    for name in model.param_names:
        if name not in values and name in defaults:
            values[name] = float(defaults[name])
        elif name not in values:
            issues.append(
                MaterialIssue(
                    "material parameter",
                    f"{where}.{name}",
                    NOT_SUPPORTED,
                    "missing; FEBio defaults are not applied yet",
                )
            )
    return model, values, curves, geometry, density


def bind_material(material, model=None, uncoupled: bool = False):
    """Resolve one material of the central model.

    material   a febio_warp.model Material (its `params` record is read), or a
               Record with a `type` attribute
    model      the central Model, needed only when a parameter has an `lc`
               attribute, to find the load controller

    uncoupled  True where the material is for an element that combines the
               deviatoric response with the volumetric one (the three-field
               solid). An uncoupled material is refused otherwise.

    Returns (BoundMaterial or None, issues). The bound material is None when
    the type, a parameter or a range check stops it from being evaluated; the
    issues say why, by FEBio name.
    """
    record = getattr(material, "params", material)
    name = getattr(material, "name", None) or record.attrs.get("name", "")
    febio_type = record.attrs.get("type")
    issues: list = []
    maps: dict = {}
    resolved, values, curves, geometry, density = _resolve(record, issues, maps=maps)
    if resolved is None:
        return None, issues
    issues.insert(0, MaterialIssue("material", febio_type, IMPLEMENTED))

    schedules = {}
    for tag, lc_id in curves.items():
        controller = None
        if model is not None:
            try:
                controller = model.load_controller(lc_id)
            except KeyError:
                controller = None
        if controller is None or controller.type != "loadcurve":
            issues.append(
                MaterialIssue(
                    "material parameter",
                    f"{febio_type}.{tag}",
                    NOT_SUPPORTED,
                    f"load controller {lc_id} not found or not a load curve",
                )
            )
        else:
            # The model's own evaluation of FEBio's PointCurve; there is one
            # implementation of the curve in the run path.
            schedules[tag] = controller.value

    if any(i.status == NOT_SUPPORTED for i in issues):
        return None, issues
    try:
        resolved.validate(values)
    except ValueError as err:
        issues.append(MaterialIssue("material parameter", febio_type, NOT_SUPPORTED, str(err)))
        return None, issues
    if resolved.formulation != "coupled" and not uncoupled:
        issues.append(
            MaterialIssue(
                "material",
                febio_type,
                NOT_SUPPORTED,
                "uncoupled; needs a multi-field element",
            )
        )
    bound = BoundMaterial(
        name=name,
        febio_type=febio_type,
        material=material_model.Material(model=resolved, params=values, density=density, schedules=schedules),
        geometry=geometry,
        tangent_scale=float(record.get("tangent_scale", 1.0)) if resolved.newton_tangent_correction else 1.0,
        maps=dict(maps.values()),
    )
    return bound, issues


ELEMENT_AXES = "mat_axis"  # the type of FEBio's <ElementData> for per-element axes


def _element_axes_records(model, block) -> list:
    return [
        r
        for r in model.mesh_data
        if r.tag == "ElementData" and r.attrs.get("type") == ELEMENT_AXES and r.attrs.get("elem_set") == block.name
    ]


def element_axes_record(model, block):
    """The part's <ElementData type="mat_axis"> record, or None (none, or
    more than one, which element_axes refuses)."""
    records = _element_axes_records(model, block)
    return records[0] if len(records) == 1 else None


def _axes_record_on_other_part(model, block) -> str | None:
    """The name of another part of the same material that has an
    <ElementData type="mat_axis"> record, or None. FEBio sets such a
    record's map as the material's mat_axis (ParseMaterialAxes), for every
    part of the material, and the map has no values on this part's
    elements, so their axes are not defined there."""
    try:
        material = model.domain_of(block.name).material
    except KeyError:
        return None
    for d in model.domains:
        if d.name != block.name and d.material == material:
            if any(
                r.tag == "ElementData" and r.attrs.get("type") == ELEMENT_AXES and r.attrs.get("elem_set") == d.name
                for r in model.mesh_data
            ):
                return d.name
    return None


def element_axes(model, block, bound):
    """Material axes per element of one part, from <ElementData type="mat_axis">.

    FEBio counterpart: FEBioMeshDataSection4::ParseMaterialAxes (format 3.0
    has the same rule). Each row <e lid="i"> gives vectors a and d, and the
    frame is mat3d(a, d) (geometry.axes_from_element_vectors). FEBio has two
    paths. For a material without the property `mat_axis` (the isotropic
    ones) the frame goes to the integration points, where nothing reads it.
    For a material with it (Holzapfel-Gasser-Ogden, coupled and uncoupled)
    the frames become a map over the part's elements, and that map is set as
    the material's `mat_axis`: it replaces a <mat_axis> the material gave.

    What is read: one record per part, named by the part (`elem_set`), with
    a row for every element of the part. A record with rows missing is
    refused: FEBio leaves the frame of an element without a row at zero.
    The `generator` and `format="mat_points"` forms are not read.

    Args:
        model: The Model.
        block: The element block of the part.
        bound: The part's BoundMaterial, or None when the material is not
            supported (reported elsewhere).

    Returns:
        (axes, issues): axes is (E, 3, 3), or None when the part has no such
        record or it cannot be used; issues is a list of MaterialIssue, one
        per record of this part.
    """
    records = _element_axes_records(model, block)
    if not records:
        return None, []
    where = f"part {block.name}"

    def refused(note):
        return None, [MaterialIssue("mesh data", f"ElementData {ELEMENT_AXES}, {where}", NOT_SUPPORTED, note)]

    if len(records) > 1:
        return refused("more than one record for the part")
    record = records[0]
    if "generator" in record.attrs or record.attrs.get("format", "item").lower() != "item":
        return refused("only one frame per element, given by a and d, is read")
    if bound is None:
        return None, []
    fields = [f.name for f in bound.model.geometry if f.name.endswith("mat_axis")]
    if not fields:
        return None, [MaterialIssue("mesh data", f"ElementData {ELEMENT_AXES}, {where}", NO_EFFECT, "isotropic model")]
    if fields != ["mat_axis"]:
        # A mixture: FEBio sets the map on the mixture and composes it with
        # the axes of each solid, which is not built (materials.md,
        # "Per-element material axes").
        return refused("axes of a mixture composed with those of its solids")
    count = block.count
    a = np.full((count, 3), np.nan)
    d = np.full((count, 3), np.nan)
    for row in record.children:
        try:
            lid = int(row.attrs["lid"]) - 1
            if row.tag not in ("e", "elem") or not 0 <= lid < count:
                raise ValueError
            a[lid] = np.asarray(row.child("a").value, dtype=float)
            d[lid] = np.asarray(row.child("d").value, dtype=float)
        except (KeyError, ValueError, AttributeError, TypeError):
            return refused(f"a row that is not <e lid> with vectors a and d, lid 1 to {count}")
    if np.isnan(a).any() or np.isnan(d).any():
        return refused("no row for some elements of the part, where FEBio leaves the frame at zero")
    try:
        axes = axes_from_element_vectors(a, d)
    except ValueError as err:
        return refused(str(err))
    return axes, [
        MaterialIssue(
            "mesh data",
            f"ElementData {ELEMENT_AXES}, {where}",
            IMPLEMENTED,
            "one frame per element; replaces the material's own mat_axis, as in FEBio",
        )
    ]


def _is_in_situ(source) -> bool:
    return isinstance(source, tuple) and source[0] == prestrain_material.IN_SITU_TYPE


def map_record_names(bound) -> list:
    """The names of the <ElementData> records the maps of a bound material read."""
    names = []
    for source in bound.maps.values():
        if isinstance(source, str):
            names.append(source)
        elif _is_in_situ(source) and isinstance(source[1], str):
            names.append(source[1])
    return names


def element_maps(model, block, bound):
    """The geometry fields a material takes from a map over the elements of
    one part: today the prestrain gradient, <F0 type="map">name</F0>.

    FEBio counterpart: a mapped FEParamMat3d, which reads one value per
    element from the <ElementData name="..." elem_set="part"> record of
    that name (data_type "mat3", nine numbers per <e lid>, row by row).

    Returns ({geometry field: (E, 3, 3) array}, issues). A map without a
    record for this part, or with rows missing, is refused: FEBio would
    leave the value of an element without a row unset.
    """
    fields, issues = {}, []
    if bound is None:
        return fields, issues
    count = block.count
    # The in-situ stretch is built from the fiber, so it comes after it.
    ordered = sorted(bound.maps.items(), key=lambda item: _is_in_situ(item[1]))
    for geometry_field, name in ordered:
        if _is_in_situ(name):
            _, stretch, isochoric, fiber_field = name
            where = f"in-situ stretch, part {block.name}"
            lam = np.full(count, stretch if not isinstance(stretch, str) else np.nan)
            if isinstance(stretch, str):
                where = f"ElementData {stretch}, part {block.name}"
                records = [
                    r
                    for r in model.mesh_data
                    if r.tag == "ElementData"
                    and r.attrs.get("name") == stretch
                    and r.attrs.get("elem_set") == block.name
                ]
                rows = np.asarray(records[0].value, dtype=float).ravel() if len(records) == 1 else np.zeros(0)
                if len(records) == 1 and not isinstance(records[0].value, np.ndarray):
                    rows = np.full(count, np.nan)
                    for row in records[0].children:
                        lid = int(row.attrs.get("lid", 0)) - 1
                        if 0 <= lid < count:
                            rows[lid] = float(row.value)
                if len(rows) != count or np.isnan(rows).any():
                    issues.append(
                        MaterialIssue(
                            "mesh data", where, NOT_SUPPORTED, "one number per element of the part is expected"
                        )
                    )
                    continue
                lam = rows
            fiber = np.asarray(fields.get(fiber_field, bound.geometry[fiber_field]), dtype=float)
            fiber = np.broadcast_to(fiber.reshape(-1, 3), (count, 3))
            axes_field = fiber_field[: -len("fiber")] + "mat_axis"
            if axes_field in bound.geometry:
                # The fiber is given in the frame of the material: a = Q f.
                Q = np.asarray(bound.geometry[axes_field], dtype=float).reshape(3, 3)
                fiber = fiber @ Q.T
            A = np.einsum("ei,ej->eij", fiber, fiber)
            li = 1.0 / np.sqrt(lam) if isochoric else np.ones(count)
            fields[geometry_field] = lam[:, None, None] * A + li[:, None, None] * (np.eye(3) - A)
            issues.append(
                MaterialIssue("mesh data", where, IMPLEMENTED, f"one stretch per element, for {geometry_field}")
            )
            continue
        if isinstance(name, tuple) and name[0] == LOCAL_AXES:
            # <mat_axis type="local">: FEMat3dLocalElementMap per element.
            nodes = name[1:]
            where = f"mat_axis local {','.join(map(str, nodes))}, part {block.name}"
            if element_axes_record(model, block) is not None:
                # FEBioMeshDataSection4::ParseMaterialAxes sets the record's
                # map as the material's mat_axis, replacing this one.
                issues.append(
                    MaterialIssue(
                        "material parameter",
                        where,
                        NO_EFFECT,
                        f"replaced by the part's ElementData {ELEMENT_AXES} record, as in FEBio",
                    )
                )
                continue
            other = _axes_record_on_other_part(model, block)
            if other is not None:
                issues.append(
                    MaterialIssue(
                        "material parameter",
                        where,
                        NOT_SUPPORTED,
                        f"part {other} of the same material has an ElementData {ELEMENT_AXES} record, which FEBio "
                        "makes the material's axes on every part; this part has no rows in it, so its axes are "
                        "undefined in FEBio",
                    )
                )
                continue
            if max(nodes) > block.connectivity.shape[1]:
                issues.append(MaterialIssue("material parameter", where, NOT_SUPPORTED, "the element has fewer nodes"))
                continue
            try:
                fields[geometry_field] = local_element_axes(model.mesh.nodes, block.connectivity, nodes)
            except ValueError as err:
                issues.append(MaterialIssue("material parameter", where, NOT_SUPPORTED, str(err)))
                continue
            issues.append(
                MaterialIssue(
                    "material parameter",
                    where,
                    IMPLEMENTED,
                    "one frame per element from its nodes (FEMat3dLocalElementMap)",
                )
            )
            continue
        if isinstance(name, tuple):
            # <fiber type="local">: the unit vector from one node of each
            # element to another, in the reference configuration.
            _, n1, n2 = name
            where = f"fiber local {n1},{n2}, part {block.name}"
            if max(n1, n2) > block.connectivity.shape[1]:
                issues.append(MaterialIssue("mesh data", where, NOT_SUPPORTED, "the element has fewer nodes"))
                continue
            nodes = np.asarray(model.mesh.nodes, dtype=float)
            vector = nodes[block.connectivity[:, n2 - 1]] - nodes[block.connectivity[:, n1 - 1]]
            fields[geometry_field] = vector / np.linalg.norm(vector, axis=1, keepdims=True)
            issues.append(
                MaterialIssue("mesh data", where, IMPLEMENTED, f"one direction per element, for {geometry_field}")
            )
            continue
        where = f"ElementData {name}, part {block.name}"
        records = [
            r
            for r in model.mesh_data
            if r.tag == "ElementData" and r.attrs.get("name") == name and r.attrs.get("elem_set") == block.name
        ]
        note = ""
        values = np.full((count, 9), np.nan)
        if len(records) != 1:
            note = "no record of that name for the part" if not records else "more than one record for the part"
        elif records[0].attrs.get("data_type") != "mat3":
            note = 'data_type "mat3" is expected'
        elif isinstance(records[0].value, np.ndarray):
            # The reader holds rows <e lid="1">, <e lid="2">, ... in order
            # as one array (io/feb.py).
            rows = np.asarray(records[0].value, dtype=float)
            if rows.ndim != 2 or rows.shape[1] != 9:
                note = "nine numbers per element are expected"
            elif len(rows) != count:
                note = "no row for some elements of the part"
            else:
                values = rows
        else:
            for row in records[0].children:
                try:
                    lid = int(row.attrs["lid"]) - 1
                    if row.tag not in ("e", "elem") or not 0 <= lid < count:
                        raise ValueError
                    values[lid] = np.asarray(row.value, dtype=float).ravel()
                except (KeyError, ValueError, TypeError):
                    note = f"a row that is not <e lid> with nine numbers, lid 1 to {count}"
                    break
            if not note and np.isnan(values).any():
                note = "no row for some elements of the part"
        if note:
            issues.append(MaterialIssue("mesh data", where, NOT_SUPPORTED, note))
        else:
            fields[geometry_field] = values.reshape(count, 3, 3)
            issues.append(
                MaterialIssue("mesh data", where, IMPLEMENTED, f"one matrix per element, for {geometry_field}")
            )
    return fields, issues


def prestrain_changes_volume(model, block, bound) -> bool:
    """Whether det Fp of a prestrained part is, or can become, other than 1:
    by more than 1e-6, from Fp = I + ramp (F0 - I) with F0 constant or per
    element. With the ramp on a load curve det Fp must be 1 at every ramp
    (simple shear): it is a cubic in the ramp that is 1 at zero, so three
    other values decide. A "prestrain" constraint corrects Fp during the run
    and can change its volume; an "in-situ stretch" constraint does only with
    `isochoric` 0, since its correction has determinant 1 otherwise."""
    from ..model.activity import records_and_steps

    if bound is None or bound.febio_type not in prestrain_material.TYPES:
        return False
    for r, _ in records_and_steps(model, "constraint"):
        if r.type == "prestrain" or (r.type == "in-situ stretch" and not int(r.get("isochoric", 1))):
            return True
    F0 = element_maps(model, block, bound)[0].get(prestrain_material.FIELD, bound.geometry[prestrain_material.FIELD])
    strain = np.asarray(F0, dtype=np.float64).reshape(-1, 3, 3) - np.eye(3)
    ramps = (1 / 3, 2 / 3, 1.0) if "ramp" in bound.material.schedules else (bound.material.params["ramp"],)
    return any(np.abs(np.linalg.det(np.eye(3) + ramp * strain) - 1.0).max() > 1e-6 for ramp in ramps)


def with_element_axes(bound, model, block):
    """The bound material of a part with its per-element data, where the
    input gives any: axes (element_axes) and mapped fields (element_maps);
    otherwise `bound` itself. The geometry rows of the domain
    (BoundMaterial.geometry_array) then differ by element."""
    axes, _ = element_axes(model, block, bound)
    fields, _ = element_maps(model, block, bound)
    if axes is not None:
        fields = {**fields, "mat_axis": axes}
    if not fields:
        return bound
    return replace(bound, geometry={**bound.geometry, **fields})


def runnable(issues) -> bool:
    return not any(i.status == NOT_SUPPORTED for i in issues)
