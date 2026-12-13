"""Numeric checks a definition must pass before it is accepted: finite everywhere, C1 joins."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .definition import Dimension, MechanismDefinition
from .expr import evaluate, numpy_functions, parse

#: Nominal concentrations (mM) and reversal potentials (mV) per species.
_CI = {"ca": 5e-5, "na": 10.0, "k": 54.4, "cl": 10.0}
_CO = {"ca": 2.0, "na": 140.0, "k": 2.5, "cl": 110.0}
_EREV = {"ca": 132.0, "na": 50.0, "k": -77.0, "cl": -65.0}

_SWEEP: dict[Dimension, np.ndarray] = {
    Dimension.VOLTAGE: np.round(np.linspace(-120.0, 60.0, 3601), 6),
    Dimension.TEMPERATURE: np.linspace(0.0, 45.0, 451),
    Dimension.CONCENTRATION: np.geomspace(1e-7, 500.0, 2001),
    Dimension.DIMENSIONLESS: np.linspace(0.0, 1.0, 1001),
    Dimension.CURRENT_DENSITY: np.linspace(-1.0, 1.0, 2001),
}


class MechanismError(ValueError):
    """A definition that fails a numeric check; `problems` lists every one."""

    def __init__(self, name: str, problems: list[str]) -> None:
        self.problems = problems
        super().__init__(f"mechanism {name!r} refused:\n  - " + "\n  - ".join(problems))


@dataclass
class Report:
    """What was checked: swept inputs and every conditional boundary found."""

    swept: list[str] = field(default_factory=list)
    boundaries: list[tuple[str, str, float]] = field(default_factory=list)


def nominal_scope(defn: MechanismDefinition) -> dict[str, float]:
    """A physiological point: defaults, -65 mV, 37 degC, typical ion values, states mid-range."""
    scope: dict[str, float] = {"v": -65.0, "celsius": 37.0}
    scope |= {p.name: p.default for p in defn.parameters}
    scope |= {c.name: c.value for c in defn.constants}
    for ion in defn.ions:
        s = ion.species.lower()
        scope[f"e{ion.species}"] = _EREV.get(s, 0.0)
        scope[f"{ion.species}i"] = _CI.get(s, 1.0)
        scope[f"{ion.species}o"] = _CO.get(s, 1.0)
        scope[f"i{ion.species}"] = 0.0
    for st in defn.states:
        if st.dimension is Dimension.CONCENTRATION:
            owner = next(
                (i for i in defn.ions if i.concentration_state == st.name), None
            )
            scope[st.name] = _CI.get(owner.species.lower(), 1.0) if owner else 1.0
        else:
            scope[st.name] = 0.5
    return scope


def _sweep_for(defn: MechanismDefinition, name: str) -> np.ndarray | None:
    declared = defn.declared()
    if name not in declared:
        return None
    what, dim = declared[name]
    if what in ("intrinsic", "state") or what.startswith("ion"):
        return _SWEEP.get(dim)
    return None


def evaluate_all(
    defn: MechanismDefinition,
    scope: Mapping[str, Any],
    functions: Mapping[str, Callable[..., Any]],
    select: Callable[[list[Any], list[Any]], Any],
) -> dict[str, Any]:
    """`scope` plus every derived and conditional value, in order.

    `select(conditions, values)` picks per element (values has one more entry: the else).
    """
    out = dict(scope)
    cond = {c.name: c for c in defn.conditional}
    derived = {d.name: d for d in defn.derived}
    for name in defn.derived_order():
        if name in derived:
            out[name] = evaluate(derived[name].value, out, functions)
        else:
            cases = cond[name].cases
            conds = [
                evaluate(parse(c.condition, True), out, functions) for c in cases[:-1]
            ]  # type: ignore[arg-type]
            vals = [evaluate(c.value, out, functions) for c in cases]
            out[name] = select(conds, vals)
    return out


def _np_select(conds: list[Any], vals: list[Any]) -> Any:
    return np.select([np.asarray(c, bool) for c in conds], vals[:-1], default=vals[-1])


def _outputs(defn: MechanismDefinition, scope: Mapping[str, Any]) -> dict[str, Any]:
    f = numpy_functions()
    with np.errstate(all="ignore"):
        env = evaluate_all(defn, scope, f, _np_select)
        out = {n: env[n] for n in defn.derived_order()}
        for (
            c
        ) in defn.conditional:  # every branch, active or not (gradients see them all)
            for k, case in enumerate(c.cases):
                out[f"{c.name} case {k}"] = evaluate(case.value, env, f)
        for s, rhs in defn.ode().items():
            out[f"{s}'"] = evaluate(rhs, env, f)
        for st in defn.states:
            out[f"{st.name} initial"] = evaluate(st.initial, env, f)
        for c in defn.currents:
            out[f"current {c.ion or 'nonspecific'}"] = evaluate(c.value, env, f)
    return out


def _case_index(
    defn: MechanismDefinition, name: str, scope: Mapping[str, Any]
) -> np.ndarray:
    c = next(c for c in defn.conditional if c.name == name)
    f = numpy_functions()
    with np.errstate(all="ignore"):
        env = evaluate_all(defn, scope, f, _np_select)
        conds = [
            np.asarray(evaluate(parse(k.condition, True), env, f), bool)
            for k in c.cases[:-1]
        ]  # type: ignore[arg-type]
    shape = np.broadcast(*[np.asarray(x) for x in scope.values()]).shape
    idx = np.full(shape, len(c.cases) - 1)
    for k in reversed(range(len(conds))):
        idx = np.where(conds[k], k, idx)
    return idx


def _case_value(
    defn: MechanismDefinition, name: str, k: int, scope: Mapping[str, Any]
) -> float:
    c = next(c for c in defn.conditional if c.name == name)
    f = numpy_functions()
    env = evaluate_all(defn, scope, f, _np_select)
    return float(evaluate(c.cases[k].value, env, f))


def validate(
    defn: MechanismDefinition, rtol: float = 1e-6, slope_rtol: float = 1e-3
) -> Report:
    """Refuse non-finite values anywhere on the sweep and conditionals that do not join C1."""
    problems: list[str] = []
    report = Report()
    base = nominal_scope(defn)

    inputs = sorted(n for n in base if _sweep_for(defn, n) is not None)
    for name in inputs:
        grid = _sweep_for(defn, name)
        assert grid is not None
        report.swept.append(name)
        scope = {**base, name: grid}
        for what, val in _outputs(defn, scope).items():
            bad = ~np.isfinite(np.broadcast_to(val, grid.shape))
            if bad.any():
                at = grid[bad][:3]
                problems.append(
                    f"{what} is not finite for {name} = {', '.join(f'{x:g}' for x in at)}"
                    " (write rate singularities with exprel)"
                )

        # C1 joins of every conditional that this input reaches.
        for c in defn.conditional:
            idx = _case_index(defn, c.name, scope)
            for j in np.nonzero(np.diff(np.broadcast_to(idx, grid.shape)))[0]:
                lo, hi = float(grid[j]), float(grid[j + 1])
                k_lo = int(np.broadcast_to(idx, grid.shape)[j])
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if (
                        int(
                            _case_index(defn, c.name, {**base, name: np.array([mid])})[
                                0
                            ]
                        )
                        == k_lo
                    ):
                        lo = mid
                    else:
                        hi = mid
                x = 0.5 * (lo + hi)
                k_hi = int(_case_index(defn, c.name, {**base, name: np.array([hi])})[0])
                h = 1e-5 * max(1.0, abs(x))

                def case_at(
                    k: int, at: float, nm: str = name, cn: str = c.name
                ) -> float:
                    return _case_value(defn, cn, k, {**base, nm: at})

                a, b = case_at(k_lo, x), case_at(k_hi, x)
                da = (case_at(k_lo, x + h) - case_at(k_lo, x - h)) / (2 * h)
                db = (case_at(k_hi, x + h) - case_at(k_hi, x - h)) / (2 * h)
                report.boundaries.append((c.name, name, x))
                if abs(a - b) > rtol * max(1.0, abs(a), abs(b)):
                    problems.append(f"{c.name} jumps at {name} = {x:g}: {a:g} vs {b:g}")
                elif abs(da - db) > slope_rtol * max(1e-9, abs(da), abs(db)):
                    problems.append(
                        f"{c.name} has a kink at {name} = {x:g}: slope {da:g} vs {db:g}"
                    )

    if problems:
        raise MechanismError(defn.name, sorted(set(problems)))
    return report


def linear_in_own_state(defn: MechanismDefinition) -> dict[str, bool]:
    """Per state: is its derivative affine in itself (so cnexp / exponential Euler is exact)?"""
    base = nominal_scope(defn)
    rng = np.random.default_rng(0)
    out: dict[str, bool] = {}
    for s in defn.ode():
        ok = True
        for _ in range(8):
            scope = dict(base)
            for st in defn.states:
                scope[st.name] = float(rng.uniform(0.05, 0.95)) * (
                    base[st.name] / 0.5 if base[st.name] else 1
                )
            scope["v"] = float(rng.uniform(-100, 40))
            y = [
                float(_outputs(defn, {**scope, s: x})[f"{s}'"]) for x in (0.0, 0.5, 1.0)
            ]
            if abs(y[2] - 2 * y[1] + y[0]) > 1e-9 * max(1.0, *map(abs, y)):
                ok = False
                break
        out[s] = ok
    return out
