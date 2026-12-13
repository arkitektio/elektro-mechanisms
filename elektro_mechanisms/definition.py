"""A mechanism as data, shaped after LEMS ComponentTypes (no XML)."""

import re
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from .expr import ExpressionError, canonical, parse


class Dimension(StrEnum):
    """A dimension; its unit is fixed (NEURON's), so expressions are unit-free."""

    DIMENSIONLESS = "dimensionless"
    VOLTAGE = "voltage"
    TIME = "time"
    RATE = "rate"
    CONDUCTANCE_DENSITY = "conductance_density"
    CURRENT_DENSITY = "current_density"
    CONCENTRATION = "concentration"
    CONCENTRATION_RATE = "concentration_rate"
    TEMPERATURE = "temperature"
    LENGTH = "length"
    CHARGE_PER_MOLE = "charge_per_mole"
    ENERGY_PER_MOLE_KELVIN = "energy_per_mole_kelvin"


UNITS: dict[Dimension, str] = {
    Dimension.DIMENSIONLESS: "1",
    Dimension.VOLTAGE: "mV",
    Dimension.TIME: "ms",
    Dimension.RATE: "1/ms",
    Dimension.CONDUCTANCE_DENSITY: "S/cm2",
    Dimension.CURRENT_DENSITY: "mA/cm2",
    Dimension.CONCENTRATION: "mM",
    Dimension.CONCENTRATION_RATE: "mM/ms",
    Dimension.TEMPERATURE: "degC",
    Dimension.LENGTH: "um",
    Dimension.CHARGE_PER_MOLE: "C/mol",
    Dimension.ENERGY_PER_MOLE_KELVIN: "J/(mol*K)",
}

#: Names every expression may read: membrane potential and temperature.
INTRINSICS: dict[str, Dimension] = {
    "v": Dimension.VOLTAGE,
    "celsius": Dimension.TEMPERATURE,
}

#: Names no declaration may take (NMODL and engine reserved words).
RESERVED = frozenset(
    {
        "v",
        "t",
        "dt",
        "celsius",
        "area",
        "diam",
        "i",
        "PI",
        "FARADAY",
        "R",
        "secondorder",
    }
    | {
        "exp",
        "log",
        "sqrt",
        "sin",
        "cos",
        "tanh",
        "pow",
        "softplus",
        "sigmoid",
        "exprel",
    }
    | {
        "NEURON",
        "PARAMETER",
        "STATE",
        "ASSIGNED",
        "INITIAL",
        "BREAKPOINT",
        "DERIVATIVE",
    }
    | {
        "KINETIC",
        "FUNCTION",
        "PROCEDURE",
        "LOCAL",
        "SOLVE",
        "METHOD",
        "TABLE",
        "UNITS",
        "if",
        "else",
    }
)

_IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*$")


def _ident(name: str) -> str:
    if not _IDENT.match(name) or name.startswith("em_"):
        raise ValueError(
            f"{name!r} is not a valid name (letters/digits/single underscores, not em_)"
        )
    if name in RESERVED:
        raise ValueError(f"{name!r} is reserved")
    return name


def _expr(text: str) -> str:
    try:
        return canonical(text)
    except ExpressionError as e:
        raise ValueError(str(e)) from None


def _cond(text: str) -> str:
    try:
        return canonical(text, condition=True)
    except ExpressionError as e:
        raise ValueError(str(e)) from None


Name = Annotated[str, AfterValidator(_ident)]
Expression = Annotated[str, AfterValidator(_expr)]
Condition = Annotated[str, AfterValidator(_cond)]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Parameter(_Model):
    """A value set per model/compartment (RANGE in NMODL, a param in Jaxley)."""

    name: Name
    dimension: Dimension
    default: float
    description: str | None = None


class Constant(_Model):
    """A fixed value of the mechanism itself."""

    name: Name
    dimension: Dimension
    value: float
    description: str | None = None


IonRead = Literal["erev", "ci", "co", "i"]


class IonUse(_Model):
    """How the mechanism touches an ion species (USEION).

    Reads expose `e<sp>`, `<sp>i`, `<sp>o` and `i<sp>` (the compartment's summed current).
    `concentration_state` names this mechanism's state that *is* `<sp>i`.
    """

    species: Name
    valence: int
    reads: list[IonRead] = Field(default_factory=list)
    writes_current: bool = False
    concentration_state: Name | None = None

    def read_names(self) -> dict[str, Dimension]:
        s = self.species
        names = {
            "erev": (f"e{s}", Dimension.VOLTAGE),
            "ci": (f"{s}i", Dimension.CONCENTRATION),
            "co": (f"{s}o", Dimension.CONCENTRATION),
            "i": (f"i{s}", Dimension.CURRENT_DENSITY),
        }
        return dict(names[r] for r in self.reads)


class StateVariable(_Model):
    """A state; `initial` is its OnStart value."""

    name: Name
    dimension: Dimension = Dimension.DIMENSIONLESS
    initial: Expression
    description: str | None = None


class TimeDerivative(_Model):
    variable: Name
    value: Expression


class DerivedVariable(_Model):
    name: Name
    dimension: Dimension = Dimension.DIMENSIONLESS
    value: Expression
    description: str | None = None


class Case(_Model):
    """One branch; `condition` None is the else branch (last)."""

    condition: Condition | None = None
    value: Expression


class ConditionalDerivedVariable(_Model):
    """Only for removable singularities: cases must agree in value and slope at boundaries."""

    name: Name
    dimension: Dimension = Dimension.DIMENSIONLESS
    cases: list[Case]
    description: str | None = None

    @model_validator(mode="after")
    def _else_last(self) -> Self:
        if len(self.cases) < 2 or self.cases[-1].condition is not None:
            raise ValueError(
                f"{self.name}: at least two cases, the last without a condition"
            )
        if any(c.condition is None for c in self.cases[:-1]):
            raise ValueError(f"{self.name}: only the last case may lack a condition")
        return self


class Transition(_Model):
    source: Name
    target: Name
    forward: Expression
    reverse: Expression


class KineticScheme(_Model):
    """Linear first-order transitions between states (rates may not read the scheme's states)."""

    name: Name
    states: list[Name]
    transitions: list[Transition]


class CurrentOutput(_Model):
    """A membrane current density (mA/cm2) on `ion`, or nonspecific when None."""

    ion: Name | None = None
    value: Expression


class MechanismDefinition(_Model):
    """A distributed membrane mechanism. Structural rules are checked here; numeric ones in `validate`."""

    name: Name
    kind: Literal["distributed"] = "distributed"
    description: str | None = None
    parameters: list[Parameter] = Field(default_factory=list)
    constants: list[Constant] = Field(default_factory=list)
    ions: list[IonUse] = Field(default_factory=list)
    states: list[StateVariable] = Field(default_factory=list)
    time_derivatives: list[TimeDerivative] = Field(default_factory=list)
    kinetic_schemes: list[KineticScheme] = Field(default_factory=list)
    derived: list[DerivedVariable] = Field(default_factory=list)
    conditional: list[ConditionalDerivedVariable] = Field(default_factory=list)
    currents: list[CurrentOutput] = Field(default_factory=list)
    exposures: list[Name] = Field(default_factory=list)

    # ------------------------------------------------------------ scope

    def declared(self) -> dict[str, tuple[str, Dimension]]:
        """name → (what, dimension) for every name an expression may read."""
        out: dict[str, tuple[str, Dimension]] = {
            n: ("intrinsic", d) for n, d in INTRINSICS.items()
        }

        def add(name: str, what: str, dim: Dimension) -> None:
            if name in out:
                raise ValueError(
                    f"{name!r} is declared twice ({out[name][0]} and {what})"
                )
            out[name] = (what, dim)

        for p in self.parameters:
            add(p.name, "parameter", p.dimension)
        for c in self.constants:
            add(c.name, "constant", c.dimension)
        for ion in self.ions:
            for n, d in ion.read_names().items():
                add(n, f"ion {ion.species}", d)
        for s in self.states:
            add(s.name, "state", s.dimension)
        for d in self.derived:
            add(d.name, "derived", d.dimension)
        for c in self.conditional:
            add(c.name, "conditional", c.dimension)
        return out

    def expressions(self) -> list[tuple[str, str, bool]]:
        """(where, text, is_condition) for every expression."""
        out: list[tuple[str, str, bool]] = []
        out += [(f"state {s.name} initial", s.initial, False) for s in self.states]
        out += [(f"{t.variable}'", t.value, False) for t in self.time_derivatives]
        out += [(f"derived {d.name}", d.value, False) for d in self.derived]
        for c in self.conditional:
            for k, case in enumerate(c.cases):
                if case.condition is not None:
                    out.append((f"{c.name} case {k} condition", case.condition, True))
                out.append((f"{c.name} case {k}", case.value, False))
        for ks in self.kinetic_schemes:
            for tr in ks.transitions:
                out.append((f"{ks.name} {tr.source}->{tr.target}", tr.forward, False))
                out.append((f"{ks.name} {tr.target}->{tr.source}", tr.reverse, False))
        out += [
            (f"current {c.ion or 'nonspecific'}", c.value, False) for c in self.currents
        ]
        return out

    def dependencies(self) -> dict[str, frozenset[str]]:
        """derived/conditional name → names it reads directly."""
        deps = {d.name: parse(d.value).names for d in self.derived}
        for c in self.conditional:
            names: set[str] = set()
            for case in c.cases:
                names |= parse(case.value).names
                if case.condition is not None:
                    names |= parse(case.condition, True).names
            deps[c.name] = frozenset(names)
        return deps

    def derived_order(self) -> list[str]:
        """Derived and conditional names in evaluation order."""
        deps = self.dependencies()
        order: list[str] = []
        state: dict[str, int] = {}

        def visit(n: str, path: tuple[str, ...]) -> None:
            if state.get(n) == 2:
                return
            if state.get(n) == 1:
                raise ValueError(
                    f"derived variables form a cycle: {' -> '.join((*path, n))}"
                )
            state[n] = 1
            for m in sorted(deps[n]):
                if m in deps:
                    visit(m, (*path, n))
            state[n] = 2
            order.append(n)

        for n in deps:
            visit(n, ())
        return order

    def closure(self, names: frozenset[str]) -> frozenset[str]:
        """`names` plus everything they read through derived variables."""
        deps = self.dependencies()
        seen: set[str] = set()
        todo = list(names)
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            todo += list(deps.get(n, ()))
        return frozenset(seen)

    def ode(self) -> dict[str, str]:
        """state → right-hand side, kinetic schemes lowered to ODEs."""
        rhs = {t.variable: t.value for t in self.time_derivatives}
        for ks in self.kinetic_schemes:
            terms: dict[str, list[str]] = {s: [] for s in ks.states}
            for tr in ks.transitions:
                flux = f"(({tr.forward}) * {tr.source} - ({tr.reverse}) * {tr.target})"
                terms[tr.source].append(f"- {flux}")
                terms[tr.target].append(f"+ {flux}")
            for s, ts in terms.items():
                rhs[s] = canonical("0 " + " ".join(ts))
        return rhs

    # ------------------------------------------------------------ structure

    @model_validator(mode="after")
    def _structure(self) -> Self:
        scope = self.declared()
        state_names = {s.name for s in self.states}
        derived_names = {d.name for d in self.derived} | {
            c.name for c in self.conditional
        }

        for where, text, cond in self.expressions():
            unknown = parse(text, cond).names - scope.keys()
            if unknown:
                raise ValueError(f"{where}: unknown name(s) {sorted(unknown)}")

        # Every state has exactly one source.
        sources: dict[str, str] = {}
        for t in self.time_derivatives:
            if t.variable not in state_names:
                raise ValueError(
                    f"time derivative of {t.variable!r}, which is not a state"
                )
            if t.variable in sources:
                raise ValueError(f"state {t.variable!r} has two derivatives")
            sources[t.variable] = "time derivative"
        for ks in self.kinetic_schemes:
            in_scheme = set(ks.states)
            for s in ks.states:
                if s not in state_names:
                    raise ValueError(f"kinetic scheme {ks.name}: {s!r} is not a state")
                if s in sources:
                    raise ValueError(
                        f"state {s!r} has a {sources[s]} and is in scheme {ks.name}"
                    )
                sources[s] = f"kinetic scheme {ks.name}"
            for tr in ks.transitions:
                if {tr.source, tr.target} - in_scheme:
                    raise ValueError(
                        f"kinetic scheme {ks.name}: transition outside its states"
                    )
                for rate in (tr.forward, tr.reverse):
                    if self.closure(parse(rate).names) & in_scheme:
                        raise ValueError(
                            f"kinetic scheme {ks.name}: a rate reads the scheme's states"
                        )
        missing = state_names - sources.keys()
        if missing:
            raise ValueError(
                f"state(s) {sorted(missing)} have no time derivative or scheme"
            )

        order = self.derived_order()  # raises on cycles
        del order

        # Initial values may not read states (they are what is being set).
        for s in self.states:
            if self.closure(parse(s.initial).names) & state_names:
                raise ValueError(f"initial value of {s.name!r} reads a state")

        # Ions.
        species = [i.species for i in self.ions]
        if len(set(species)) != len(species):
            raise ValueError("an ion species is used twice")
        for ion in self.ions:
            if (
                ion.concentration_state is not None
                and ion.concentration_state not in state_names
            ):
                raise ValueError(
                    f"ion {ion.species}: concentration_state is not a state"
                )
            if ion.concentration_state == f"{ion.species}i":
                raise ValueError(
                    f"ion {ion.species}: name the state, not {ion.species}i itself"
                )
            if ion.concentration_state is not None and "ci" in ion.reads:
                raise ValueError(
                    f"ion {ion.species}: owns <sp>i, so it cannot also read it"
                )
        writes = {i.species for i in self.ions if i.writes_current}
        for c in self.currents:
            if c.ion is not None and c.ion not in writes:
                raise ValueError(
                    f"current on {c.ion!r}, which the mechanism does not write"
                )
        if len({c.ion for c in self.currents}) != len(self.currents):
            raise ValueError("two current outputs on the same ion")
        if writes - {c.ion for c in self.currents}:
            raise ValueError(
                f"writes_current without a current output: {sorted(writes)}"
            )

        for x in self.exposures:
            if x not in state_names | derived_names:
                raise ValueError(f"exposure {x!r} is not a state or derived variable")
        return self
