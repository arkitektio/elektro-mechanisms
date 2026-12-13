import pytest
from pydantic import ValidationError

from elektro_mechanisms import (
    Case,
    ConditionalDerivedVariable,
    DerivedVariable,
    MechanismDefinition,
    MechanismError,
    Parameter,
    StateVariable,
    TimeDerivative,
    definition_hash,
    validate,
)
from elektro_mechanisms.definition import CurrentOutput, Dimension
from elektro_mechanisms.expr import ExpressionError, parse
from elektro_mechanisms.library import HH, PAS


@pytest.mark.parametrize(
    "text",
    [
        "abs(v)",
        "max(v, 0)",
        "min(v, 0)",
        "H(v)",
        "floor(v)",
        "random(1)",
        "v > 0",
        "v if v else 1",
        "x[0]",
        "f(v)",
        "exp(v, 1)",
    ],
)
def test_grammar_refuses(text: str) -> None:
    with pytest.raises(ExpressionError):
        parse(text)


def test_canonical_form() -> None:
    assert parse("1 + 2*v").text == parse("1.0 + (2.0 * v)").text
    assert parse("exprel(-(v+40)/10)").names == {"v"}
    assert parse("v >= -20", condition=True).condition


def _leak(**extra: object) -> MechanismDefinition:
    return MechanismDefinition(
        name="leak",
        parameters=[
            Parameter(name="g", dimension=Dimension.CONDUCTANCE_DENSITY, default=1e-4)
        ],
        currents=[CurrentOutput(value="g * (v + 70)")],
        **extra,  # pyright: ignore[reportArgumentType]
    )


def test_structure_refuses() -> None:
    with pytest.raises(ValidationError, match="unknown name"):
        MechanismDefinition(name="x", currents=[CurrentOutput(value="gbar * v")])
    with pytest.raises(ValidationError, match="no time derivative"):
        _leak(states=[StateVariable(name="m", initial="0")])
    with pytest.raises(ValidationError, match="cycle"):
        _leak(
            derived=[
                DerivedVariable(name="a", value="b"),
                DerivedVariable(name="b", value="a"),
            ]
        )
    with pytest.raises(ValidationError, match="reserved"):
        MechanismDefinition(name="dt")


def test_hash_ignores_prose_and_order() -> None:
    a = HH.model_copy(update={"description": "other words"})
    b = HH.model_copy(update={"parameters": list(reversed(HH.parameters))})
    assert definition_hash(a) == definition_hash(b) == definition_hash(HH)
    c = HH.model_copy(
        update={
            "parameters": [
                HH.parameters[0].model_copy(update={"default": 0.13}),
                *HH.parameters[1:],
            ]
        }
    )
    assert definition_hash(c) != definition_hash(HH)


def test_library_validates() -> None:
    validate(HH)
    validate(PAS)


def test_unguarded_singularity_refused() -> None:
    gate = _leak(
        states=[StateVariable(name="m", initial="0")],
        derived=[
            DerivedVariable(
                name="a", value="0.0001 * (v + 30) / (1 - exp(-(v + 30) / 9))"
            )
        ],
        time_derivatives=[TimeDerivative(variable="m", value="a * (1 - m) - m")],
    )
    with pytest.raises(MechanismError, match="exprel"):
        validate(gate)


def _tau(cases: list[Case]) -> MechanismDefinition:
    return _leak(
        states=[StateVariable(name="l", initial="0")],
        conditional=[
            ConditionalDerivedVariable(
                name="taul", dimension=Dimension.TIME, cases=cases
            )
        ],
        time_derivatives=[TimeDerivative(variable="l", value="(1 - l) / taul")],
    )


def test_kink_refused_smooth_join_accepted() -> None:
    # kap.mod's taul: continuous at -20 mV, slope 0 -> 0.26: a kink.
    kink = _tau(
        [Case(condition="v > -20", value="5 + 2.6 * (v + 20) / 10"), Case(value="5")]
    )
    with pytest.raises(MechanismError, match="kink"):
        validate(kink)
    jump = _tau([Case(condition="v > -20", value="6"), Case(value="5")])
    with pytest.raises(MechanismError, match="jumps"):
        validate(jump)
    # A C1 join: quadratic meets its tangent line at v = 0.
    smooth = _tau(
        [
            Case(condition="v > 0", value="5 + v"),
            Case(value="5 + v + v ** 2 / 1000000000"),
        ]
    )
    report = validate(smooth)
    assert report.boundaries


def test_library_hashes_are_pinned() -> None:
    """The hash is the server's key and the client's create-or-get key: changing it is a break."""
    assert (
        definition_hash(PAS)
        == "b46ebdc38ee6077477eddbeafa79ff88a8646cad131cba1c83c5c50372ff936f"
    )
    assert (
        definition_hash(HH)
        == "c61d247818d16c4fcb57c260972fce1ec4acdf4b0e03c37d827562ffd038c722"
    )
