"""Standard definitions: NEURON's pas and hh, written in the smooth grammar."""

from .definition import (
    CurrentOutput,
    DerivedVariable,
    Dimension,
    IonUse,
    MechanismDefinition,
    Parameter,
    StateVariable,
    TimeDerivative,
)

PAS = MechanismDefinition(
    name="pas",
    description="Passive leak (NEURON's pas).",
    parameters=[
        Parameter(name="g", dimension=Dimension.CONDUCTANCE_DENSITY, default=0.001),
        Parameter(name="e", dimension=Dimension.VOLTAGE, default=-70.0),
    ],
    currents=[CurrentOutput(value="g * (v - e)")],
)


def _gate(x: str, alpha: str, beta: str) -> list[DerivedVariable]:
    return [
        DerivedVariable(name=f"alpha_{x}", dimension=Dimension.RATE, value=alpha),
        DerivedVariable(name=f"beta_{x}", dimension=Dimension.RATE, value=beta),
        DerivedVariable(name=f"{x}inf", value=f"alpha_{x} / (alpha_{x} + beta_{x})"),
        DerivedVariable(
            name=f"{x}tau",
            dimension=Dimension.TIME,
            value=f"1 / (q10 * (alpha_{x} + beta_{x}))",
        ),
    ]


HH = MechanismDefinition(
    name="hh",
    description="Squid axon Hodgkin-Huxley (NEURON's hh.mod, without its tables).",
    parameters=[
        Parameter(name="gnabar", dimension=Dimension.CONDUCTANCE_DENSITY, default=0.12),
        Parameter(name="gkbar", dimension=Dimension.CONDUCTANCE_DENSITY, default=0.036),
        Parameter(name="gl", dimension=Dimension.CONDUCTANCE_DENSITY, default=0.0003),
        Parameter(name="el", dimension=Dimension.VOLTAGE, default=-54.3),
    ],
    ions=[
        IonUse(species="na", valence=1, reads=["erev"], writes_current=True),
        IonUse(species="k", valence=1, reads=["erev"], writes_current=True),
    ],
    states=[StateVariable(name=x, initial=f"{x}inf") for x in "mhn"],
    time_derivatives=[
        TimeDerivative(variable=x, value=f"({x}inf - {x}) / {x}tau") for x in "mhn"
    ],
    derived=[
        DerivedVariable(name="q10", value="3 ** ((celsius - 6.3) / 10)"),
        *_gate("m", "exprel(-(v + 40) / 10)", "4 * exp(-(v + 65) / 18)"),
        *_gate("h", "0.07 * exp(-(v + 65) / 20)", "1 / (exp(-(v + 35) / 10) + 1)"),
        *_gate("n", "0.1 * exprel(-(v + 55) / 10)", "0.125 * exp(-(v + 65) / 80)"),
    ],
    currents=[
        CurrentOutput(ion="na", value="gnabar * m ** 3 * h * (v - ena)"),
        CurrentOutput(ion="k", value="gkbar * n ** 4 * (v - ek)"),
        CurrentOutput(value="gl * (v - el)"),
    ],
    exposures=["m", "h", "n"],
)

LIBRARY: dict[str, MechanismDefinition] = {d.name: d for d in (PAS, HH)}
