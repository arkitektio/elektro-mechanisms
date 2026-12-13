# elektro-mechanisms

Membrane mechanisms (ion channels, concentration pools) as data: a pydantic
`MechanismDefinition` shaped after LEMS ComponentTypes (parameters, states, time
derivatives, derived and conditional variables, kinetic schemes, ion uses), with
expressions in a small smooth grammar.

Everything a definition can say is differentiable: no events, resets or regimes, no
`abs`/`max`/`min`/step functions; clamps are `softplus`, HH rate singularities are
`exprel`. Conditionals exist only to patch removable singularities and must agree in
value and slope at their boundaries.

One definition, two engines:

- `elektro_mechanisms.emit.jaxley` builds a Jaxley channel (`[jaxley]` extra).
- `elektro_mechanisms.emit.nmodl` writes NEURON `.mod` text, with the suffix mangled
  by the definition hash.

```python
from elektro_mechanisms import MechanismDefinition, validate, definition_hash
from elektro_mechanisms.library import HH

report = validate(HH)  # structure + numeric continuity/finiteness
print(definition_hash(HH))  # descriptions are not part of the hash
```

Units are fixed per dimension (NEURON's): mV, ms, S/cm2, mA/cm2, mM, degC, um.
