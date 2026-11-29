# betacell

Mechanistic multi-scale simulation of the pancreatic beta cell. The goal is to map, from candidate genes into the
inner workings of the beta cell, which genetic combinations could theoretically trigger the loss of those cells
and diabetes.

> **Standing disclaimer (SPEC 1.3).** Model-generated hypotheses. Gene-to-parameter mappings are assumptions with
> stated confidence. Margins are in model units of tolerated insulin resistance and have no validated relation to
> any clinical index. Absence of a predicted interaction is not evidence of absence: the screen can only find
> interactions among mechanisms that were put in.

This is theoretical, hypothesis-generating research software. It is not a clinical predictor, not a diagnostic and
not validated against patient data. No number in it was checked against a journal full text; every parameter, gene
effect and acceptance range carries a provenance tag (`docs/SPEC.md`, section 0), and the strongest provenance is
author model code.

## Layout

- `docs/SPEC.md` - the implementation specification (model equations, gene catalog, screen design, build units).
- `src/betacell/` - the package (src layout):
  - `params.py`, `types.py`, `units.py`, `provenance.py`, `config.py`, `rng.py`, `cache.py` - core contracts;
  - `data/params/registry.yaml` + `profile_human.yaml`, `profile_mouse.yaml` - the parameter registry;
  - `data/environments.toml` - standard scenarios and drug clamps;
  - `fast/`, `slow/`, `organism/`, `engine/`, `genes/`, `screen/`, `validation/`, `calibration/`, `report/`.
- `tests/unit`, `tests/numerics`, `tests/acceptance`.

## Install and test

```
pip install -e .[dev]
python -m pytest -q                 # everything, including the tests marked slow (about 15 min on 4 cores)
python -m pytest -q -m "not slow"   # skip anything marked slow (about 3 min)
python -m pytest -q -m slow         # only the slow tests (about 12 min): full margins, explicit reference runs,
                                    # confirmation of a hit at K = 7, Tier F table
```

## First steps

```python
import betacell
from betacell import ParamRegistry

reg = ParamRegistry.load("human")       # registry + profile overlay (+ calibrated overlay if present)
p = reg.defaults()                      # one-row ParamSet of the reference individual
p["slow.K_P"]                           # array of shape (N, 1)
reg["slow.K_P"].provenance              # every number names where it comes from
print(betacell.STANDING_DISCLAIMER)
```
