# Historical dependency PR disposition

Scope: supported Python 3.10/3.11 Linux **synthetic engineering** profiles only.
This maintenance does not modify any original human record, raw dataset,
archived binary, historical W&B run export, historical references, or
research protocol. Do not treat newer selected package versions as a full
security audit, rights clearance, or real scientific result.

## Current install consumers, verified before maintenance

The exact main commit `a5bdb993ee7dbecc77515456715e84673d7c3a6c` already
replaced the old 2023 root requirements with `.[ml]`. Its
[pyproject.toml](../pyproject.toml) pins the active direct dependencies.
The optional historical archive profile is not a supported CI install.
The original 2023 pin list in
[`requirements/legacy-2023.txt`](../requirements/legacy-2023.txt)
is an unchanged historical record, not an active installation target.

The exact successful 2026-12-31 main workflow jobs resolved these
maintenance-related packages (observations of installed distribution
versions, not a fully transitive lock):

| Profile | Hosted evidence | Observed maintenance subset |
| --- | --- | --- |
| Python 3.10 ML | [CI job](https://github.com/Akshat4112/syntactic-error-in-neural-networks/actions/runs/53031024266/job/164207196903) | aiohttp 3.14.5, pyarrow 16.1.0, Werkzeug 3.1.9, urllib3 2.8.1, Pillow 12.3.0, mpmath 1.3.0 |
| Python 3.11 ML | [CI job](https://github.com/Akshat4112/syntactic-error-in-neural-networks/actions/runs/53031024266/job/164207197156) | Same except Pillow 13.0.0 |
| Python 3.11 dedicated ML | [Split smoke](https://github.com/Akshat4112/syntactic-error-in-neural-networks/actions/runs/53031024263/job/164207198280) | Same 3.11 subset |
| Python 3.11 isolated demo | [Demo smoke](https://github.com/Akshat4112/syntactic-error-in-neural-networks/actions/runs/53031024201/job/164207196754) | Pillow 13.0.0 and mpmath 1.3.0; other subset packages not listed in this profile’s fresh install log |
| Python 3.11 notebook | [Notebook smoke](https://github.com/Akshat4112/syntactic-error-in-neural-networks/actions/runs/53031024245/job/164207196717) | Same 3.11 ML subset |

These jobs did not list GitPython among newly installed active packages.
The new installed-profile metadata check rejects a missing or mismatched
required subset version and any GitPython presence in the supported clean
profiles. PyArrow 16.1.0 remains the existing direct pin for the
datasets 2.x/NumPy 1.x boundary; no attempted downgrade to 14.0.1.

Use [maintenance-constraints.txt](../requirements/maintenance-constraints.txt)
when installing the supported profiles, including the compatibility
requirements.txt entry point. The constraints freeze only the observed
subset and do not install unrelated packages. They are **not** a complete,
hash-locked environment: all other transitives, OS, pip and independently
provisioned build tooling remain as before. The isolated demo and ML
dependency boundaries are preserved. In particular, do not mix the Gradio
and ML Hugging Face environments.

The four existing CPU/synthetic workflows apply the same constraints,
`pip check` and the installed profile metadata verifier:

```sh
python scripts/verify_maintenance_dependencies.py ml
# Or: notebook, or demo in its separate supported CI environment.
```

The official dataset acquisition workflow is unchanged and not triggered by
this maintenance. No historical or real data/model access is required.

## Exact historical PR targets and disposition

All six old root requirements pull requests make a one-line change against
the obsolete 2023 install list. Merging them would not represent the current
maintained dependency stack. Three older W&B pin changes target an original
2023 run's exported metadata, not dependency source; that path is absent
from the current main tree. Do not rewrite or reintroduce an export with
new dependency values, and do not rewrite or delete Git history.

| Pull request | Old proposed pin | Current supported disposition |
| --- | --- | --- |
| #6 | Pillow 10.0.1 | Existing 12.3.0/13.0.0 selected by Python version |
| #7 | GitPython 3.1.37 | Not a supported active profile dependency; check clean environment absence |
| #8 | urllib3 1.26.18 | Existing 2.8.1 |
| #9 | Werkzeug 3.0.1 | Existing 3.1.9 |
| #10 | pyarrow 14.0.1 | Existing direct 16.1.0 |
| #11 | aiohttp 3.8.6 | Existing 3.14.5 |
| #1 | wheel 0.38.1 in historical W&B export | Historical target absent; current build declaration wheel >=0.43,<1 (0.48.0 observed in ML runtime install); do not change export |
| #2 | mpmath 1.3.0 in historical W&B export | Historical target absent; active CPU PyTorch transitive mpmath 1.3.0 maintained |
| #3 | setuptools 65.5.1 in historical W&B export | Historical target absent; current build declaration setuptools >=69,<76; do not change export |

Once the constrained candidate passes the actual supported clean installs
and all applicable hosted tests, retire these PRs as superseded or
inapplicable **in the supported install**, not as merged patches.
The archived old requirements file, old Git history and unresolved
historical security/asset/privacy/rights concerns are explicitly not fixed
by this classification. No claims are made about running the old standalone
archive or historical notebooks. No official benchmark, human behavioral
result, deployment, release or licensing gate is changed.
