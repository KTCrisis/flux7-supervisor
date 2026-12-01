# Publish sup7 on PyPI through trusted publishing

**Problem.** sup7 installed only from a Git URL, which follows `main`: no pinned version, a long line in the docs, and the name `flux7-supervisor` unreserved on PyPI (the `mem7` name was already lost that way).

**Decision.** A `v*` tag builds the wheel and publishes it to PyPI from `.github/workflows/release.yaml`. PyPI trusts the workflow through OIDC, scoped to the `pypi` environment: no token is stored anywhere. The version has one source, `src/sup7/__init__.py`; the workflow refuses a tag that does not match it. `sup7 --version` prints it.

**Why.** sup7 is a service one launches, not a library one imports, so the gain is distribution: `uv tool install flux7-supervisor`, pinned versions, the name held. A stored API token would be one more secret for a job that needs none.

**Where.** `.github/workflows/release.yaml`, `pyproject.toml` (`[tool.hatch.version]`), `src/sup7/cli.py`. PyPI side: a trusted publisher for owner `KTCrisis`, repository `flux7-supervisor`, workflow `release.yaml`, environment `pypi`.
