# Split prep → WorldTreeNetwork/iron-lab

This tree **is** the lab. Do not vendor `third_party/`.

When creating the public repo:

1. `gh repo create WorldTreeNetwork/iron-lab --public --source=. --remote=origin` from a clean copy **without** `third_party/`, `.venv/`, `target/`.
2. Keep dual `LICENSE-MIT` + `LICENSE-APACHE`.
3. Binary name `ironlab`. README already describes the product.
4. Pin Peano wheel + mlir-aie commit in `pyproject.toml` / Justfile; clones happen on `just fetch-sources`.
5. Leave Parakeet beads deferred; dwconv is the sample operator.

Do not copy `.metacoding/` or `.omc/`.
