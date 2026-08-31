# Split prep → WorldTreeNetwork/iron-lab

This tree **is** the lab. Do not vendor `third_party/`.

When creating the public repo:

1. Working tree must not contain `third_party/`, `.venv/`, `target/`, `.metacoding/`, `.omc/`.
2. `gh repo create WorldTreeNetwork/iron-lab --public --source=. --remote=origin`
3. Keep dual `LICENSE-MIT` + `LICENSE-APACHE`.
4. Binary name `ironlab`. Python project name `ironlab`.
5. Pins live in `toolchain-pins.toml`; clones happen on `just fetch-sources`.
6. Leave Parakeet ASR-runtime beads deferred; operators in `operators/` are the sample set.

Do not copy `.metacoding/` or `.omc/`.
