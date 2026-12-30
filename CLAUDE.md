# Rules

Copied from the "Rules" list in SPEC.md, which is the source of truth for this project.

- Work one phase at a time and stop at the end of each for review.
- Never invent a result. If a download or a step fails, say so and stop.
- Never change the threshold to get closer to the official figure.
- Every number in the README, video or post is read from a gold table.
- Read scale and offset from the STAC item; do not hard-code them.
- Store the scene IDs, config hash and git commit with every run.
- Keep data, model weights and video out of git. Hand labels are the exception: they live in `labels/` so a fresh clone can reproduce the result.
- Check current Ultralytics docs before writing the dataset YAML.

# Commands

- `uv sync` installs, `uv run pytest` runs the offline tests.
- `uv run burnscar ingest --config configs/pnb_2024.yaml` runs phase 1.
- `uv run burnscar detect --config configs/pnb_2024.yaml` runs phase 2.
- `uv run burnscar label` then `uv run burnscar score` (same `--config`) run phase 3. Never write answers into `labels/*_labels.csv` yourself; they come from a person.
- `uv run pytest -m data` checks the real files (run ingest and detect first).
