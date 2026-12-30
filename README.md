# Burn scars from satellite

Measures the area burned in Brasília National Park in September 2024 from two free Sentinel-2 images. The design is in [SPEC.md](SPEC.md).

**Status:** phases 1 and 2 of 6 (ingest, detect) are done and phase 3 (label and score) is waiting for hand labels. The burned area is measured at five thresholds; the final figure waits until hand labels choose one of them.

```bash
uv sync
uv run burnscar ingest --config configs/pnb_2024.yaml   # about 80 MB, no account needed
uv run burnscar detect --config configs/pnb_2024.yaml   # writes gold_burn_summary
uv run pytest                                           # offline tests
uv run pytest -m data                                   # checks on the real files
```

Contains modified Copernicus Sentinel data 2024. Park boundary: ICMBio. Code: AGPL-3.0.
