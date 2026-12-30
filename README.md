# Burn scars from satellite

Measures the area burned in Brasília National Park in September 2024 from two free Sentinel-2 images. The design is in [SPEC.md](SPEC.md).

**Status:** phase 1 of 6 (ingest) is built. There is no burned-area result yet.

```bash
uv sync
uv run burnscar ingest --config configs/pnb_2024.yaml   # about 80 MB, no account needed
uv run pytest                                           # offline tests
uv run pytest -m data                                   # checks on the ingested files
```

Contains modified Copernicus Sentinel data 2024. Park boundary: ICMBio. Code: AGPL-3.0.
