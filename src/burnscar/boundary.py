"""Bronze layer: official park boundary from ICMBio."""

from pathlib import Path

import geopandas as gpd
import requests

from burnscar.ingest import IngestError, download, sha256


def ingest_boundary(cfg: dict) -> tuple[Path, int]:
    """Return the boundary GeoParquet path and how many files were downloaded."""
    b = cfg["boundary"]
    bronze = Path(cfg["data_dir"]) / "bronze"
    archive = bronze / "icmbio" / b["url"].rsplit("/", 1)[1]
    dest = bronze / "bronze_boundary.parquet"

    if archive.exists() and dest.exists():
        saved = gpd.read_parquet(dest).iloc[0]
        if (saved["cd_cnuc"], saved["source_url"], saved["source_sha256"]) == (
            b["cd_cnuc"], b["url"], sha256(archive)
        ):
            return dest, 0

    try:
        r = download(b["url"])
    except requests.RequestException as e:
        hint = ""
        if getattr(e.response, "status_code", None) == 404:
            hint = " ICMBio may have published a newer file; update boundary.url in the config."
        raise IngestError(f"Boundary download failed: {e}.{hint}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive.with_suffix(".part")
    tmp.write_bytes(r.content)
    tmp.replace(archive)

    parks = gpd.read_file(f"zip://{archive.resolve()}")
    park = parks[parks["cd_cnuc"] == b["cd_cnuc"]].copy()
    if len(park) != 1:
        raise IngestError(f"cd_cnuc {b['cd_cnuc']}: expected 1 boundary, got {len(park)}")
    park["source_url"] = b["url"]
    park["source_sha256"] = sha256(archive)
    park.to_parquet(dest)
    return dest, 1
