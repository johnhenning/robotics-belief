"""Verify public headers installed from a wheel against the source checkout."""

from importlib.metadata import distribution
from pathlib import Path

root = Path(__file__).resolve().parents[1]
headers = sorted((root / "include/robotics_belief").glob("*.hpp"))
if not headers:
    raise RuntimeError("No public headers in the source tree")
dist = distribution("robotics-belief")
for source in headers:
    relative = source.relative_to(root)
    (entry,) = (item for item in dist.files or () if item.parts[-3:] == relative.parts)
    installed = dist.locate_file(entry)
    if installed.read_bytes() != source.read_bytes():
        raise RuntimeError(f"Installed header differs from source at {installed}")
