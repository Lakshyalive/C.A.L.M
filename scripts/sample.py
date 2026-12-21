"""Read the small, original fixture without loading models or reading private files."""
from pathlib import Path

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "reflections.txt"


def passages(path=SAMPLE):
    rows = [p.strip() for p in path.read_text(encoding="utf-8").split("\n\n") if p.strip()]
    if not rows or len(rows) != len(set(rows)):
        raise ValueError("Expected distinct, nonempty sample passages")
    return rows
