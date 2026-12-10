import sys
from pathlib import Path

from app.services.extraction import ExtractionError, extract_text

path = Path(sys.argv[1])
try:
    text = extract_text(path.name, path.read_bytes())
except ExtractionError as exc:
    print(f"{type(exc).__name__}: {exc}")
else:
    print(f"Extracted {len(text)} characters. First 500:\n")
    print(text[:500])