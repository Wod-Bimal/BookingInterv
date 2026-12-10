import sys
from pathlib import Path

from app.services.chunking import get_chunker
from app.services.extraction import extract_text

path = Path(sys.argv[1])
text = extract_text(path.name, path.read_bytes())
print(f"Document length: {len(text)} characters\n")

for strategy in ("fixed", "recursive"):
    chunks = get_chunker(strategy).chunk(text)  # type: ignore[arg-type]
    lengths = [len(c) for c in chunks]
    print(f"=== {strategy.upper()} ===")
    print(f"chunks: {len(chunks)} | shortest: {min(lengths)} | longest: {max(lengths)}")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- chunk {i} ({len(chunk)} chars) ---\n{chunk}")
    print()