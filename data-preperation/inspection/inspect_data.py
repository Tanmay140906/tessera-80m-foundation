import argparse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+", type=Path)
a = p.parse_args()

for path in a.files:
    print(f"\n{path}: {path.stat().st_size:,} bytes")

    with path.open("rb") as f:
        for i in range(40):
            line = f.readline(4096)

            if not line:
                break

            print(i + 1, repr(line[:300]))
