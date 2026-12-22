from pathlib import Path

path = Path("data/fineweb_edu.txt")

with path.open("r", encoding="utf-8") as f:
    for i in range(60):
        line = f.readline()

        if not line:
            break

        print(f"{i + 1:03d}: {line!r}")