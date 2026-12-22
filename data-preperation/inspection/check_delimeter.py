
from pathlib import Path
import re

path = Path("data/fineweb_edu.txt")

# Read only the first 16 MiB.
with path.open("rb") as f:
    sample = f.read(16 * 1024 * 1024)

markers = [
    b"<|endoftext|>",
    b"<|end_of_text|>",
    b"<|eot_id|>",
    b"<|im_end|>",
    b"<EOS>",
    b"</s>",
    b"\n\n",
    b"\r\n\r\n",
]

print(f"File size: {path.stat().st_size / 1024**3:.2f} GiB")
print(f"Sample size: {len(sample):,} bytes")

print("\n--- DELIMITER COUNTS ---")

for marker in markers:
    print(f"{marker!r}: {sample.count(marker):,}")

print("\n--- STANDALONE DELIMITERS ---")

count = sum(
    line == b"<|endoftext|>"
    for line in sample.splitlines()
)

print(f"Standalone <|endoftext|>: {count:,}")

print("\n--- FIRST 2000 BYTES ---")
print(repr(sample[:2000]))

print("\n--- TEXT AROUND DELIMITER ---")

position = sample.find(b"<|endoftext|>")

if position != -1:
    print(repr(sample[max(0, position - 150):position + 150]))
else:
    print("Delimiter not found in sample.")

print("\n--- LINE LENGTH STATISTICS ---")

lines = sample.splitlines()

print(f"Number of lines: {len(lines):,}")
print(f"Longest line: {max(map(len, lines), default=0):,} bytes")
print(f"Average line: {sum(map(len, lines)) / max(1, len(lines)):.2f} bytes")
