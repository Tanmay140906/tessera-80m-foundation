import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT = ROOT / "artifacts" / "tokenizer.json"
OUTPUT = ROOT / "artifacts" / "vocabulary.json"

with INPUT.open("r", encoding="utf-8") as f:
    data = json.load(f)

vocab = {}
invalid_utf8 = 0

for token_id, hex_value in data["vocab"].items():
    raw_bytes = bytes.fromhex(hex_value)

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("utf-8", errors="backslashreplace")
        invalid_utf8 += 1

    vocab[token_id] = text

# Include special tokens
for token, token_id in data["special_tokens"].items():
    vocab[str(token_id)] = token

# Sort by numerical token ID
vocab = dict(sorted(vocab.items(), key=lambda x: int(x[0])))

with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, indent=4)

print(f"Vocabulary exported: {OUTPUT}")
print(f"Total tokens: {len(vocab):,}")
print(f"Valid UTF-8 tokens: {len(vocab) - invalid_utf8:,}")
print(f"Incomplete/invalid UTF-8 tokens: {invalid_utf8:,}")
print(f"File size: {OUTPUT.stat().st_size / 1024:.2f} KiB")