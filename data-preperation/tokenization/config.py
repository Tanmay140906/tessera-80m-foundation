
from pathlib import Path

TOKENIZATION_DIR = Path(__file__).resolve().parent
ROOT_DIR = TOKENIZATION_DIR.parent

CORPUS_DIR = ROOT_DIR / "cleaned_v2" / "shards"

INTERMEDIATE_DIR = TOKENIZATION_DIR / "intermediate"
ARTIFACTS_DIR = TOKENIZATION_DIR / "artifacts"
TOKENIZED_DIR = TOKENIZATION_DIR / "tokenized"

VALIDATION_FILE = INTERMEDIATE_DIR / "validation.jsonl"
FREQUENCIES_FILE = INTERMEDIATE_DIR / "frequencies.sqlite"
CORPUS_REPORT = INTERMEDIATE_DIR / "corpus_report.json"

TOKENIZER_FILE = ARTIFACTS_DIR / "tokenizer.json"

# Corpus configuration
TEXT_FIELD = "text"
VALIDATION_FRACTION = 0.005
RANDOM_SEED = 42

# Tokenizer configuration
TOKENIZER_NAME = "Tessera-BPE"
TOKENIZER_VERSION = "1.0.0"

VOCAB_SIZE = 32000
BASE_VOCAB_SIZE = 256

SPECIAL_TOKENS = {
    "<|pad|>": 31997,
    "<|bos|>": 31998,
    "<|eos|>": 31999,
}

NUM_MERGES = (
    VOCAB_SIZE
    - BASE_VOCAB_SIZE
    - len(SPECIAL_TOKENS)
)

EOS_ID = SPECIAL_TOKENS["<|eos|>"]

# Aggregation configuration
AGGREGATION_BATCH_BYTES = 32 * 1024 * 1024

# Encoder configuration
ENCODER_CACHE_SIZE = 100000

# Output configuration
TOKEN_DTYPE = "<u2"
OUTPUT_SHARD_TOKENS = 50_000_000

# Logging
LOG_EVERY_MERGES = 100


def create_directories():
    for directory in [
        INTERMEDIATE_DIR,
        ARTIFACTS_DIR,
        TOKENIZED_DIR,
        TOKENIZED_DIR / "train",
        TOKENIZED_DIR / "validation",
    ]:
        directory.mkdir(parents=True, exist_ok=True)
