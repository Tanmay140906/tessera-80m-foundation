
import json
import regex

from functools import lru_cache

from config import (
    TOKENIZER_NAME,
    TOKENIZER_VERSION,
    SPECIAL_TOKENS,
    VOCAB_SIZE,
    ENCODER_CACHE_SIZE,
)

from pretokenizer import PATTERN

from reference_bpe import merge_pairs


class TesseraTokenizer:

    def __init__(
        self,
        merges,
        special_tokens=None,
        pattern=PATTERN,
        vocab_size=VOCAB_SIZE
    ):

        self.merges = dict(merges)

        self.special_tokens = dict(
            SPECIAL_TOKENS
            if special_tokens is None
            else special_tokens
        )

        self.pattern = pattern
        self.regex = regex.compile(pattern)

        self.vocab_size = vocab_size

        self.vocab = {
            idx: bytes([idx])
            for idx in range(256)
        }

        for pair, idx in sorted(
            self.merges.items(),
            key=lambda item: item[1]
        ):

            p0, p1 = pair

            self.vocab[idx] = (
                self.vocab[p0] + self.vocab[p1]
            )

        self.special_ids = {
            idx: name.encode("utf-8")

            for name, idx
            in self.special_tokens.items()
        }

        self.cached_encode_segment = lru_cache(
            maxsize=ENCODER_CACHE_SIZE
        )(self.encode_segment)

    def encode_segment(self, segment):

        tokens = tuple(segment)

        while len(tokens) > 1:

            pairs = zip(tokens, tokens[1:])

            pair = min(
                pairs,
                key=lambda p: self.merges.get(
                    p, float("inf")
                )
            )

            if pair not in self.merges:
                break

            tokens = merge_pairs(
                tokens,
                pair,
                self.merges[pair]
            )

        return tokens

    def encode(
        self,
        text,
        add_bos=False,
        add_eos=False
    ):

        output = []

        if add_bos:
            output.append(
                self.special_tokens["<|bos|>"]
            )

        for match in self.regex.finditer(text):

            segment = match.group().encode("utf-8")

            if len(segment) <= 128:

                tokens = self.cached_encode_segment(
                    segment
                )

            else:

                tokens = self.encode_segment(
                    segment
                )

            output.extend(tokens)

        if add_eos:
            output.append(
                self.special_tokens["<|eos|>"]
            )

        return output

    def decode(self, tokens, skip_special=True):

        output = bytearray()

        for idx in tokens:

            if idx in self.special_ids:

                if not skip_special:
                    output.extend(
                        self.special_ids[idx]
                    )

            elif idx in self.vocab:

                output.extend(self.vocab[idx])

            else:

                raise ValueError(
                    f"Invalid token ID: {idx}"
                )

        return output.decode(
            "utf-8",
            errors="strict"
        )

    def save(self, path):

        data = {
            "name": TOKENIZER_NAME,
            "version": TOKENIZER_VERSION,
            "vocab_size": self.vocab_size,
            "normalization": None,
            "encoding": "utf-8",
            "pattern": self.pattern,
            "special_tokens": self.special_tokens,

            "merges": [
                [p0, p1, idx]

                for (p0, p1), idx
                in sorted(
                    self.merges.items(),
                    key=lambda item: item[1]
                )
            ],

            "vocab": {
                str(idx): value.hex()
                for idx, value in self.vocab.items()
            }
        }

        path.write_text(
            json.dumps(data, indent=2),
            encoding="utf-8"
        )

    @classmethod
    def load(cls, path):

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        merges = {
            (p0, p1): idx

            for p0, p1, idx
            in data["merges"]
        }

        return cls(
            merges=merges,
            special_tokens=data["special_tokens"],
            pattern=data["pattern"],
            vocab_size=data["vocab_size"]
        )
