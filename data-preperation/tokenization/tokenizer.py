
import json
import regex
from pathlib import Path
from encoder import encode_hybrid

from artifact_validation import load_validated_artifact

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

        self.byte_to_id = {
            value: idx
            for idx, value in self.vocab.items()
        }

        if len(self.byte_to_id) != len(self.vocab):
            raise ValueError("Duplicate vocabulary byte sequences")

        # EXISTING: Keep unchanged
        self.special_ids = {
            idx: name.encode("utf-8")
            for name, idx in self.special_tokens.items()
        }

        self.cached_encode_segment = lru_cache(
            maxsize=ENCODER_CACHE_SIZE
        )(self.encode_segment)
    
    def token_to_id(self, token):

        if isinstance(token, str):

            if token in self.special_tokens:
                return self.special_tokens[token]

            token = token.encode("utf-8")

        if not isinstance(token, bytes):
            raise TypeError("Token must be str or bytes")

        if token not in self.byte_to_id:
            raise KeyError(f"Token not found: {token!r}")

        return self.byte_to_id[token]

    def id_to_bytes(self, token_id):

        if token_id in self.vocab:
            return self.vocab[token_id]

        if token_id in self.special_ids:
            return self.special_ids[token_id]

        raise ValueError(f"Invalid token ID: {token_id}")

    def id_to_token(self, token_id, errors="backslashreplace"):

        return self.id_to_bytes(token_id).decode(
            "utf-8",
            errors=errors
        )

    def get_vocab(self):

        return {
            **self.vocab,
            **self.special_ids,
        }

    def encode_segment_reference(self, segment):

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

    def encode_segment(self, segment):
        return encode_hybrid(
            segment=segment,
            merges=self.merges,
            byte_to_id=self.byte_to_id,
            heap_threshold=16
        )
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

    def encode_batch(
        self,
        texts,
        add_bos=False,
        add_eos=False
    ):

        return [
            self.encode(
                text,
                add_bos=add_bos,
                add_eos=add_eos
            )
            for text in texts
        ]


    def encode_iter(
        self,
        texts,
        add_bos=False,
        add_eos=False
    ):

        for text in texts:

            yield self.encode(
                text,
                add_bos=add_bos,
                add_eos=add_eos
            )


    def cache_info(self):

        return self.cached_encode_segment.cache_info()


    def clear_cache(self):

        self.cached_encode_segment.cache_clear()
        
    def decode_bytes(self, tokens, skip_special=True):
        output = bytearray()

        for idx in tokens:

            if type(idx) is not int:
                raise TypeError(
                    f"Token ID must be an integer: {idx!r}"
                )

            if idx in self.special_ids:

                if not skip_special:
                    output.extend(self.special_ids[idx])

            elif idx in self.vocab:

                output.extend(self.vocab[idx])

            else:

                raise ValueError(
                    f"Invalid token ID: {idx}"
                )

        return bytes(output)

    def decode(
        self,
        tokens,
        skip_special=True,
        errors="strict"
    ):

        if errors not in {
            "strict",
            "replace",
            "ignore",
            "backslashreplace"
        }:
            raise ValueError(
                f"Unsupported UTF-8 error policy: {errors}"
            )

        raw_bytes = self.decode_bytes(
            tokens,
            skip_special=skip_special
        )

        return raw_bytes.decode(
            "utf-8",
            errors=errors
        )
    
    def save(self, path):

        path = Path(path)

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

        data = load_validated_artifact(path)

        merges = {
            (p0, p1): idx
            for p0, p1, idx in data["merges"]
        }

        return cls(
            merges=merges,
            special_tokens=data["special_tokens"],
            pattern=data["pattern"],
            vocab_size=data["vocab_size"]
        )
