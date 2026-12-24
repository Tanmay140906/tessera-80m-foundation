import random
import sys
import unittest

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from tokenizer import TesseraTokenizer
from encoder import encode_heap, encode_reference


ARTIFACT = ROOT / "artifacts" / "tokenizer.json"


class TestTokenizer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.tokenizer = TesseraTokenizer.load(ARTIFACT)

        cls.text_cases = [
            "",
            "Hello world!",
            "The quick brown fox jumps over the lazy dog.",
            "hello hello hello hello",
            "   leading and trailing spaces   ",
            "\t\tHello\n\nWorld\r\n",
            "\x00\x01\x02",
            "1234567890",
            "3.141592653589793",
            "https://example.com/path?q=hello",
            "def factorial(n):\n    return n * factorial(n-1)",
            "for i in range(100):\n    print(i)",
            "नमस्ते दुनिया",
            "తెలుగు భాష",
            "你好世界",
            "こんにちは世界",
            "안녕하세요",
            "مرحبا بالعالم",
            "Привет мир",
            "Bonjour le monde",
            "😀🚀🔥💻",
            "👨‍👩‍👧‍👦",
            "e\u0301",
            "é",
            "∫ x² dx = x³/3 + C",
            "<|bos|> <|eos|> <|pad|>",
            "a" * 10000,
            "ab" * 5000,
            " " * 10000,
        ]

    def test_roundtrip(self):

        for text in self.text_cases:

            with self.subTest(text=repr(text[:50])):

                ids = self.tokenizer.encode(text)

                decoded = self.tokenizer.decode(ids)

                self.assertEqual(text, decoded)

    def test_reference_equivalence(self):

        for text in self.text_cases:

            expected = []

            for match in self.tokenizer.regex.finditer(text):

                segment = match.group().encode("utf-8")

                expected.extend(
                    self.tokenizer.encode_segment_reference(
                        segment
                    )
                )

            actual = self.tokenizer.encode(text)

            self.assertEqual(expected, actual)

    def test_all_vocabulary_segments(self):

        for idx, segment in self.tokenizer.vocab.items():

            expected = (
                self.tokenizer.encode_segment_reference(
                    segment
                )
            )

            actual = self.tokenizer.encode_segment(segment)

            self.assertEqual(
                expected,
                actual,
                f"Mismatch for vocabulary token {idx}"
            )

    def test_all_base_bytes(self):

        for idx in range(256):

            self.assertEqual(
                self.tokenizer.decode_bytes([idx]),
                bytes([idx])
            )

    def test_all_token_ids(self):

        for idx in range(self.tokenizer.vocab_size):

            expected = self.tokenizer.id_to_bytes(idx)

            actual = self.tokenizer.decode_bytes(
                [idx],
                skip_special=False
            )

            self.assertEqual(expected, actual)

    def test_random_byte_segments(self):

        rng = random.Random(42)

        for _ in range(2000):

            length = rng.randint(1, 512)

            segment = rng.randbytes(length)

            expected = (
                self.tokenizer.encode_segment_reference(
                    segment
                )
            )

            actual = self.tokenizer.encode_segment(segment)

            self.assertEqual(expected, actual)

            self.assertEqual(
                self.tokenizer.decode_bytes(actual),
                segment
            )

    def test_random_unicode(self):

        rng = random.Random(42)

        for _ in range(500):

            chars = []

            for _ in range(rng.randint(1, 200)):

                codepoint = rng.randint(0, 0x10FFFF)

                # Exclude surrogate code points
                if 0xD800 <= codepoint <= 0xDFFF:
                    continue

                chars.append(chr(codepoint))

            text = "".join(chars)

            ids = self.tokenizer.encode(text)

            self.assertEqual(
                self.tokenizer.decode(ids),
                text
            )

    def test_heap_equivalence(self):

        rng = random.Random(42)

        alphabet = b"abcde abcde 12345"

        for _ in range(1000):

            segment = bytes(
                rng.choice(alphabet)
                for _ in range(rng.randint(1, 512))
            )

            expected = (
                self.tokenizer.encode_segment_reference(
                    segment
                )
            )

            self.assertEqual(
                encode_heap(
                    segment,
                    self.tokenizer.merges
                ),
                expected
            )

            self.assertEqual(
                encode_reference(
                    segment,
                    self.tokenizer.merges
                ),
                expected
            )

    def test_repeated_segments(self):

        for unit in [b"a", b"ab", b"abc", b" "]:

            for count in [2, 3, 31, 32, 33, 128, 1024]:

                segment = unit * count

                expected = (
                    self.tokenizer.encode_segment_reference(
                        segment
                    )
                )

                actual = encode_heap(
                    segment,
                    self.tokenizer.merges
                )

                self.assertEqual(expected, actual)

    def test_special_tokens(self):

        text = "Hello world"

        ids = self.tokenizer.encode(
            text,
            add_bos=True,
            add_eos=True
        )

        self.assertEqual(
            ids[0],
            self.tokenizer.special_tokens["<|bos|>"]
        )

        self.assertEqual(
            ids[-1],
            self.tokenizer.special_tokens["<|eos|>"]
        )

        self.assertEqual(
            self.tokenizer.decode(ids),
            text
        )

        self.assertEqual(
            self.tokenizer.decode(
                ids,
                skip_special=False
            ),
            "<|bos|>Hello world<|eos|>"
        )

    def test_literal_special_tokens(self):

        text = "<|bos|> <|eos|> <|pad|>"

        ids = self.tokenizer.encode(text)

        special_ids = set(
            self.tokenizer.special_tokens.values()
        )

        self.assertFalse(
            special_ids.intersection(ids)
        )

        self.assertEqual(
            self.tokenizer.decode(ids),
            text
        )

    def test_invalid_ids(self):

        for idx in [-1, 32000, 999999]:

            with self.assertRaises(ValueError):

                self.tokenizer.decode([idx])

    def test_invalid_id_types(self):

        for idx in ["1", 1.0, None, True]:

            with self.assertRaises(TypeError):

                self.tokenizer.decode([idx])

    def test_utf8_policies(self):

        with self.assertRaises(UnicodeDecodeError):

            self.tokenizer.decode(
                [255],
                errors="strict"
            )

        self.assertEqual(
            self.tokenizer.decode(
                [255],
                errors="replace"
            ),
            "\ufffd"
        )

        self.assertEqual(
            self.tokenizer.decode(
                [255],
                errors="ignore"
            ),
            ""
        )

        self.assertEqual(
            self.tokenizer.decode(
                [255],
                errors="backslashreplace"
            ),
            "\\xff"
        )

    def test_batch_encoding(self):

        expected = [
            self.tokenizer.encode(text)
            for text in self.text_cases
        ]

        self.assertEqual(
            self.tokenizer.encode_batch(self.text_cases),
            expected
        )

    def test_iter_encoding(self):

        expected = self.tokenizer.encode_batch(
            self.text_cases
        )

        actual = list(
            self.tokenizer.encode_iter(
                iter(self.text_cases)
            )
        )

        self.assertEqual(expected, actual)

    def test_cache(self):

        self.tokenizer.clear_cache()

        first = self.tokenizer.encode("Hello world")

        before = self.tokenizer.cache_info()

        second = self.tokenizer.encode("Hello world")

        after = self.tokenizer.cache_info()

        self.assertEqual(first, second)

        self.assertGreater(after.hits, before.hits)

    def test_determinism(self):

        for text in self.text_cases:

            self.tokenizer.clear_cache()

            first = self.tokenizer.encode(text)

            self.tokenizer.clear_cache()

            second = self.tokenizer.encode(text)

            self.assertEqual(first, second)

    def test_token_id_range(self):

        for text in self.text_cases:

            for idx in self.tokenizer.encode(text):

                self.assertTrue(
                    0 <= idx < self.tokenizer.vocab_size
                )


if __name__ == "__main__":

    unittest.main(verbosity=2)