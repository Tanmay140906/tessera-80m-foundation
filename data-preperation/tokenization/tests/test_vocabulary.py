import copy
import json
import sys
import tempfile
import unittest

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from tokenizer import TesseraTokenizer

from artifact_validation import (
    validate_artifact,
    load_validated_artifact,
    ArtifactValidationError,
)

from config import VOCAB_SIZE, SPECIAL_TOKENS


ARTIFACT = ROOT / "artifacts" / "tokenizer.json"


class TestVocabulary(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.data = load_validated_artifact(ARTIFACT)
        cls.tokenizer = TesseraTokenizer.load(ARTIFACT)

    def test_artifact_validation(self):

        result = validate_artifact(self.data)

        self.assertEqual(result["status"], "PASS")

    def test_total_vocab_size(self):

        self.assertEqual(
            len(self.tokenizer.get_vocab()),
            VOCAB_SIZE
        )

    def test_base_bytes(self):

        for idx in range(256):

            self.assertEqual(
                self.tokenizer.vocab[idx],
                bytes([idx])
            )

    def test_learned_token_count(self):

        self.assertEqual(
            len(self.tokenizer.merges),
            VOCAB_SIZE - 256 - len(SPECIAL_TOKENS)
        )

    def test_contiguous_ids(self):

        self.assertEqual(
            set(self.tokenizer.get_vocab()),
            set(range(VOCAB_SIZE))
        )

    def test_unique_byte_sequences(self):

        values = list(self.tokenizer.vocab.values())

        self.assertEqual(
            len(values),
            len(set(values))
        )

    def test_inverse_mapping(self):

        for idx, value in self.tokenizer.vocab.items():

            self.assertEqual(
                self.tokenizer.byte_to_id[value],
                idx
            )

    def test_token_lookup(self):

        for idx, value in self.tokenizer.vocab.items():

            self.assertEqual(
                self.tokenizer.token_to_id(value),
                idx
            )

            self.assertEqual(
                self.tokenizer.id_to_bytes(idx),
                value
            )

    def test_special_tokens(self):

        for name, idx in SPECIAL_TOKENS.items():

            self.assertEqual(
                self.tokenizer.token_to_id(name),
                idx
            )

            self.assertEqual(
                self.tokenizer.id_to_token(idx),
                name
            )

    def test_special_id_collisions(self):

        ordinary_ids = set(self.tokenizer.vocab)

        special_ids = set(SPECIAL_TOKENS.values())

        self.assertFalse(
            ordinary_ids.intersection(special_ids)
        )

    def test_merge_reconstruction(self):

        for (left, right), idx in self.tokenizer.merges.items():

            expected = (
                self.tokenizer.vocab[left]
                + self.tokenizer.vocab[right]
            )

            self.assertEqual(
                self.tokenizer.vocab[idx],
                expected
            )

    def test_serialized_vocab(self):

        for idx, value in self.tokenizer.vocab.items():

            self.assertEqual(
                bytes.fromhex(self.data["vocab"][str(idx)]),
                value
            )

    def test_invalid_token_ids(self):

        for idx in (-1, VOCAB_SIZE, VOCAB_SIZE + 100):

            with self.assertRaises(ValueError):
                self.tokenizer.id_to_bytes(idx)

    def test_unknown_token(self):

        with self.assertRaises(KeyError):

            self.tokenizer.token_to_id(
                b"\x00" * 10000
            )

    def test_save_load_consistency(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "tokenizer.json"

            self.tokenizer.save(path)

            restored = TesseraTokenizer.load(path)

            self.assertEqual(
                self.tokenizer.vocab,
                restored.vocab
            )

            self.assertEqual(
                self.tokenizer.merges,
                restored.merges
            )

            self.assertEqual(
                self.tokenizer.special_tokens,
                restored.special_tokens
            )

            self.assertEqual(
                self.tokenizer.pattern,
                restored.pattern
            )

            self.assertEqual(
                self.tokenizer.byte_to_id,
                restored.byte_to_id
            )

            saved_data = json.loads(
                path.read_text(encoding="utf-8")
            )

            self.assertEqual(self.data, saved_data)

    # Corrupted artifact tests

    def assert_invalid(self, modify):

        corrupted = copy.deepcopy(self.data)

        modify(corrupted)

        with self.assertRaises(ArtifactValidationError):
            validate_artifact(corrupted)

    def test_invalid_version(self):

        self.assert_invalid(
            lambda d: d.update(version="invalid")
        )

    def test_invalid_vocab_size(self):

        self.assert_invalid(
            lambda d: d.update(vocab_size=100)
        )

    def test_invalid_parent_reference(self):

        self.assert_invalid(
            lambda d: d["merges"][0].__setitem__(0, 999999)
        )

    def test_duplicate_merge(self):

        def modify(d):
            d["merges"][1][:2] = d["merges"][0][:2]

        self.assert_invalid(modify)

    def test_non_contiguous_merge_id(self):

        self.assert_invalid(
            lambda d: d["merges"][0].__setitem__(2, 999)
        )

    def test_missing_vocab_entry(self):

        self.assert_invalid(
            lambda d: d["vocab"].pop("256")
        )

    def test_corrupted_vocab_bytes(self):

        self.assert_invalid(
            lambda d: d["vocab"].update({"256": "00"})
        )

    def test_invalid_hexadecimal(self):

        self.assert_invalid(
            lambda d: d["vocab"].update({"256": "zz"})
        )

    def test_special_token_collision(self):

        self.assert_invalid(
            lambda d: d["special_tokens"].update({
                "<|eos|>": 0
            })
        )

    def test_missing_required_field(self):

        self.assert_invalid(
            lambda d: d.pop("merges")
        )

    def test_pattern_mismatch(self):

        self.assert_invalid(
            lambda d: d.update(pattern=".*")
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)