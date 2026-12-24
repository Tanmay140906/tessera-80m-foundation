
import unittest
import tempfile
import json

from pathlib import Path
from clean import run


class Test(unittest.TestCase):

    def test_global_and_code(self):

        with tempfile.TemporaryDirectory() as t:

            p = Path(t)

            a = p / "a.txt"
            b = p / "b.txt"

            # Python code containing tabs and CRLF.
            code = b"def f():\r\n\treturn 1\r\n"

            # First dataset.
            a.write_bytes(
                code + b"END\n"
            )

            # Second dataset contains duplicate
            # code and a corrupted document.
            b.write_bytes(
                code + b"END\n\x00\nEND\n"
            )

            config = {
                "sources": [
                    {
                        "path": str(x),
                        "kind": "code",
                        "mode": "delimiter",
                        "delimiter": "END"
                    }
                    for x in (a, b)
                ]
            }

            run(config, p / "out")

            # Load accepted documents.
            rows = [
                json.loads(x)

                for x in (
                    p / "out/train.jsonl"
                ).read_text().splitlines()
            ]

            # Only one document should remain.
            self.assertEqual(
                len(rows),
                1
            )

            # Code must remain byte-for-byte identical.
            self.assertEqual(
                rows[0]["text"].encode(),
                code
            )

            report = json.loads(
                (p / "out/report.json").read_text()
            )

            # Verify exact duplicate removal.
            self.assertEqual(
                report["totals"]["exact_duplicate"],
                1
            )

            # Verify corrupted document rejection.
            self.assertEqual(
                report["totals"]["null_byte"],
                1
            )


if __name__ == "__main__":
    unittest.main()
