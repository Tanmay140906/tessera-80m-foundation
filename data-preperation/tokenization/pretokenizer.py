
import regex

PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

COMPILED_PATTERN = regex.compile(PATTERN)


def pretokenize(text):
    return COMPILED_PATTERN.findall(text)


def pretokenize_bytes(text):
    for match in COMPILED_PATTERN.finditer(text):
        yield match.group().encode("utf-8")


if __name__ == "__main__":

    samples = [
        "Hello world!",
        "Hello world!\n  print('Hello')",
        "  Multiple spaces  ",
        "123456789",
        "I'm learning BPE.",
        "నమస్కారం",
        "नमस्ते दुनिया",
        "你好世界",
        "Hello 🚀",
        "\t\n\r\n",
        "",
    ]

    for text in samples:
        segments = pretokenize(text)

        assert "".join(segments) == text

        assert b"".join(
            pretokenize_bytes(text)
        ) == text.encode("utf-8")

        print(repr(text), "->", segments)

    print("All pre-tokenization tests passed.")
