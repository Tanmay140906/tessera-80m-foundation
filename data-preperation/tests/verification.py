
import os

files = [
    "cosmopedia_v2.txt",
    "fineweb_edu.txt",
    "project_gutenberg.txt",
    "python_edu.txt",
    "wikipedia_en.txt"
]

PREVIEW_LENGTH = 500

for filename in files:

    path = os.path.join("data", filename)

    print("\n" + "=" * 80)
    print(f"FILE: {filename}")
    print("=" * 80)

    if not os.path.exists(path):
        print("File exists: False")
        continue

    size = os.path.getsize(path)

    print("File exists: True")
    print(f"File size: {size / 1e9:.4f} GB")
    print(f"File size: {size / 1e6:.2f} MB")

    with open(path, "r", encoding="utf-8") as f:
        print(f"\nFirst {PREVIEW_LENGTH} characters:")
        print(f.read(PREVIEW_LENGTH))

print("\nFinished inspecting all corpus files.")
