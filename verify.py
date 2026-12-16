"""Check regenerated results against versioned files; allow CRLF checkouts."""
from pathlib import Path


def main():
    checked = 0
    for original, new in [("results", "rerun"), ("aligned", "rerun_aligned")]:
        for name in ["scores.csv"] + [f"trace_{i}.json" for i in range(10)]:
            expected = (Path(original)/name).read_text(encoding="utf8")
            actual = (Path(new)/name).read_text(encoding="utf8")
            if actual != expected:
                raise SystemExit(f"Mismatch: {new}/{name}")
            checked += 1
    print(f"Verified {checked} files.")


if __name__ == "__main__":
    main()
