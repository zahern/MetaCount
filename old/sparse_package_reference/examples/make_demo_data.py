"""Write the Example 16-3 data next to the showcase scripts."""

from pathlib import Path

from metacountregressor import load_example16_3_model_data


def main() -> None:
    out = Path(__file__).resolve().parent / "_demo_data.csv"
    load_example16_3_model_data().to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

