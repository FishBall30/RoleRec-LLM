"""Build and validate deterministic split manifests; no model evaluation."""
from _pipeline import main

if __name__ == "__main__":
    raise SystemExit(main(with_evaluation=False))
