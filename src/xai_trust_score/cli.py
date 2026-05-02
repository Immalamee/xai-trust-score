from __future__ import annotations

import argparse
import os

from .io import load_summary, save_trust_score_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute trust-score ranking for XAI explainers.")
    parser.add_argument("--summary", required=True, help="Path to summary_by_method JSON.")
    parser.add_argument("--output-dir", required=True, help="Directory for trust-score outputs.")
    parser.add_argument("--previous-summary", default=None, help="Optional previous summary for drift penalty.")
    parser.add_argument("--run-id", default=None, help="Optional run identifier.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    summary = load_summary(args.summary)
    previous = load_summary(args.previous_summary) if args.previous_summary else None

    _, ranking, winner = save_trust_score_outputs(
        summary_by_method=summary,
        output_dir=args.output_dir,
        previous_summary_by_method=previous,
        run_id=args.run_id,
    )

    print("=== XAI TRUST SCORE DONE ===")
    print(f"output_dir: {os.path.abspath(args.output_dir)}")
    print(f"winner_method: {winner.get('winner_method')}")
    print(f"winner_trust_score: {winner.get('winner_trust_score')}")
    print("ranking:")
    for item in ranking:
        print(f"  {item['method']}: {item['trust_score']}")


if __name__ == "__main__":
    main()
