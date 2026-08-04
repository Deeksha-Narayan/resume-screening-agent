#!/usr/bin/env python3
"""
main.py -- CLI entry point for the Resume Screening Agent.

Usage:
    python main.py --jd data/job_description.txt --resumes data/resumes --output output

Run `python main.py --help` for all options.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from agent.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rank resumes against a job description."
    )
    parser.add_argument(
        "--jd", type=Path, default=Path("data/job_description.txt"),
        help="Path to the job description text file.",
    )
    parser.add_argument(
        "--resumes", type=Path, default=Path("data/resumes"),
        help="Directory containing resumes (.pdf, .docx, .txt).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("output"),
        help="Directory to write ranked_candidates.csv/.json into.",
    )
    parser.add_argument(
        "--top", type=int, default=10,
        help="How many top candidates to print to the console.",
    )
    parser.add_argument(
        "--no-llm", action="store_true",
        help="Skip LLM calls entirely and use template-based reasoning "
             "(useful if no API key is configured, or to save API cost).",
    )
    return parser.parse_args()


def print_summary(results: list[dict], top_n: int) -> None:
    print(f"\n{'='*90}\nRESUME SCREENING RESULTS  (showing top {min(top_n, len(results))} "
          f"of {len(results)})\n{'='*90}")
    for row in results[:top_n]:
        print(
            f"\n#{row['rank']:>2}  {row['name']:<28} score: {row['final_score']:>6.2f}/100"
            f"   ({row['source_file']})"
        )
        print(
            f"      skills:{row['skill_score']:.2f}  text_sim:{row['text_similarity']:.2f}  "
            f"experience:{row['experience_score']:.2f}  education:{row['education_score']:.2f}"
        )
        print(f"      reasoning: {row['reasoning']}")
    print(f"\n{'='*90}")


def main() -> int:
    load_dotenv()  # picks up ANTHROPIC_API_KEY / OPENAI_API_KEY from a local .env if present
    args = parse_args()

    if not args.jd.exists():
        print(f"Job description file not found: {args.jd}", file=sys.stderr)
        return 1
    if not args.resumes.exists():
        print(f"Resumes directory not found: {args.resumes}", file=sys.stderr)
        return 1

    try:
        results = run_pipeline(
            jd_path=args.jd,
            resumes_dir=args.resumes,
            output_dir=args.output,
            use_llm=not args.no_llm,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_summary(results, args.top)
    print(f"Full results written to:\n  {args.output / 'ranked_candidates.csv'}\n"
          f"  {args.output / 'ranked_candidates.json'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
