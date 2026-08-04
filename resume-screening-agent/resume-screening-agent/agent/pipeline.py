"""
pipeline.py

Wires the whole agent together:

    resumes on disk --> parse --> extract --> score --> rank --> reason --> save

This is the "Input -> Think -> Act -> Output" loop described in the
challenge brief, implemented as a single reusable function so both the
CLI (main.py) and the test suite can call it.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from agent.extractor import extract_candidate_profile, extract_job_requirements
from agent.llm import generate_reasoning
from agent.parser import list_resume_files, parse_resume_file
from agent.scorer import score_all


def run_pipeline(
    jd_path: Path,
    resumes_dir: Path,
    output_dir: Path,
    use_llm: bool = True,
) -> list[dict]:
    jd_path = Path(jd_path)
    resumes_dir = Path(resumes_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    jd_text = jd_path.read_text(encoding="utf-8", errors="ignore")
    jd = extract_job_requirements(jd_text)

    resume_files = list_resume_files(resumes_dir)
    if not resume_files:
        raise FileNotFoundError(
            f"No .pdf/.docx/.txt resumes found in {resumes_dir}"
        )

    candidates = []
    for path in resume_files:
        text = parse_resume_file(path)
        profile = extract_candidate_profile(path.name, text)
        candidates.append(profile)

    scores = score_all(candidates, jd)

    ranked = sorted(
        zip(candidates, scores), key=lambda pair: pair[1].final_score, reverse=True
    )

    results = []
    for rank, (candidate, score) in enumerate(ranked, start=1):
        reasoning = generate_reasoning(candidate, jd, score, use_llm=use_llm)
        results.append(
            {
                "rank": rank,
                "name": candidate.name,
                "source_file": candidate.source_file,
                "email": candidate.email,
                "phone": candidate.phone,
                "final_score": score.final_score,
                "text_similarity": score.text_similarity,
                "skill_score": score.skill_score,
                "experience_score": score.experience_score,
                "education_score": score.education_score,
                "matched_required_skills": sorted(score.matched_required),
                "missing_required_skills": sorted(score.missing_required),
                "matched_preferred_skills": sorted(score.matched_preferred),
                "candidate_experience_years": candidate.experience_years,
                "candidate_education": candidate.education,
                "reasoning": reasoning,
            }
        )

    _write_outputs(results, jd, output_dir)
    return results


def _write_outputs(results: list[dict], jd, output_dir: Path) -> None:
    json_path = output_dir / "ranked_candidates.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "job_requirements": {
                    "required_skills": sorted(jd.required_skills),
                    "preferred_skills": sorted(jd.preferred_skills),
                    "min_experience_years": jd.min_experience_years,
                    "min_education": jd.min_education,
                },
                "candidates": results,
            },
            f,
            indent=2,
        )

    csv_path = output_dir / "ranked_candidates.csv"
    fieldnames = [
        "rank",
        "name",
        "source_file",
        "email",
        "phone",
        "final_score",
        "text_similarity",
        "skill_score",
        "experience_score",
        "education_score",
        "matched_required_skills",
        "missing_required_skills",
        "matched_preferred_skills",
        "candidate_experience_years",
        "candidate_education",
        "reasoning",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            row_copy = dict(row)
            for key in (
                "matched_required_skills",
                "missing_required_skills",
                "matched_preferred_skills",
            ):
                row_copy[key] = "; ".join(row_copy[key])
            writer.writerow(row_copy)
