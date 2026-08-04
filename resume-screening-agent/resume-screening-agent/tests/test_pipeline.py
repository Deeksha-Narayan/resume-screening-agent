"""
Basic tests covering the extraction and scoring logic (the parts that don't
need real files or API keys), plus one end-to-end smoke test against the
bundled sample data.

Run with:  pytest -q
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.extractor import extract_candidate_profile, extract_job_requirements
from agent.scorer import score_all
from agent.pipeline import run_pipeline

SAMPLE_JD = """
Required Skills:
- Python
- Django
- SQL

Preferred:
- AWS
- Docker
"""

STRONG_RESUME = """
Jane Doe
jane@example.com | 555-123-4567

5 years of experience in backend development.
Skills: Python, Django, SQL, AWS, Docker
Bachelor of Technology in Computer Science
"""

WEAK_RESUME = """
John Smith
john@example.com

I have 1 years of experience.
Skills: PHP, Laravel
High school diploma
"""


def test_extract_job_requirements_splits_required_and_preferred():
    jd = extract_job_requirements(SAMPLE_JD)
    assert "python" in jd.required_skills
    assert "django" in jd.required_skills
    assert "sql" in jd.required_skills
    assert "aws" in jd.preferred_skills
    assert "docker" in jd.preferred_skills
    # required skills should not double-count as preferred
    assert jd.required_skills.isdisjoint(jd.preferred_skills)


def test_extract_candidate_profile_finds_core_fields():
    profile = extract_candidate_profile("jane.txt", STRONG_RESUME)
    assert profile.email == "jane@example.com"
    assert profile.experience_years == 5.0
    assert "python" in profile.skills
    assert profile.education == "bachelor"


def test_strong_candidate_outranks_weak_candidate():
    jd = extract_job_requirements(SAMPLE_JD)
    strong = extract_candidate_profile("strong.txt", STRONG_RESUME)
    weak = extract_candidate_profile("weak.txt", WEAK_RESUME)

    scores = score_all([strong, weak], jd)
    strong_score, weak_score = scores[0], scores[1]

    assert strong_score.final_score > weak_score.final_score
    assert strong_score.final_score > 70
    assert weak_score.final_score < 40


def test_end_to_end_pipeline_on_bundled_sample_data(tmp_path):
    """Smoke test: runs the real pipeline against the sample JD + 12 sample
    resumes shipped in data/, using template reasoning (no API key needed)."""
    repo_root = Path(__file__).resolve().parents[1]
    results = run_pipeline(
        jd_path=repo_root / "data" / "job_description.txt",
        resumes_dir=repo_root / "data" / "resumes",
        output_dir=tmp_path,
        use_llm=False,
    )

    assert len(results) >= 10
    # ranked in descending order of final_score
    scores = [r["final_score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    # ranks are 1..N with no gaps
    assert [r["rank"] for r in results] == list(range(1, len(results) + 1))

    assert (tmp_path / "ranked_candidates.csv").exists()
    assert (tmp_path / "ranked_candidates.json").exists()
