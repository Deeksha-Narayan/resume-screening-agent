"""
scorer.py

Computes an explainable relevance score for each resume against a job
description.

Method (see docs/scoring_method.md for the full writeup):

  1. TEXT SIMILARITY (NLP similarity, 30%)
     TF-IDF vectorization of the JD and every resume, then cosine
     similarity between each resume vector and the JD vector. This is a
     classic, well-understood information-retrieval technique -- it needs
     no model download, no API key, and is fully deterministic, which
     matters for a reproducible submission.

  2. SKILL OVERLAP (40%)
     Required-skill coverage counts more than preferred-skill coverage.
     Skills are taken from the shared taxonomy in skills_taxonomy.py, so
     "django" in a resume and "Django" in the JD are recognized as the
     same skill.

  3. EXPERIENCE FIT (20%)
     Candidate's stated years of experience vs. the JD's minimum.

  4. EDUCATION FIT (10%)
     Candidate's highest detected degree vs. the JD's minimum requirement.

All four sub-scores are 0-1 floats; the final score is their weighted sum,
scaled to 0-100. Weights are constants below so they're easy to tune and
easy for a reviewer to audit.
"""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from agent.extractor import CandidateProfile, JobRequirements
from agent.skills_taxonomy import EDUCATION_RANK

WEIGHT_SKILLS = 0.40
WEIGHT_TEXT_SIMILARITY = 0.30
WEIGHT_EXPERIENCE = 0.20
WEIGHT_EDUCATION = 0.10

REQUIRED_SKILL_WEIGHT = 0.70
PREFERRED_SKILL_WEIGHT = 0.30


@dataclass
class ScoreBreakdown:
    text_similarity: float
    skill_score: float
    experience_score: float
    education_score: float
    final_score: float  # 0-100
    matched_required: set
    missing_required: set
    matched_preferred: set


def compute_text_similarities(jd_text: str, resume_texts: list[str]) -> list[float]:
    """TF-IDF + cosine similarity between the JD and each resume.
    Returns a list of floats in [0, 1], same order as resume_texts."""
    if not resume_texts:
        return []

    corpus = [jd_text] + resume_texts
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(corpus)

    jd_vector = tfidf_matrix[0:1]
    resume_vectors = tfidf_matrix[1:]

    similarities = cosine_similarity(jd_vector, resume_vectors)[0]
    return [float(s) for s in similarities]


def _skill_score(candidate: CandidateProfile, jd: JobRequirements) -> tuple:
    matched_required = candidate.skills & jd.required_skills
    missing_required = jd.required_skills - candidate.skills
    matched_preferred = candidate.skills & jd.preferred_skills

    required_coverage = (
        len(matched_required) / len(jd.required_skills) if jd.required_skills else 1.0
    )
    preferred_coverage = (
        len(matched_preferred) / len(jd.preferred_skills) if jd.preferred_skills else 0.0
    )

    if jd.preferred_skills:
        score = (
            required_coverage * REQUIRED_SKILL_WEIGHT
            + preferred_coverage * PREFERRED_SKILL_WEIGHT
        )
    else:
        score = required_coverage

    return score, matched_required, missing_required, matched_preferred


def _experience_score(candidate: CandidateProfile, jd: JobRequirements) -> float:
    if jd.min_experience_years <= 0:
        return 1.0
    if candidate.experience_years >= jd.min_experience_years:
        return 1.0
    # linear partial credit below the bar, floor at 0
    return max(0.0, candidate.experience_years / jd.min_experience_years)


def _education_score(candidate: CandidateProfile, jd: JobRequirements) -> float:
    if not jd.min_education:
        return 1.0
    if not candidate.education:
        return 0.0
    required_rank = EDUCATION_RANK.get(jd.min_education, 0)
    candidate_rank = EDUCATION_RANK.get(candidate.education, 0)
    return 1.0 if candidate_rank >= required_rank else candidate_rank / required_rank


def score_candidate(
    candidate: CandidateProfile,
    jd: JobRequirements,
    text_similarity: float,
) -> ScoreBreakdown:
    skill_score, matched_required, missing_required, matched_preferred = _skill_score(
        candidate, jd
    )
    experience_score = _experience_score(candidate, jd)
    education_score = _education_score(candidate, jd)

    final_score = (
        skill_score * WEIGHT_SKILLS
        + text_similarity * WEIGHT_TEXT_SIMILARITY
        + experience_score * WEIGHT_EXPERIENCE
        + education_score * WEIGHT_EDUCATION
    ) * 100

    return ScoreBreakdown(
        text_similarity=round(text_similarity, 4),
        skill_score=round(skill_score, 4),
        experience_score=round(experience_score, 4),
        education_score=round(education_score, 4),
        final_score=round(final_score, 2),
        matched_required=matched_required,
        missing_required=missing_required,
        matched_preferred=matched_preferred,
    )


def score_all(
    candidates: list[CandidateProfile], jd: JobRequirements
) -> list[ScoreBreakdown]:
    resume_texts = [c.raw_text for c in candidates]
    similarities = compute_text_similarities(jd.raw_text, resume_texts)
    return [
        score_candidate(candidate, jd, sim)
        for candidate, sim in zip(candidates, similarities)
    ]
