"""
extractor.py

Turns raw resume / job-description text into structured fields:
    - name, email, phone (resume only)
    - skills (canonical set, via skills_taxonomy)
    - education level
    - years of experience

Everything here is rule-based (regex + keyword matching) on purpose: it is
fully deterministic, needs no API key, and every extracted field can be
traced back to the exact text that produced it. This keeps the *scoring*
stage (see scorer.py) honest -- no numbers are invented by a language model.

An optional LLM layer (see llm.py) is used later only to *narrate* the
already-computed numbers, never to produce the numbers themselves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agent.skills_taxonomy import find_education_level, find_skills_in_text

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3,4}[\s-]?\d{3,4}")

# "5 years of experience", "3+ years", "over 4 years"
YEARS_PATTERNS = [
    re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*years?\s+(?:of\s+)?experience", re.I),
    re.compile(r"experience\s*:?\s*(\d+(?:\.\d+)?)\s*\+?\s*years?", re.I),
    re.compile(r"(\d+(?:\.\d+)?)\s*\+\s*years?", re.I),
]




@dataclass
class CandidateProfile:
    source_file: str
    name: str
    email: str
    phone: str
    skills: set = field(default_factory=set)
    education: str | None = None
    experience_years: float = 0.0
    raw_text: str = ""


@dataclass
class JobRequirements:
    required_skills: set = field(default_factory=set)
    preferred_skills: set = field(default_factory=set)
    min_experience_years: float = 0.0
    min_education: str | None = None
    raw_text: str = ""


def _guess_name(text: str) -> str:
    """Best-effort: the candidate's name is almost always the first
    non-empty line of a resume and rarely contains '@' or digits."""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if "@" in line or any(ch.isdigit() for ch in line):
            continue
        if len(line.split()) <= 5:
            return line
        break
    return "Unknown Candidate"


def _extract_email(text: str) -> str:
    match = EMAIL_RE.search(text)
    return match.group(0) if match else ""


def _extract_phone(text: str) -> str:
    match = PHONE_RE.search(text)
    return match.group(0).strip() if match else ""


def _extract_years_of_experience(text: str) -> float:
    for pattern in YEARS_PATTERNS:
        match = pattern.search(text)
        if match:
            return float(match.group(1))

    # No explicit "N years of experience" statement found. We deliberately do
    # NOT try to sum arbitrary work-history date ranges here -- resume date
    # formatting is too inconsistent to do that reliably in a 24-hour build,
    # and a wrong computed number is worse than an honest zero. See
    # docs/scoring_method.md ("Known limitations") for details.
    return 0.0


def extract_candidate_profile(source_file: str, text: str) -> CandidateProfile:
    return CandidateProfile(
        source_file=source_file,
        name=_guess_name(text),
        email=_extract_email(text),
        phone=_extract_phone(text),
        skills=find_skills_in_text(text),
        education=find_education_level(text),
        experience_years=_extract_years_of_experience(text),
        raw_text=text,
    )


def extract_job_requirements(text: str) -> JobRequirements:
    """Splits the JD into a 'required' section and a 'preferred' section if
    such headings exist; otherwise treats every detected skill as required.
    """
    lower = text.lower()
    required_text, preferred_text = text, ""

    # look for a "preferred" / "nice to have" heading and split there
    split_markers = ["preferred", "nice to have", "good to have", "bonus"]
    split_idx = None
    for marker in split_markers:
        idx = lower.find(marker)
        if idx != -1 and (split_idx is None or idx < split_idx):
            split_idx = idx
    if split_idx is not None:
        required_text = text[:split_idx]
        preferred_text = text[split_idx:]

    required_skills = find_skills_in_text(required_text)
    preferred_skills = find_skills_in_text(preferred_text) - required_skills

    min_years = 0.0
    for pattern in YEARS_PATTERNS:
        match = pattern.search(text)
        if match:
            min_years = float(match.group(1))
            break

    return JobRequirements(
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        min_experience_years=min_years,
        min_education=find_education_level(text),
        raw_text=text,
    )
