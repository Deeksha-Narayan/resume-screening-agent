"""
llm.py

Optional language-model layer used ONLY to turn already-computed scores
into a readable sentence or two of reasoning. It never invents the scores
themselves -- see scorer.py for that -- which keeps the agent's numbers
trustworthy even though the narration is generated text.

Provider selection is automatic based on which API key is present in the
environment:
    ANTHROPIC_API_KEY  -> uses Claude (claude-sonnet-4-6)
    OPENAI_API_KEY     -> uses OpenAI (gpt-4o-mini)
    neither            -> falls back to a deterministic template, so the
                          agent is fully runnable with zero API keys.
"""

from __future__ import annotations

import os

from agent.extractor import CandidateProfile, JobRequirements
from agent.scorer import ScoreBreakdown


def _template_reasoning(
    candidate: CandidateProfile, jd: JobRequirements, score: ScoreBreakdown
) -> str:
    """Deterministic, no-API fallback. Still genuinely useful -- just less
    fluent than an LLM narration."""
    bits = []

    if score.matched_required:
        bits.append(
            f"Matches {len(score.matched_required)}/{len(jd.required_skills)} "
            f"required skills ({', '.join(sorted(score.matched_required))})."
        )
    else:
        bits.append("Matches none of the required skills detected in the JD.")

    if score.missing_required:
        bits.append(f"Missing: {', '.join(sorted(score.missing_required))}.")

    if score.matched_preferred:
        bits.append(f"Bonus skills: {', '.join(sorted(score.matched_preferred))}.")

    if jd.min_experience_years > 0:
        if candidate.experience_years >= jd.min_experience_years:
            bits.append(
                f"Meets the {jd.min_experience_years:g}-year experience bar "
                f"({candidate.experience_years:g} yrs stated)."
            )
        elif candidate.experience_years > 0:
            bits.append(
                f"Below the {jd.min_experience_years:g}-year experience bar "
                f"({candidate.experience_years:g} yrs stated)."
            )
        else:
            bits.append("No explicit years-of-experience statement found in the resume.")

    return " ".join(bits)


def _try_anthropic(prompt: str) -> str | None:
    try:
        import anthropic
    except ImportError:
        return None

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None

    try:
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(
            block.text for block in response.content if block.type == "text"
        ).strip()
    except Exception:
        return None


def _try_openai(prompt: str) -> str | None:
    try:
        import openai
    except ImportError:
        return None

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None

    try:
        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return None


def _build_prompt(
    candidate: CandidateProfile, jd: JobRequirements, score: ScoreBreakdown
) -> str:
    return f"""You are helping a recruiter understand a resume-screening score.
Write a concise, factual 2-3 sentence explanation of why this candidate got
this score. Only use the facts given below -- do not invent skills,
experience, or numbers that are not listed.

Candidate: {candidate.name}
Final score: {score.final_score}/100
Required skills matched: {sorted(score.matched_required) or 'none'}
Required skills missing: {sorted(score.missing_required) or 'none'}
Preferred/bonus skills matched: {sorted(score.matched_preferred) or 'none'}
Candidate stated experience: {candidate.experience_years:g} years
JD minimum experience: {jd.min_experience_years:g} years
Candidate education level detected: {candidate.education or 'not detected'}
JD minimum education: {jd.min_education or 'not specified'}
"""


def generate_reasoning(
    candidate: CandidateProfile,
    jd: JobRequirements,
    score: ScoreBreakdown,
    use_llm: bool = True,
) -> str:
    """Returns a human-readable reasoning string for one candidate.
    Tries Anthropic, then OpenAI, then falls back to a template -- so this
    always returns something useful even with no API key configured."""
    if use_llm:
        prompt = _build_prompt(candidate, jd, score)
        result = _try_anthropic(prompt)
        if result:
            return result
        result = _try_openai(prompt)
        if result:
            return result

    return _template_reasoning(candidate, jd, score)
