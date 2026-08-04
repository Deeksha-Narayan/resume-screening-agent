# Scoring Method

This document explains exactly how `final_score` (0-100) is computed for
every candidate, so a reviewer can audit the logic without reading code.

## Overview

```
final_score = 100 * ( 0.40 * skill_score
                     + 0.30 * text_similarity
                     + 0.20 * experience_score
                     + 0.10 * education_score )
```

Each sub-score is a float in `[0, 1]`. Weights live in `agent/scorer.py` as
named constants so they're easy to find, change, and justify.

| Component        | Weight | What it measures |
|-------------------|:------:|-------------------|
| Skill overlap      | 40%   | Does the candidate have the JD's required/preferred skills? |
| Text similarity     | 30%   | How close is the overall resume text to the JD text (TF-IDF cosine)? |
| Experience fit       | 20%   | Does stated experience meet the JD's minimum? |
| Education fit          | 10%   | Does the candidate's degree meet the JD's minimum? |

We weighted **skills highest** because for a technical role, "do they know
the tools we need" is the most direct signal of fit, and it's the hardest
to fake by accident (unlike text similarity, which can be inflated by a
resume that simply reuses a lot of the JD's wording).

## 1. Skill overlap (40%)

Skills are matched using a curated taxonomy (`agent/skills_taxonomy.py`) of
~28 common backend/software skills, each with a list of synonyms/surface
forms (e.g. `"postgresql"`, `"postgres"` both map to the canonical skill
`sql`). A skill is only "detected" if one of its surface forms appears
literally in the text — this is deliberately simple and fully
explainable; nothing is inferred or guessed.

The JD is split into a **required** section and a **preferred** section by
looking for headings like "Preferred" / "Nice to have" / "Bonus". If no
such heading exists, every skill found in the JD is treated as required.

```
required_coverage  = |candidate_skills ∩ required_skills| / |required_skills|
preferred_coverage = |candidate_skills ∩ preferred_skills| / |preferred_skills|
skill_score = 0.70 * required_coverage + 0.30 * preferred_coverage
```

## 2. Text similarity (30%)

We vectorize the JD and all resumes with **TF-IDF** (scikit-learn's
`TfidfVectorizer`, English stop words removed, top 5000 terms) and compute
**cosine similarity** between each resume vector and the JD vector.

We chose TF-IDF + cosine similarity over a sentence-embedding model
(e.g. `sentence-transformers`) because:
- It needs **no model download** and **no GPU**, so the project installs
  and runs in seconds anywhere, with zero flakiness.
- It's fully deterministic and interpretable — the same input always
  produces the same score, and a reviewer can inspect *which terms*
  drive the similarity.
- For short, keyword-dense documents like resumes and JDs, lexical
  overlap is already a strong signal; the marginal gain from semantic
  embeddings is smaller than it is for long-form prose.

**Tradeoff:** TF-IDF is purely lexical, so a resume that says "used
PostgreSQL extensively" won't get credit for "SQL databases" unless that
exact wording overlaps. This is why text similarity is only 30% of the
score, not the whole thing — skill overlap (which uses the synonym-aware
taxonomy) picks up most of what TF-IDF misses.

## 3. Experience fit (20%)

The candidate's years of experience is extracted from explicit statements
like *"5 years of experience"* or *"3+ years"* (see `agent/extractor.py`).

```
if JD has no minimum:              experience_score = 1.0
elif candidate_years >= JD_min:    experience_score = 1.0
else:                              experience_score = candidate_years / JD_min
```

**Known limitation:** we deliberately do **not** try to sum arbitrary
work-history date ranges (e.g. inferring experience from "2019 - 2023" +
"2017 - 2019" entries). Resume date formatting is too inconsistent to do
that reliably in a short build, and a wrong *computed* number is worse
than an honest zero — so a resume with no explicit "N years" statement
scores 0 on this component even if a human reader could infer experience
from the dates. This is the single biggest accuracy limitation of the
current build (see "What I'd improve" below).

## 4. Education fit (10%)

Degree level is detected via keyword matching against a small ranked list
(`high_school < diploma < bachelor < master < phd`). If the candidate's
detected level meets or exceeds the JD's requirement, they get full
credit; otherwise partial credit proportional to the rank gap.

## Why skill weighting can look "unforgiving"

The sample JD lists *"REST APIs using Django or Flask"* as a single
requirement, but the extractor treats `django` and `flask` as two
separate detected skills, so a candidate who only knows one of them shows
up as "missing" the other. This is a known simplification — the extractor
doesn't parse "X or Y" logic in requirement phrasing — and it's visible
in the sample output (e.g. a Flask-only candidate is marked "missing:
django"). We chose not to build an OR-aware requirement parser given the
time budget; it would meaningfully improve accuracy and is the first
thing listed below.

## The LLM's role (and why it doesn't touch the numbers)

`agent/llm.py` optionally calls Claude or GPT to turn the already-computed
scores into a fluent sentence or two of reasoning. The prompt explicitly
instructs the model to only use the facts it's given and not invent
numbers. If no API key is configured, a deterministic template
(`_template_reasoning`) produces equivalent (if less fluent) reasoning
with zero risk of hallucination. Scores themselves are never touched by
the LLM — only the human-readable explanation is.

## What I'd improve with more time

1. **"X or Y" requirement parsing** — detect disjunctive requirements in
   the JD (e.g. "Django or Flask") so satisfying either counts as full
   credit, instead of penalizing candidates for missing the other.
2. **Date-range experience inference** — parse work-history date ranges
   as a fallback when no explicit "N years" statement exists.
3. **Section-aware parsing** — currently skills/education are detected
   anywhere in the resume text; a "Skills" section vs. a "Projects I've
   heard of" section aren't distinguished, which could inflate matches
   for resumes that name-drop technologies they haven't used
   professionally.
4. **Synonym coverage** — the taxonomy covers common backend/software
   skills well but would need extending for other role families (e.g.
   marketing, design) before reusing this scorer for non-technical JDs.
5. **Configurable weights via CLI/JSON** — weights are currently
   constants in `scorer.py`; exposing them as a config file would let a
   recruiter tune "skills vs. experience" emphasis per role without
   touching code.
