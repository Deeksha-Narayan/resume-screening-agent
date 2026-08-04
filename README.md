# Resume Screening Agent

**Rooman AI Challenge — Junior AI Research Associate Selection Round**
Agent: **Resume Screening Agent** (Category 1 — HR & Recruitment, Intermediate)

An AI agent that takes a job description and a folder of resumes
(PDF/DOCX/TXT), scores every resume against the job description using an
explainable NLP-similarity + skill-matching method, and returns a ranked
shortlist with reasoning for each candidate.

> "My agent takes a job description + a folder of resumes and produces a
> ranked, scored shortlist of candidates with reasoning for each score."

---

## What it does

```
resumes (PDF/DOCX/TXT)  ──┐
                          ├─► parse → extract → score → rank → explain ─► CSV + JSON
job description (TXT)   ──┘
```

1. **Parses** resumes in PDF, DOCX, or TXT format.
2. **Extracts** structured fields: name, email, phone, skills, education
   level, years of experience.
3. **Scores** each resume against the JD using a weighted combination of
   TF-IDF text similarity, skill overlap, experience fit, and education
   fit (full method: [`docs/scoring_method.md`](docs/scoring_method.md)).
4. **Ranks** all candidates and generates a short reasoning explanation
   for each — using an LLM (Claude or GPT) if an API key is configured,
   or a deterministic template if not. **Either way, the agent runs
   end-to-end with zero API keys.**
5. **Outputs** `output/ranked_candidates.csv` and `.json`.

---

## Quickstart

```bash
# 1. Clone and enter the project
git clone <your-fork-url>
cd resume-screening-agent

# 2. (Recommended) create a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) configure an LLM API key for richer reasoning text
cp .env.example .env
# then edit .env and set ANTHROPIC_API_KEY or OPENAI_API_KEY
# — skip this step entirely and the agent still works fine.

# 5. Run it on the bundled sample data
python main.py
```

That's it — the agent runs against the sample JD and 12 sample resumes
already included in `data/`, prints a ranked summary to the console, and
writes full results to `output/`.

### Run it on your own data

```bash
python main.py --jd path/to/your_jd.txt --resumes path/to/your_resumes_folder --output output
```

Other useful flags:

```bash
python main.py --top 5        # show only the top 5 in the console summary
python main.py --no-llm       # force the template reasoning (skip LLM calls)
python main.py --help         # see all options
```

Resumes folder can contain any mix of `.pdf`, `.docx`, and `.txt` files.

---

## Sample output (bundled demo)

Running `python main.py` on the included sample JD
(`data/job_description.txt`, a "Python Backend Developer" role) against
the 12 sample resumes in `data/resumes/` (mix of PDF/DOCX/TXT) produces:

| Rank | Candidate      | Score  | Notes |
|-----:|----------------|:------:|-------|
| 1    | Vikram Singh   | 77.78  | Staff engineer, 8 yrs, all required + most preferred skills |
| 2    | Ananya Rao     | 69.64  | Senior, 5 yrs, missing Flask (has Django) |
| 3    | Rohan Gupta    | 67.84  | 3.5 yrs, Master's, missing Django (has Flask) |
| 4    | Karthik Das    | 64.18  | 3 yrs, solid core match |
| 5    | Fatima Khan    | 62.05  | 4 yrs, GCP instead of AWS |
| 6    | Suresh Nair    | 52.73  | Java-first background, some Python |
| 7    | Lakshmi Menon  | 48.68  | DevOps-focused, thin on app-level skills |
| 8    | Sneha Reddy    | 45.60  | PHP/Laravel stack, not Python |
| 9    | Neha Sharma    | 44.59  | Right skills, only 1 year experience |
| 10   | Priya Iyer     | 44.31  | Data scientist, not backend |
| 11   | Rahul Mehta    | 40.93  | Frontend developer |
| 12   | Arjun Verma    | 37.73  | Fresh graduate, internship only |

Full per-candidate detail (matched/missing skills, sub-scores, and
reasoning text) is in [`output/ranked_candidates.csv`](output/ranked_candidates.csv)
and [`output/ranked_candidates.json`](output/ranked_candidates.json) —
those files are committed as a sample run so you can inspect a real
result without running anything.

Console output looks like this:

```
#1  Vikram Singh                 score:  77.78/100   (resume_06_vikram_singh.pdf)
     skills:1.00  text_sim:0.26  experience:1.00  education:1.00
     reasoning: Matches 5/5 required skills (django, flask, python, rest api,
     sql). Bonus skills: aws, celery, ci/cd, docker, git, kubernetes,
     microservices, redis, testing. Meets the 3-year experience bar (8 yrs
     stated).
```

---

## Project structure

```
resume-screening-agent/
├── main.py                    # CLI entry point
├── agent/
│   ├── parser.py               # PDF / DOCX / TXT → clean text
│   ├── extractor.py             # text → structured profile (skills, education, experience)
│   ├── skills_taxonomy.py        # curated skill list + synonyms + education levels
│   ├── scorer.py                  # TF-IDF similarity + weighted scoring (the "NLP similarity method")
│   ├── llm.py                      # optional LLM reasoning layer (Claude / GPT / template fallback)
│   └── pipeline.py                 # orchestrates parse → extract → score → rank → save
├── data/
│   ├── job_description.txt          # sample JD (Python Backend Developer)
│   └── resumes/                      # 12 sample resumes (2 PDF, 2 DOCX, 8 TXT)
├── output/
│   ├── ranked_candidates.csv          # sample run output (committed)
│   └── ranked_candidates.json          # sample run output (committed)
├── docs/
│   └── scoring_method.md               # full scoring formula + tradeoffs
├── tests/
│   └── test_pipeline.py                 # pytest suite (unit + end-to-end smoke test)
├── requirements.txt
├── requirements-dev.txt
└── .env.example
```

---

## How the scoring works (short version)

```
final_score = 100 × ( 0.40 × skill_overlap
                     + 0.30 × TF-IDF text similarity
                     + 0.20 × experience fit
                     + 0.10 × education fit )
```

- **Skill overlap** — resume skills vs. JD required/preferred skills,
  matched through a synonym-aware taxonomy (e.g. "postgres" = "SQL").
- **Text similarity** — TF-IDF vectorization + cosine similarity between
  the whole resume and the whole JD. Chosen over embedding models because
  it needs no model download/GPU, is fully deterministic, and is easy for
  a reviewer to audit.
- **Experience fit** — candidate's stated years vs. the JD's minimum.
- **Education fit** — candidate's degree level vs. the JD's minimum.

Every number the agent reports is computed directly from extracted text —
**nothing is guessed by a language model.** The optional LLM step only
turns those numbers into a readable sentence; see
[`docs/scoring_method.md`](docs/scoring_method.md) for the full
methodology, worked examples, and honest limitations.

---

## Design choices & tradeoffs

- **TF-IDF over embeddings**: no model download, fully deterministic,
  reviewer-auditable. Tradeoff: purely lexical, so synonyms the taxonomy
  doesn't already know about won't be picked up by this component
  (skill-matching, which *is* synonym-aware, compensates for most of
  this — see `docs/scoring_method.md`).
- **Rule-based extraction over LLM extraction**: skills/education/years
  are pulled with regex + keyword matching against a curated taxonomy,
  not by asking an LLM to "read and extract." This makes every extracted
  fact traceable to literal text and removes hallucination risk from the
  numbers that drive ranking. The LLM is used only for the final
  natural-language reasoning, not for the scores.
- **No experience inferred from date ranges**: only explicit "N years of
  experience" statements are used. A wrong inferred number would be worse
  than an honest zero — documented as the top item to improve next.
- **Works with zero API keys**: since reviewers need to run this in
  minutes, the whole pipeline (parsing → scoring → ranking → CSV/JSON) has
  no external dependency. The LLM layer is a pure enhancement, not a
  requirement.
- **"Django or Flask"-style requirements aren't parsed as OR logic**: the
  extractor currently treats every skill named in the JD as its own
  required item, so a Flask-only candidate is marked "missing Django"
  even though the JD only wanted one or the other. Visible in the sample
  output; documented as the first thing to fix with more time.

More detail, including why each weight was chosen, is in
[`docs/scoring_method.md`](docs/scoring_method.md).

---

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Covers: JD required/preferred skill splitting, candidate field extraction,
relative ranking correctness (a strong candidate must outscore a weak
one), and an end-to-end smoke test against the bundled sample data
(verifies the pipeline runs, produces CSV/JSON, and ranks are gapless and
sorted).

---

## Limitations (see `docs/scoring_method.md` for the full list)

- Experience is only detected from explicit "N years" statements, not
  inferred from work-history date ranges.
- "X or Y" requirement phrasing in the JD isn't parsed as disjunctive —
  both are treated as separately required.
- The skills taxonomy is curated for backend/software roles; it would
  need extending to score non-technical JDs well.
- Name extraction is a heuristic (first non-empty, non-contact-info line)
  and can be wrong for unusually formatted resumes.

---

## Requirements

- Python 3.10+
- See `requirements.txt` for pinned packages (pdfplumber, python-docx,
  scikit-learn, pandas, numpy, python-dotenv, anthropic, openai)
- No API key required to run. Set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`
  in `.env` only if you want LLM-generated reasoning text.
