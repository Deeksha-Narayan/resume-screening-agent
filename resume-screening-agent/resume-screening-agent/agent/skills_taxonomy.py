"""
skills_taxonomy.py

A small, hand-curated taxonomy of tech-role skills plus a synonym map.
This keeps skill extraction deterministic and explainable (no hallucination):
we only ever "detect" a skill if a known keyword/synonym literally appears
in the text.

This is intentionally simple. For a 24-hour build, a curated keyword list
that covers common backend/software-role skills is more reliable than trying
to train or fine-tune anything, and it's fully transparent to reviewers.
"""

# canonical_skill -> list of surface forms that should match it in raw text
SKILL_SYNONYMS = {
    "python": ["python", "python3", "py"],
    "django": ["django", "django rest framework", "drf"],
    "flask": ["flask"],
    "fastapi": ["fastapi", "fast api"],
    "rest api": ["rest api", "restful api", "rest apis", "restful apis", "api design"],
    "sql": ["sql", "postgresql", "postgres", "mysql", "sqlite", "mssql", "t-sql"],
    "nosql": ["nosql", "mongodb", "mongo", "dynamodb", "cassandra"],
    "git": ["git", "github", "gitlab", "version control"],
    "docker": ["docker", "containerization", "containerisation"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services", "ec2", "s3", "lambda"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "azure": ["azure", "microsoft azure"],
    "ci/cd": ["ci/cd", "ci-cd", "continuous integration", "continuous deployment",
              "jenkins", "github actions", "gitlab ci"],
    "redis": ["redis", "caching", "cache layer"],
    "celery": ["celery", "task queue", "message queue", "rabbitmq", "kafka"],
    "microservices": ["microservices", "microservice architecture", "service-oriented"],
    "testing": ["unit testing", "pytest", "unittest", "test driven", "tdd"],
    "linux": ["linux", "unix", "bash", "shell scripting"],
    "javascript": ["javascript", "js", "node.js", "nodejs", "node"],
    "react": ["react", "reactjs", "react.js"],
    "java": ["java", "spring boot", "spring framework"],
    "php": ["php", "laravel", "symfony"],
    "machine learning": ["machine learning", "ml", "scikit-learn", "tensorflow", "pytorch"],
    "data analysis": ["pandas", "numpy", "data analysis", "data wrangling"],
    "terraform": ["terraform", "infrastructure as code", "iac"],
    "graphql": ["graphql"],
    "agile": ["agile", "scrum", "kanban"],
}

# canonical order used when nothing else is specified
ALL_SKILLS = list(SKILL_SYNONYMS.keys())

# Degree levels, ranked low -> high, with common surface forms.
EDUCATION_LEVELS = [
    ("phd", ["phd", "ph.d", "doctorate", "doctoral"]),
    ("master", ["master", "m.tech", "mtech", "m.sc", "msc", "mca", "mba", "m.e", "me "]),
    ("bachelor", ["bachelor", "b.tech", "btech", "b.sc", "bsc", "bca", "b.e", "be ",
                  "undergraduate degree"]),
    ("diploma", ["diploma", "associate degree"]),
    ("high_school", ["high school", "secondary school", "12th"]),
]

EDUCATION_RANK = {"high_school": 1, "diploma": 2, "bachelor": 3, "master": 4, "phd": 5}


def normalize(text: str) -> str:
    return text.lower()


def find_skills_in_text(text: str) -> set:
    """Return the set of canonical skills whose surface forms appear in text."""
    norm = normalize(text)
    found = set()
    for canonical, surface_forms in SKILL_SYNONYMS.items():
        for form in surface_forms:
            if form in norm:
                found.add(canonical)
                break
    return found


def find_education_level(text: str) -> str | None:
    """Return the highest education level whose keyword appears in text, or None."""
    norm = normalize(text)
    best = None
    best_rank = 0
    for level, forms in EDUCATION_LEVELS:
        for form in forms:
            if form in norm:
                rank = EDUCATION_RANK[level]
                if rank > best_rank:
                    best_rank = rank
                    best = level
                break
    return best
