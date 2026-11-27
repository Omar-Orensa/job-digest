"""Clean the model's missing-skill lists in code (applied to cached and new assessments alike), and check the
matched list against the CV (in_cv, used by llm.Scorer on new assessments).

The model sometimes lists as missing a skill the CV has ("C" for a CV with C), or the same skill in both
lists under two names ("Go" required, "Golang" preferred). Names are compared after lowercasing, through a
small alias map. Only skill names are ever logged, never CV text.
"""
from __future__ import annotations

import re

from jobdigest.models import Assessment

_ALIAS_GROUPS = [
    ("go", "golang"),
    ("c", "c language", "ansi c"),
    ("c++", "cpp"),
    ("c#", "csharp", "c sharp"),
    ("kubernetes", "k8s"),
    ("postgresql", "postgres", "psql"),
    ("javascript", "js"),
    ("typescript", "ts"),
    ("node.js", "nodejs", "node"),
    ("mongodb", "mongo"),
    ("python", "python3", "python 3"),
    ("machine learning", "ml"),
    ("deep learning", "dl"),
    ("natural language processing", "nlp"),
    ("large language models", "llms", "llm"),
    ("scikit-learn", "sklearn", "scikit learn"),
    ("aws", "amazon web services"),
    ("gcp", "google cloud", "google cloud platform"),
    ("ci/cd", "cicd", "ci cd"),
    ("rest", "rest api", "rest apis", "restful", "restful apis"),
    ("react", "react.js", "reactjs"),
    ("graphql", "graphql api", "graphql apis"),
    ("fastapi", "fast api"),
]
ALIASES: dict[str, frozenset[str]] = {name: frozenset(group) for group in _ALIAS_GROUPS for name in group}
# Names that are also ordinary words ("go beyond", "the rest of") only count in the CV in their usual case.
_CASED = {"go": "Go", "c": "C", "rest": "REST", "node": "Node", "react": "React", "ts": "TS", "js": "JS",
          "ml": "ML", "dl": "DL", "llm": "LLM", "llms": "LLMs", "mongo": "Mongo"}


def _norm(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().strip(".,;:").lower())


def names(skill: str) -> frozenset[str]:
    """The skill's normalized name plus its aliases."""
    n = _norm(skill)
    return ALIASES.get(n, frozenset({n}))


def _term(text: str) -> str:
    return rf"(?<![\w+#]){re.escape(text)}(?![\w+#])"


def in_cv(skill: str, cv_text: str) -> bool:
    """True when the CV text contains the skill or an alias as a whole term. "+" and "#" count as part of a
    term, so a CV with "C++" does not count as having "C"."""
    lower = cv_text.lower()
    return any(re.search(_term(_CASED[n]), cv_text) if n in _CASED else re.search(_term(n), lower)
               for n in names(skill) if n)


def clean_missing(a: Assessment, cv_text: str) -> tuple[Assessment, list[str]]:
    """Drop missing skills that the matched list or the CV covers, and preferred skills that repeat a required
    one. Returns the cleaned copy and the dropped names."""
    covered = set().union(*(names(s) for s in a.skills_matched)) if a.skills_matched else set()
    dropped: list[str] = []

    def keep(skill: str, also_covered: set[str]) -> bool:
        if names(skill) & (covered | also_covered) or in_cv(skill, cv_text):
            dropped.append(skill)
            return False
        return True

    required = [s for s in a.skills_missing_required if keep(s, set())]
    in_required = set().union(*(names(s) for s in required)) if required else set()
    preferred = [s for s in a.skills_missing_preferred if keep(s, in_required)]
    return a.model_copy(update={"skills_missing_required": required, "skills_missing_preferred": preferred}), dropped
