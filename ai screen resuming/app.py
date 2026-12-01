from flask import Flask, render_template, request, jsonify, Response
try:
    import fitz          # PyMuPDF (also does OCR page images)
except Exception:        # not installed, or blocked by Windows policy
    fitz = None
import re
import os
import io
import csv
import json
import sqlite3
import zipfile
from contextlib import contextmanager
from datetime import datetime
from docx import Document
from docx.oxml.ns import qn

from ai_match import semantic_scores
from role_model import predict_roles

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hiresense.db")

# Scoring settings
MUST_WEIGHT = 3
NICE_WEIGHT = 1
LISTED_ONLY_FACTOR = 0.5      # skill only in a skills list, no proof anywhere

PROFICIENCY_FACTOR = {
    "Poor": 0.1,
    "Basic": 0.4,
    "Intermediate": 0.6,
    "Good": 0.8,
    "Expert": 1.0,
    "Mentioned (level not specified)": 0.7
}

# -----------------------------------------
# SKILLS (extend this list any time)
# Short aliases listed in CASE_SENSITIVE_ALIASES only match
# in that exact case, so "ML" matches but "ml" (millilitre) does not.
# -----------------------------------------

CASE_SENSITIVE_ALIASES = {"ML", "JS", "DSA", "DBMS", "C"}

SKILL_ALIASES = {
    "python": ["python", "python3"],
    "java": ["java"],
    "c programming": ["c programming", "c language", "C"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp"],
    "sql": ["sql"],
    "mysql": ["mysql"],
    "postgresql": ["postgresql", "postgres"],
    "mongodb": ["mongodb", "mongo db"],
    "flask": ["flask"],
    "django": ["django"],
    "fastapi": ["fastapi"],
    "html": ["html"],
    "css": ["css"],
    "javascript": ["javascript", "JS"],
    "typescript": ["typescript"],
    "react": ["react", "react.js", "reactjs"],
    "angular": ["angular"],
    "vue": ["vue", "vue.js", "vuejs"],
    "node.js": ["node.js", "nodejs", "node js"],
    "rest api": ["rest api", "rest apis", "restful"],
    "machine learning": ["machine learning", "ML"],
    "deep learning": ["deep learning"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision", "opencv"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "data analysis": ["data analysis", "data analytics"],
    "excel": ["excel", "ms excel"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "data structures and algorithms": ["data structures and algorithms", "DSA"],
    "problem-solving": ["problem-solving", "problem solving"],
    "database management": ["database management", "DBMS"],
    "git": ["git"],
    "github": ["github"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "linux": ["linux"],
    "ci/cd": ["ci/cd", "cicd"],
    "web development": ["web development"],
    "android": ["android"],
    "kotlin": ["kotlin"],
    "flutter": ["flutter"],
    "cybersecurity": ["cybersecurity", "cyber security"],
    "computer networks": ["computer networks", "networking"],
    "agile": ["agile", "scrum"],
    "communication": ["communication"],
    "teamwork": ["teamwork"],
    "leadership": ["leadership"]
}

SKILLS = list(SKILL_ALIASES.keys())

# Every skill word in lowercase. Used so that anonymizing never
# removes a real skill word (for example a person called "Java",
# or a project called "Flask College Portal").
KNOWN_SKILL_WORDS = {
    alias.lower()
    for aliases in SKILL_ALIASES.values()
    for alias in aliases
} | set(SKILL_ALIASES.keys())

# Words that are also normal English: reject them in the wrong context
AMBIGUOUS_SUFFIX = {
    "excel": r"(?!\s+(?:in|at|as|on|with)\b)",      # "excel in teamwork"
    "react": r"(?!\s+(?:to|quickly|fast|well)\b)",  # "react to feedback"
    "C": r"(?![\w+#])",                             # "C" but not "C++" or "C#"
}


def build_pattern(alias):
    flags = 0 if alias in CASE_SENSITIVE_ALIASES else re.IGNORECASE
    end = "" if alias == "C" else r"(?!\w)"
    return re.compile(
        r"(?<!\w)" + re.escape(alias) + end + AMBIGUOUS_SUFFIX.get(alias, ""),
        flags
    )


SKILL_PATTERNS = {
    skill: [build_pattern(alias) for alias in aliases]
    for skill, aliases in SKILL_ALIASES.items()
}

_CUSTOM_PATTERNS = {}


def get_patterns(skill):
    # Custom skills typed by the recruiter are not in the dictionary
    if skill in SKILL_PATTERNS:
        return SKILL_PATTERNS[skill]

    if skill not in _CUSTOM_PATTERNS:
        _CUSTOM_PATTERNS[skill] = [build_pattern(skill)]

    return _CUSTOM_PATTERNS[skill]


def contains_skill(text, skill):
    return any(p.search(text) for p in get_patterns(skill))


def normalize_skill(name):
    name = name.strip().lower()

    if name in SKILL_ALIASES:
        return name

    for skill, aliases in SKILL_ALIASES.items():
        if name in [a.lower() for a in aliases]:
            return skill

    return name


def parse_skill_list(raw):
    items = [
        normalize_skill(item)
        for item in re.split(r"[,\n;]+", raw or "")
        if item.strip()
    ]
    return list(dict.fromkeys(items))


def get_required_skills(description, must_raw, nice_raw):
    must = parse_skill_list(must_raw)
    nice = parse_skill_list(nice_raw)

    # Skills found in the job description default to must-have,
    # unless the recruiter listed them as nice-to-have
    for skill in SKILLS:
        if contains_skill(description, skill):
            if skill not in must and skill not in nice:
                must.append(skill)

    nice = [s for s in nice if s not in must]
    return must, nice


# -----------------------------------------
# PROFICIENCY DETECTION
# Looks at the words right before (and after) each skill mention,
# so "good at Java, bad at Python" gives Java=Good and Python=Poor.
# The closest phrase wins; on a tie the longer phrase wins, so
# "not very good at" beats "very good at" and "good at".
# -----------------------------------------

PROFICIENCY_LEVELS = [
    (["not good at", "not good in", "not good with", "not very good at",
      "not very good in", "not very good with", "not that good at",
      "not so good at", "not great at", "not great with",
      "not comfortable with", "not comfortable in",
      "bad at", "bad in", "bad with", "bd at", "bd in", "bd with",
      "weak in", "weak at", "weak with", "poor at", "poor in",
      "poor with", "poor knowledge of", "terrible at", "awful at",
      "no knowledge of", "no experience in", "no experience with",
      "struggle with", "struggling with"], "Poor"),
    (["little knowledge of", "little knowledge in", "little knowledge about",
      "little experience in", "little experience with", "little idea about",
      "very little", "limited knowledge of", "limited knowledge in",
      "limited experience in", "limited experience with",
      "basic knowledge of", "basic knowledge in", "basic understanding of",
      "beginner in", "beginner at", "beginner with", "novice in",
      "novice at", "familiar with", "currently learning", "still learning",
      "just started"], "Basic"),
    (["intermediate knowledge of", "intermediate in",
      "intermediate level in", "intermediate at", "average at",
      "average in", "average with", "moderate knowledge of",
      "decent knowledge of", "okay at", "okay with",
      "not bad at", "not bad in", "not bad with"], "Intermediate"),
    (["good knowledge of", "good at", "good in", "good with",
      "proficient in", "proficient at", "strong knowledge of",
      "strong in", "strong at", "experienced in", "experienced with",
      "skilled in", "skilled at"], "Good"),
    (["expert in", "expert at", "expert with", "highly skilled in",
      "advanced knowledge of", "advanced in", "very good at",
      "very good in", "excellent at", "excellent in",
      "excellent knowledge of"], "Expert")
]

# Compile every phrase once: (regex, level, phrase length)
LEVEL_PHRASES = [
    (re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"), level, len(phrase))
    for phrases, level in PROFICIENCY_LEVELS
    for phrase in phrases
]

# A new contrast starts a new idea: "good at Java but bad at Python"
BREAK_RE = re.compile(r"\b(?:but|however|although|though|whereas|while)\b")

# Level written after the skill: "Python (beginner)", "Python - weak"
SUFFIX_LEVELS = {
    "poor": "Poor", "weak": "Poor", "bad": "Poor", "bd": "Poor",
    "beginner": "Basic", "basic": "Basic", "novice": "Basic",
    "average": "Intermediate", "intermediate": "Intermediate",
    "moderate": "Intermediate", "good": "Good", "strong": "Good",
    "advanced": "Expert", "expert": "Expert"
}

SUFFIX_RE = re.compile(
    r"^\s*(?:is\s+|are\s+|[:\-\u2013\u2014(]\s*)+(?:level\s*[:\-]?\s*)?("
    + "|".join(SUFFIX_LEVELS) + r")\b"
)

# Ratings written after the skill:
# "Python ★★★★☆", "Python (4/5)", "Python - 8/10", "Python - 3 stars"
RATING_RE = re.compile(
    r"^\s*[:\-\u2013\u2014(\[|]*\s*(?:"
    r"(?P<filled>[★⭐●]+)\s*(?P<empty>[☆○]*)"
    r"|(?P<num>\d{1,2}(?:\.\d)?)\s*(?:/|out of)\s*(?P<den>5|10)\b"
    r"|(?P<stars>\d(?:\.\d)?)\s*stars?\b"
    r")"
)


def rating_to_level(text):
    """Turns a star / numeric rating into a proficiency level.
    Returns None when no rating is written."""

    m = RATING_RE.match(text)

    if not m:
        return None

    if m.group("filled"):
        filled, empty = len(m.group("filled")), len(m.group("empty"))

        if filled + empty < 2:      # a single ● is probably a separator
            return None

        # "★★★★" with no empty stars is read as out of 5
        ratio = filled / ((filled + empty) if empty else 5)
    elif m.group("num"):
        ratio = float(m.group("num")) / int(m.group("den"))
    else:
        ratio = float(m.group("stars")) / 5

    if ratio > 1:
        return None

    for limit, level in ((0.2, "Poor"), (0.4, "Basic"),
                         (0.6, "Intermediate"), (0.8, "Good")):
        if ratio <= limit:
            return level

    return "Expert"


def split_sentences(text):
    # Split on line breaks, ; ! ? and on a "." only when followed by space/end
    # so "node.js" and "react.js" are not broken apart
    return re.split(r"[!?\n;]+|\.(?=\s|$)", text)


# Fallback: a single level word right next to the skill ("strong Python",
# "basic SQL"), used only when no exact phrase matched.
# "no" and "zero" are not level words (they caused "with no external
# libraries using Python" to be scored Poor), and only the two words
# directly before the skill are checked.
WORD_LEVELS = {}
for _level, _words in {
    "Poor": ["bad", "poor", "weak", "terrible", "awful", "bd"],
    "Basic": ["little", "limited", "basic", "beginner", "novice", "minimal"],
    "Intermediate": ["average", "intermediate", "moderate", "decent", "okay", "fair"],
    "Good": ["good", "strong", "proficient", "solid", "skilled", "fluent", "great"],
    "Expert": ["excellent", "expert", "advanced", "outstanding"],
}.items():
    for _w in _words:
        WORD_LEVELS[_w] = _level

NEGATIONS = {"not", "never", "isnt", "isn't", "dont", "don't"}


def level_from_words(before):
    clause = re.split(r"[,()/|]|\band\b", before)[-1]
    words = re.findall(r"[a-z']+", clause)[-3:]
    n = len(words)

    # only the last two words are allowed to be the level word
    for i in range(n - 1, max(n - 3, -1), -1):
        level = WORD_LEVELS.get(words[i])

        if not level:
            continue

        negated = (i > 0 and words[i - 1] in NEGATIONS) or \
                  (i > 1 and words[i - 2] in NEGATIONS)

        if negated:
            return "Intermediate" if level == "Poor" else "Poor"

        return level

    return None


def level_near(sentence, start, end):
    """Finds the proficiency level that belongs to the skill mentioned
    at sentence[start:end]. Returns None if no level is written."""

    before = BREAK_RE.split(sentence[:start].lower())[-1][-100:]
    best = None

    for regex, level, length in LEVEL_PHRASES:
        last = None

        for last in regex.finditer(before):
            pass

        if last is None:
            continue

        key = (last.end(), length)

        if best is None or key > best[0]:
            best = (key, level)

    if best:
        return best[1]

    after = SUFFIX_RE.match(sentence[end:end + 40].lower())

    if after:
        return SUFFIX_LEVELS[after.group(1)]

    rated = rating_to_level(sentence[end:end + 40])

    if rated:
        return rated

    # Last resort: a level word right before the skill
    return level_from_words(before)


def detect_proficiency(resume_text, skill):
    patterns = get_patterns(skill)
    skill_found = False

    for sentence in split_sentences(resume_text):
        for pattern in patterns:
            for match in pattern.finditer(sentence):
                skill_found = True
                level = level_near(sentence, match.start(), match.end())

                if level:
                    return level

    if skill_found:
        return "Mentioned (level not specified)"

    return "Not mentioned"


# -----------------------------------------
# RESUME SECTIONS (projects / experience / training / education)
# -----------------------------------------

PROJECT_HEADINGS = {
    "projects", "project", "academic projects", "personal projects"
}

EXPERIENCE_HEADINGS = {
    "experience", "work experience", "professional experience",
    "internship", "internships", "internship experience",
    "employment history", "work history", "employment"
}

# Certifications, workshops and courses are proof too, but weaker
TRAINING_HEADINGS = {
    "certifications", "certification", "certificates", "workshops",
    "workshop", "workshops attended", "training", "trainings", "courses",
    "online courses", "courses and certifications",
    "certifications and workshops"
}

EVIDENCE_HEADINGS = PROJECT_HEADINGS | EXPERIENCE_HEADINGS

EDUCATION_HEADINGS = {
    "education", "education details", "academic details",
    "academic background", "academics", "educational qualification",
    "educational qualifications", "academic qualification",
    "academic qualifications"
}

OTHER_HEADINGS = EDUCATION_HEADINGS | TRAINING_HEADINGS | {
    "skills", "technical skills", "key skills", "technical proficiency",
    "core competencies", "achievements", "summary",
    "objective", "career objective", "profile", "declaration", "hobbies",
    "interests", "languages", "personal details", "references",
    "extracurricular activities", "extra curricular activities"
}

# Longest first, so "technical skills" is tried before "skills"
ALL_HEADINGS = sorted(EVIDENCE_HEADINGS | OTHER_HEADINGS, key=len, reverse=True)

# Extra words that may sit next to a heading word and still be a
# heading ("Projects Undertaken", "Technical Skills & Tools"). Any other
# extra word means it is not a heading, so a job title like
# "Project Manager" is not treated as a section.
HEADING_FILLER = {
    "and", "details", "detail", "summary", "undertaken", "done", "handled",
    "attended", "completed", "history", "background", "qualification",
    "qualifications", "tools", "technologies", "technology", "skills",
    "profile", "experience", "work", "academic", "professional",
    "technical", "key", "personal", "relevant", "other", "additional",
    "gained", "undergone", "section", "information"
}


def heading_of(line):
    """Returns the known heading a line stands for, or None.
    "Projects Undertaken" -> "projects", "Technical Skills & Tools" ->
    "technical skills". Fuzzy matching is used only for lines written in
    Title Case or UPPER CASE without digits, so a sentence like
    "5 years experience" is never mistaken for a heading."""

    key = re.sub(r"[^a-z ]", " ", line.lower().replace("&", " and "))
    key = " ".join(key.split())

    if not key or len(key.split()) > 4 or len(line) > 40 or line.rstrip().endswith("."):
        return None

    if key in EVIDENCE_HEADINGS or key in OTHER_HEADINGS:
        return key

    if any(ch.isdigit() for ch in line) or not (line.isupper() or line.istitle()):
        return None

    words = key.split()

    for h in ALL_HEADINGS:
        h_words = h.split()
        n = len(h_words)

        if len(words) <= n:
            continue

        if words[:n] == h_words:
            rest = words[n:]
        elif words[-n:] == h_words:
            rest = words[:-n]
        else:
            continue

        if all(w in HEADING_FILLER for w in rest):
            return h

    return None


def split_sections(text):
    """Returns a list of (heading, body). Text before the first heading
    has heading None."""
    sections = []
    heading = None
    buffer = []

    for line in text.splitlines():
        key = heading_of(line.strip())

        if key:
            sections.append((heading, "\n".join(buffer)))
            heading = key
            buffer = []
        else:
            buffer.append(line)

    sections.append((heading, "\n".join(buffer)))
    return sections


def trim(line, limit=160):
    line = " ".join(line.split())
    return line if len(line) <= limit else line[:limit].rstrip() + "..."


def find_evidence(text, preferred_text, skill):
    """Returns the resume line that proves a skill. Looks in the preferred
    text first, then in the whole resume."""
    patterns = get_patterns(skill)

    def first_hit(source):
        for sentence in split_sentences(source):
            clean = " ".join(sentence.split())

            if len(clean) >= 2 and any(p.search(clean) for p in patterns):
                return clean

        return ""

    if preferred_text:
        hit = first_hit(preferred_text)

        if hit:
            return trim(hit)

    return trim(first_hit(text))


# -----------------------------------------
# SKILL VERIFICATION (how well is each claim backed up?)
#
#   Internship / work + action described  -> Verified  (strongest)
#   Project + action described            -> Verified
#   Project / work, only mentioned        -> Partial
#   Certification / workshop / course     -> Partial
#   Skills list only                      -> Unverified
#
# A resume can never be proven true, so this measures the strength
# of the proof written in it and flags claims with no proof at all.
# -----------------------------------------

TIER_BASE = {"experience": 1.0, "project": 0.9, "training": 0.7}

TIER_LABEL = {
    "experience": "internship / work experience",
    "project": "project",
    "training": "certification / workshop / course",
    "listed": "skills list only (no proof)",
    "nosection": "resume text (no sections detected)"
}

ACTION_RE = re.compile(
    r"\b(built|developed|designed|implemented|deployed|created|trained|"
    r"automated|optimi[sz]ed|integrated|analy[sz]ed|led|reduced|improved|"
    r"achieved|deliver(?:ed)?|migrated|tested)\b",
    re.IGNORECASE
)

METRIC_RE = re.compile(
    r"\d+\s*%|\b\d+\+?\s*(?:users|records|requests|models|apis|datasets|rows)\b",
    re.IGNORECASE
)


def get_evidence_tiers(text):
    """Splits the resume into the three kinds of proof sections.
    Returns (tiers, any_proof_section_found)."""
    sections = split_sections(text)

    def join(names):
        return "\n".join(b for h, b in sections if h in names)

    tiers = {
        "experience": join(EXPERIENCE_HEADINGS),
        "project": join(PROJECT_HEADINGS),
        "training": join(TRAINING_HEADINGS),
    }

    found = any(
        h in (EVIDENCE_HEADINGS | TRAINING_HEADINGS) for h, _ in sections
    )

    return tiers, found


def verify_skill(tiers, skill):
    """Returns (tier, evidence_factor, evidence_line, verification).

    Every mention is checked and the strongest one wins, so a weak mention
    in Experience never hides a stronger "built X using Python" line in
    Projects."""

    best = None

    for tier in ("experience", "project", "training"):
        lines = [l for l in tiers[tier].splitlines() if l.strip()]

        for i, line in enumerate(lines):
            if not contains_skill(line, skill):
                continue

            # Look at nearby lines too: the action is often on the bullet above
            window = " ".join(lines[max(0, i - 2): i + 3])
            action = bool(ACTION_RE.search(window))
            metric = bool(METRIC_RE.search(window))

            factor = min(
                1.0,
                TIER_BASE[tier] * 0.9
                + (0.05 if action else 0)
                + (0.05 if metric else 0)
            )

            if tier in ("experience", "project") and action:
                status = "Verified"
            else:
                status = "Partial"

            key = (status == "Verified", factor)

            if best is None or key > best[0]:
                best = (key, tier, round(factor, 2), trim(line), status)

    if best:
        return best[1:]

    return "listed", LISTED_ONLY_FACTOR, "", "Unverified"


# -----------------------------------------
# CONTACT, EXPERIENCE AND EDUCATION EXTRACTION
# -----------------------------------------

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# Digit boundaries, so a long number or ID is not read as a phone
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?\d{5}[\s-]?\d{5}(?!\d)")
LINK_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:github\.com|linkedin\.com/in)/[\w\-./]+",
    re.IGNORECASE
)

NOT_NAME_WORDS = {
    "resume", "curriculum", "vitae", "profile", "summary", "objective",
    "education", "skills", "projects", "experience", "contact",
    "engineer", "developer", "intern", "analyst", "student", "manager",
    "designer", "scientist", "fresher", "consultant", "architect"
}


def extract_name(text, fallback):
    for line in text.splitlines()[:6]:
        line = line.strip()
        words = line.split()

        if not 2 <= len(words) <= 4:
            continue

        # letters, dots, apostrophes and hyphens ("O'Brien", "Anne-Marie")
        if not re.fullmatch(r"[A-Za-z.'\- ]+", line):
            continue

        lowered = [w.lower().strip(".") for w in words]

        # FIX: single-letter words are initials ("Ranjitha B S", "C. Ranjitha"),
        # so the one-letter skill "C" must not reject a real name.
        if any(w in NOT_NAME_WORDS or (len(w) > 1 and w in KNOWN_SKILL_WORDS)
               for w in lowered):
            continue

        return line.title()

    return fallback


def extract_contact(text):
    email = EMAIL_RE.search(text)
    phone = PHONE_RE.search(text)
    links = [l.rstrip(".,/") for l in LINK_RE.findall(text)]
    links = list(dict.fromkeys(links))[:3]

    return {
        "email": email.group(0).rstrip(".") if email else "",
        "phone": phone.group(0).strip() if phone else "",
        "links": links
    }


# ---------- Experience: phrases like "3 years" ----------

def extract_stated_years(text):
    # No digit before, a word boundary after, and "20 years old" ignored
    years = [
        int(y) for y in re.findall(
            r"(?<!\d)(\d{1,2})\+?\s*(?:years?|yrs?)\b(?!\s+old)",
            text, re.IGNORECASE
        )
    ]
    years = [y for y in years if y <= 40]
    return max(years) if years else 0


# ---------- Experience: date ranges like "Jan 2022 - Mar 2024" ----------

MONTH_NUMBERS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12
}

_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?"
    r"|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?"
    r"|dec(?:ember)?)"
)
_YEAR = r"(?:19|20)\d{2}"

DATE_TOKEN = (
    r"(?:\b" + _MONTH + r"\b\.?,?\s*" + _YEAR + r"\b"
    + r"|\b\d{1,2}\s*/\s*" + _YEAR + r"\b"
    + r"|\b" + _YEAR + r"\b)"
)

_PRESENT = (
    r"(?:\bpresent\b|\bcurrent\b|\bnow\b|\btill\s+date\b"
    r"|\bongoing\b|\btoday\b)"
)

RANGE_RE = re.compile(
    r"(" + DATE_TOKEN + r")\s*(?:-|\u2013|\u2014|\bto\b|\buntil\b)\s*("
    + DATE_TOKEN + r"|" + _PRESENT + r")",
    re.IGNORECASE
)


def parse_date_token(token, is_end):
    """Returns (year, month, has_month) or None."""
    token = token.strip().lower()
    now = datetime.now()

    if re.fullmatch(r"present|current|now|till\s+date|ongoing|today", token):
        return now.year, now.month, True

    match = re.match(r"([a-z]+)\.?,?\s*((?:19|20)\d{2})", token)
    if match:
        month = MONTH_NUMBERS.get(match.group(1)[:3])
        if month:
            return int(match.group(2)), month, True
        return None

    match = re.match(r"(\d{1,2})\s*/\s*((?:19|20)\d{2})", token)
    if match:
        month = int(match.group(1))
        if 1 <= month <= 12:
            return int(match.group(2)), month, True
        return None

    if re.fullmatch(r"(?:19|20)\d{2}", token):
        # Year only: assume January for a start, December for an end
        return int(token), (12 if is_end else 1), False

    return None


def extract_experience(text):
    """Work experience from date ranges. Overlapping jobs are merged so
    the same month is never counted twice. Falls back to phrases like
    '3 years' when no date ranges are found."""

    now = datetime.now()
    now_index = now.year * 12 + now.month - 1

    sections = split_sections(text)
    experience_text = "\n".join(
        body for heading, body in sections if heading in EXPERIENCE_HEADINGS
    )

    if experience_text.strip():
        search_text = experience_text
        allow_year_only = True
    else:
        # No experience heading: ignore education, project and training
        # dates and accept only ranges that include a month (e.g. "Jan 2022")
        skip = EDUCATION_HEADINGS | PROJECT_HEADINGS | TRAINING_HEADINGS
        search_text = "\n".join(
            body for heading, body in sections if heading not in skip
        )
        allow_year_only = False

    intervals = []
    ranges = []

    for match in RANGE_RE.finditer(search_text):
        start = parse_date_token(match.group(1), is_end=False)
        end = parse_date_token(match.group(2), is_end=True)

        if not start or not end:
            continue

        if not allow_year_only and not (start[2] and end[2]):
            continue

        start_index = start[0] * 12 + start[1] - 1
        end_index = min(end[0] * 12 + end[1] - 1, now_index)

        if start_index > now_index or end_index < start_index:
            continue

        if end_index - start_index > 50 * 12:
            continue

        intervals.append([start_index, end_index])
        ranges.append(
            "%s (%d months)" % (
                " ".join(match.group(0).split()),
                end_index - start_index + 1
            )
        )

    intervals.sort()
    merged = []

    for start_index, end_index in intervals:
        if merged and start_index <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end_index)
        else:
            merged.append([start_index, end_index])

    months = sum(e - s + 1 for s, e in merged)

    # FIX: ignore the Education section, so a degree length such as
    # "B.E (4 years)" is never read as years of work experience.
    stated_text = "\n".join(
        body for heading, body in sections if heading not in EDUCATION_HEADINGS
    )
    stated = extract_stated_years(stated_text)

    if months > 0:
        return {
            "years": round(months / 12, 1),
            "months": months,
            "source": "date ranges",
            "ranges": ranges,
            "stated_years": stated
        }

    if stated:
        return {
            "years": stated,
            "months": stated * 12,
            "source": "stated in text",
            "ranges": [],
            "stated_years": stated
        }

    return {
        "years": 0,
        "months": 0,
        "source": "not found",
        "ranges": [],
        "stated_years": 0
    }


# Case-sensitive on purpose so "BE" is not confused with the word "be".
# Plain "Master" would match "Scrum Master", so it has to be
# "Master of / in / degree" or "Masters".
DEGREE_PATTERNS = [
    ("Doctorate", re.compile(r"\b(?:Ph\.?D|Doctorate)")),
    ("Master's", re.compile(
        r"\b(?:M\.?Tech|M\.?E\b|MCA|M\.?Sc|MBA"
        r"|Master(?:'?s)?\s+(?:of|in|degree)\b|Masters\b)"
    )),
    ("Bachelor's", re.compile(r"\b(?:B\.?Tech|B\.?E\b|BCA|B\.?Sc|B\.?Com|Bachelor)"))
]


def extract_education(text):
    # Look in the education section first so a "PhD guide" or a degree
    # mentioned in a project description does not decide the result
    sections = split_sections(text)
    education_text = "\n".join(
        body for heading, body in sections if heading in EDUCATION_HEADINGS
    )

    for source in (education_text, text):
        if not source.strip():
            continue

        for label, pattern in DEGREE_PATTERNS:
            if pattern.search(source):
                return label

    return "Not detected"


# -----------------------------------------
# ANONYMIZED MODE
# Removes things that could bias a recruiter before scoring, so the
# score and the evidence lines shown to the recruiter are blind.
# -----------------------------------------

# FIX: the keyword must be followed by ":" or a dash, so a project line like
# "Age verification system using Python" or "Photo editing app in Flask"
# is no longer wiped (which also removed skill evidence).
PERSONAL_LINE_RE = re.compile(
    r"^[ \t]*(?:gender|sex|date of birth|d\.?o\.?b\.?|age|marital status|"
    r"nationality|religion|father'?s? name|mother'?s? name|photo)"
    r"[ \t]*[:\-\u2013\u2014].*$",
    re.IGNORECASE | re.MULTILINE
)

# Only spaces/tabs between words (never newlines) so section headings
# on the previous line are not swallowed.
INSTITUTION_RES = [
    re.compile(
        r"\b(?:[A-Z][\w&.'-]*[ \t]+){1,5}"
        r"(?:University|College|Institute|Institution|School|Academy|"
        r"Polytechnic)\b(?:[ \t]+of[ \t]+(?:[A-Z][\w&.'-]*[ \t]*){1,4})?"
    ),
    re.compile(
        r"\b(?:University|College|Institute|School)[ \t]+of[ \t]+"
        r"(?:[A-Z][\w&.'-]*[ \t]*){1,4}"
    ),
    re.compile(r"\b(?:IIT|NIT|IIIT|BITS|VIT|SRM|NMIMS)\b(?:[ \t]+[A-Z][a-z]+)?")
]

PRONOUNS = {
    "he": "they", "she": "they", "him": "them", "her": "their",
    "his": "their", "hers": "theirs", "himself": "themself",
    "herself": "themself"
}
PRONOUN_RE = re.compile(r"\b(?:" + "|".join(PRONOUNS) + r")\b", re.IGNORECASE)
TITLE_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Mx)\b\.?[ \t]*")
GENDER_WORD_RE = re.compile(r"\b(?:male|female)\b", re.IGNORECASE)


def _mask_institution(match):
    # "Flask College Portal" or "Python Institute" must not lose the
    # skill word, or the score of an anonymized resume would drop.
    words = match.group(0).split()
    keep = [w for w in words if w.lower().strip(".,'-") in KNOWN_SKILL_WORDS]
    return " ".join(keep + ["[INSTITUTION]"])


def anonymize_text(text, detected_name=""):
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = LINK_RE.sub("[LINK]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    text = PERSONAL_LINE_RE.sub("[PERSONAL DETAIL REMOVED]", text)

    for part in re.split(r"[\s.]+", detected_name or ""):
        if len(part) >= 3 and part.lower() not in KNOWN_SKILL_WORDS:
            text = re.sub(
                r"(?<!\w)" + re.escape(part) + r"(?!\w)",
                "[NAME]", text, flags=re.IGNORECASE
            )

    for pattern in INSTITUTION_RES:
        text = pattern.sub(_mask_institution, text)

    text = TITLE_RE.sub("", text)
    text = PRONOUN_RE.sub(lambda m: PRONOUNS[m.group(0).lower()], text)
    text = GENDER_WORD_RE.sub("[REDACTED]", text)

    return text


# -----------------------------------------
# TEXT EXTRACTION (PDF with OCR fallback, DOCX with tables/text boxes)
# -----------------------------------------

def ocr_pdf(pdf):
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""

    texts = []

    try:
        for page_number, page in enumerate(pdf):
            if page_number >= 5:      # OCR is slow, limit pages
                break

            pixmap = page.get_pixmap(dpi=200)
            image = Image.open(io.BytesIO(pixmap.tobytes("png")))
            texts.append(pytesseract.image_to_string(image))
    except Exception:
        return ""

    return "\n".join(texts)


MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"


def _paragraph_text(paragraph):
    """Text of one w:p. Text boxes inside it are skipped here because
    their own paragraphs are visited separately."""
    out = []

    def walk(element):
        for child in element:
            tag = child.tag

            if tag == qn("w:txbxContent") or tag == MC_FALLBACK:
                continue

            if tag == qn("w:t"):
                out.append(child.text or "")
            elif tag == qn("w:tab"):
                out.append(" ")
            elif tag in (qn("w:br"), qn("w:cr")):
                out.append("\n")
            else:
                walk(child)

    walk(paragraph)
    return "".join(out).strip()


def _paragraphs_in_order(root):
    for p in root.iter(qn("w:p")):
        # Text boxes are stored twice (Choice + Fallback): skip the copy
        if any(a.tag == MC_FALLBACK for a in p.iterancestors()):
            continue

        text = _paragraph_text(p)

        if text:
            yield text


def extract_docx_text(document):
    """Reads everything in real document order (tables and text boxes
    included) and only de-duplicates headers and footers."""

    parts = []
    seen = set()

    # Headers first: name and contact details often live there
    for section in document.sections:
        for part in (section.header, section.footer):
            for text in _paragraphs_in_order(part._element):
                if text not in seen:
                    seen.add(text)
                    parts.append(text)

    parts.extend(_paragraphs_in_order(document.element.body))
    return "\n".join(parts)


def extract_text(file):
    filename = file.filename.lower()
    data = file.read()

    if filename.endswith(".pdf"):

        # File content check, not just the extension
        if not data.startswith(b"%PDF"):
            raise ValueError("Not a valid PDF file")

        if fitz is None:
            # Fallback reader (pip install pypdf). No OCR for scanned PDFs.
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            return "\n".join((page.extract_text() or "") for page in reader.pages)

        pdf = fitz.open(stream=data, filetype="pdf")

        try:
            # sort=True keeps multi-column layouts in reading order
            text = "\n".join(page.get_text("text", sort=True) for page in pdf)

            if not text.strip():
                text = ocr_pdf(pdf)
        finally:
            pdf.close()

        return text

    if filename.endswith(".docx"):

        if not zipfile.is_zipfile(io.BytesIO(data)):
            raise ValueError("Not a valid DOCX file")

        return extract_docx_text(Document(io.BytesIO(data)))

    return ""


# -----------------------------------------
# SCORING (with a full explanation for every skill)
# -----------------------------------------

# -----------------------------------------
# RELATED SKILLS
# A required skill that is missing but has a close relative in the resume
# (Django for Flask, MySQL for SQL) earns partial credit. It is still
# listed as missing, so the recruiter can see the gap.
# -----------------------------------------

RELATED_FACTOR = 0.5      # a related skill earns at most half credit

_RELATED_PAIRS = [
    ("flask", "django", 0.7), ("flask", "fastapi", 0.7),
    ("django", "fastapi", 0.6), ("rest api", "flask", 0.5),
    ("rest api", "django", 0.5), ("rest api", "fastapi", 0.5),
    ("sql", "mysql", 0.9), ("sql", "postgresql", 0.9),
    ("mysql", "postgresql", 0.7), ("sql", "database management", 0.6),
    ("react", "angular", 0.6), ("react", "vue", 0.6),
    ("angular", "vue", 0.6), ("react", "javascript", 0.6),
    ("javascript", "typescript", 0.8), ("node.js", "javascript", 0.6),
    ("machine learning", "deep learning", 0.6),
    ("machine learning", "scikit-learn", 0.6), ("nlp", "machine learning", 0.5),
    ("deep learning", "tensorflow", 0.7), ("deep learning", "pytorch", 0.7),
    ("tensorflow", "pytorch", 0.8), ("pandas", "numpy", 0.5),
    ("data analysis", "pandas", 0.6), ("power bi", "tableau", 0.8),
    ("aws", "azure", 0.7), ("aws", "gcp", 0.7), ("azure", "gcp", 0.7),
    ("docker", "kubernetes", 0.6), ("git", "github", 0.8),
    ("java", "kotlin", 0.5), ("java", "c#", 0.5), ("c++", "c programming", 0.6),
    ("android", "kotlin", 0.6), ("android", "flutter", 0.4),
    ("cybersecurity", "computer networks", 0.4)
]

RELATED_SKILLS = {}

for _a, _b, _strength in _RELATED_PAIRS:
    RELATED_SKILLS.setdefault(_a, []).append((_b, _strength))
    RELATED_SKILLS.setdefault(_b, []).append((_a, _strength))


def best_related(text, tiers, has_sections, skill):
    """Best related skill found in the resume for a missing skill, with the
    partial credit it earns. Returns None when there is none."""

    best = None

    for related, strength in RELATED_SKILLS.get(skill, []):

        if not contains_skill(text, related):
            continue

        level = detect_proficiency(text, related)
        level_factor = PROFICIENCY_FACTOR.get(level, 0.7)

        if has_sections:
            tier, evidence_factor, evidence, verification = \
                verify_skill(tiers, related)

            if not evidence:
                evidence = find_evidence(text, "", related)
        else:
            tier, evidence_factor, verification = "nosection", 0.8, "Not checkable"
            evidence = find_evidence(text, "", related)

        credit = RELATED_FACTOR * strength * level_factor * evidence_factor

        if best is None or credit > best["credit"]:
            best = {
                "skill": related, "credit": credit, "level": level,
                "level_factor": level_factor, "tier": tier,
                "evidence_factor": evidence_factor, "evidence": evidence,
                "verification": verification
            }

    return best


def make_row(skill, kind, weight, status, level="Not mentioned",
             level_factor=0.0, evidence_factor=1.0, evidence_source="",
             credit=0.0, evidence=""):
    return {
        "skill": skill,
        "type": kind,
        "weight": weight,
        "status": status,                 # found / missing
        "proficiency": level,
        "level_factor": level_factor,
        "evidence_factor": evidence_factor,
        "evidence_source": evidence_source,
        "credit": round(credit, 2),
        "points": round(weight * credit, 2),
        "max_points": weight,
        "evidence": evidence,
        "verification": ""                # Verified / Partial / Unverified
    }


def calculate_match_scores(resumes, must_skills, nice_skills):

    required = must_skills + nice_skills

    weights = {skill: MUST_WEIGHT for skill in must_skills}
    weights.update({skill: NICE_WEIGHT for skill in nice_skills})

    total_weight = sum(weights.values())

    def kind_of(skill):
        return "must-have" if skill in must_skills else "nice-to-have"

    for resume in resumes:

        text = resume["text"]

        if not text.strip():
            resume["match_score"] = 0
            resume["matching_skills"] = []
            resume["missing_skills"] = list(required)
            resume["must_missing"] = list(must_skills)
            resume["unverified_claims"] = []
            resume["related_skills"] = {}
            resume["skill_proficiency"] = {}
            resume["score_breakdown"] = [
                make_row(s, kind_of(s), weights[s], "missing")
                for s in required
            ]
            resume["score_points"] = {"earned": 0, "total": total_weight}
            resume["score_summary"] = (
                "No readable text was found in this file, so no skills "
                "could be matched."
            )
            continue

        tiers, has_sections = get_evidence_tiers(text)
        unverified_claims = []

        present = [s for s in required if contains_skill(text, s)]
        missing = [s for s in required if s not in present]

        proficiency = {}
        breakdown = []
        related_found = {}
        earned = 0.0

        for skill in required:

            weight = weights[skill]
            kind = kind_of(skill)

            if skill in present:
                level = detect_proficiency(text, skill)
                level_factor = PROFICIENCY_FACTOR.get(level, 0.7)

                if has_sections:
                    tier, evidence_factor, ev_line, verification = \
                        verify_skill(tiers, skill)

                    if not ev_line:
                        ev_line = find_evidence(text, "", skill)
                else:
                    tier, evidence_factor = "nosection", 0.8
                    verification = "Not checkable"
                    ev_line = find_evidence(text, "", skill)

                credit = level_factor * evidence_factor
                proficiency[skill] = level

                row = make_row(
                    skill, kind, weight, "found", level, level_factor,
                    evidence_factor, TIER_LABEL[tier], credit, ev_line
                )
                row["verification"] = verification
                breakdown.append(row)

                # Strong claim with no proof anywhere = red flag
                if verification == "Unverified" and level in ("Good", "Expert"):
                    unverified_claims.append(skill)

            else:
                related = best_related(text, tiers, has_sections, skill)

                if related:
                    credit = related["credit"]
                    proficiency[skill] = "Not mentioned"

                    row = make_row(
                        skill, kind, weight, "related", related["level"],
                        related["level_factor"], related["evidence_factor"],
                        TIER_LABEL[related["tier"]], credit,
                        related["evidence"]
                    )
                    row["verification"] = related["verification"]
                    row["related_skill"] = related["skill"]
                    breakdown.append(row)
                    related_found[skill] = related["skill"]
                else:
                    credit = 0
                    proficiency[skill] = "Not mentioned"

                    breakdown.append(make_row(skill, kind, weight, "missing"))

            earned += weight * credit

        must_missing = [s for s in missing if s in must_skills]
        score = round((earned / total_weight) * 100, 2)

        summary = [
            "Earned %s of %s weighted points (%s%%)." % (
                round(earned, 2), total_weight, score
            ),
            "%d of %d skills found." % (len(present), len(required))
        ]

        if must_missing:
            summary.append("Must-have missing: " + ", ".join(must_missing) + ".")

        if related_found:
            summary.append(
                "Partial credit for related skills: " + ", ".join(
                    "%s (has %s)" % (k, v) for k, v in related_found.items()
                ) + "."
            )

        if unverified_claims:
            summary.append(
                "Claimed as Good/Expert but no project, internship or "
                "workshop mentions: " + ", ".join(unverified_claims) + "."
            )

        resume["matching_skills"] = present
        resume["missing_skills"] = missing
        resume["must_missing"] = must_missing
        resume["unverified_claims"] = unverified_claims
        resume["related_skills"] = related_found
        resume["skill_proficiency"] = proficiency
        resume["score_breakdown"] = breakdown
        resume["score_points"] = {
            "earned": round(earned, 2),
            "total": total_weight
        }
        resume["score_summary"] = " ".join(summary)
        resume["match_score"] = score

    resumes.sort(key=lambda r: r["match_score"], reverse=True)

    return resumes


# -----------------------------------------
# DATABASE (screening history)
# -----------------------------------------

@contextmanager
def db():
    # "with sqlite3.connect(...)" only commits, it never closes the
    # connection. This commits AND closes.
    conn = sqlite3.connect(DB_PATH)

    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    with db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS screenings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                job_description TEXT,
                results TEXT
            )
            """
        )

        # Upgrade an older database that was created before these features
        columns = [row[1] for row in conn.execute("PRAGMA table_info(screenings)")]

        if "identities" not in columns:
            conn.execute("ALTER TABLE screenings ADD COLUMN identities TEXT")

        if "anonymized" not in columns:
            conn.execute(
                "ALTER TABLE screenings ADD COLUMN anonymized INTEGER DEFAULT 0"
            )


def save_screening(description, results, identities, anonymized):
    with db() as conn:
        cursor = conn.execute(
            "INSERT INTO screenings "
            "(created_at, job_description, results, identities, anonymized) "
            "VALUES (?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"),
             description, json.dumps(results),
             json.dumps(identities) if identities else None,
             1 if anonymized else 0)
        )
        return cursor.lastrowid


init_db()


# -----------------------------------------
# SECURITY HEADERS AND ERRORS
# -----------------------------------------

@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Files are too large. Total upload limit is 10 MB."
    }), 413


# -----------------------------------------
# ROUTES
# -----------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/history")
def history():
    with db() as conn:
        rows = conn.execute(
            "SELECT id, created_at, job_description, results, anonymized "
            "FROM screenings ORDER BY id DESC LIMIT 20"
        ).fetchall()

    return jsonify([
        {
            "id": row[0],
            "created_at": row[1],
            "job_description": row[2],
            "results": json.loads(row[3]),
            "anonymized": bool(row[4])
        }
        for row in rows
    ])


@app.route("/reveal/<int:screening_id>")
def reveal(screening_id):
    """Returns the real identities of an anonymized screening.
    Meant to be used only after the recruiter has shortlisted by skills.
    NOTE: there is no login in this app, so anyone who can open the site
    can call this. Add authentication before using it for real."""

    with db() as conn:
        row = conn.execute(
            "SELECT anonymized, identities FROM screenings WHERE id = ?",
            (screening_id,)
        ).fetchone()

    if row is None:
        return jsonify({"error": "Screening not found."}), 404

    if not row[0]:
        return jsonify({"error": "This screening was not anonymized."}), 400

    return jsonify(json.loads(row[1] or "{}"))


def csv_safe(value):
    # Stops Excel from running a cell that starts with = + - @ as a formula
    value = str(value if value is not None else "")
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


@app.route("/export/<int:screening_id>")
def export_csv(screening_id):
    """Downloads the ranked list as CSV. Anonymized screenings export
    anonymized, so the blind review is not broken."""

    with db() as conn:
        row = conn.execute(
            "SELECT results FROM screenings WHERE id = ?", (screening_id,)
        ).fetchone()

    if row is None:
        return jsonify({"error": "Screening not found."}), 404

    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([
        "Rank", "Candidate", "Email", "Phone", "Match Score (%)",
        "Experience (yrs)", "Education", "Matching Skills",
        "Missing Skills", "Must-have Missing", "Claimed But No Proof"
    ])

    for rank, r in enumerate(json.loads(row[0]), start=1):
        writer.writerow([
            rank,
            csv_safe(r.get("name")), csv_safe(r.get("email")),
            csv_safe(r.get("phone")),
            r.get("match_score", 0), r.get("experience_years", 0),
            csv_safe(r.get("education")),
            csv_safe(", ".join(r.get("matching_skills", []))),
            csv_safe(", ".join(r.get("missing_skills", []))),
            csv_safe(", ".join(r.get("must_missing", []))),
            csv_safe(", ".join(r.get("unverified_claims", [])))
        ])

    # FIX: the BOM makes Excel read the file as UTF-8, so names with
    # non-English letters are not garbled.
    return Response(
        "\ufeff" + out.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
                "attachment; filename=screening_%d.csv" % screening_id
        }
    )


@app.route("/screen", methods=["POST"])
def screen_resumes():

    description = request.form.get("jobDescription", "").strip()
    must_raw = request.form.get("mustHave", "")
    nice_raw = request.form.get("niceToHave", "")
    anonymize = request.form.get("anonymize", "0") in ("1", "true", "on")

    uploaded_files = [
        file for file in request.files.getlist("resumes")
        if file.filename
    ]

    if not description:
        return jsonify({"error": "Please enter a job description."}), 400

    if not uploaded_files:
        return jsonify({"error": "Please upload at least one resume."}), 400

    must_skills, nice_skills = get_required_skills(
        description, must_raw, nice_raw
    )

    if not must_skills and not nice_skills:
        return jsonify({
            "error": (
                "No skills found in the job description. "
                "Type skills in the must-have box."
            )
        }), 400

    resumes = []
    identities = {}

    for number, file in enumerate(uploaded_files, start=1):

        filename = os.path.basename(file.filename)

        if not filename.lower().endswith((".pdf", ".docx")):
            return jsonify({
                "error": (
                    f"{filename} is not a supported file. "
                    "Please upload a PDF or DOCX file."
                )
            }), 400

        try:
            text = extract_text(file)
        except Exception:
            app.logger.exception("Could not read resume: %s", filename)
            return jsonify({
                "error": f"Could not read {filename}. Please check the file."
            }), 400

        contact = extract_contact(text)
        detected_name = extract_name(text, "")
        real_name = detected_name or os.path.splitext(filename)[0]
        experience = extract_experience(text)
        education = extract_education(text)
        candidate_id = f"C{number}"

        if anonymize:
            # Scoring and evidence lines use the redacted text
            scoring_text = anonymize_text(text, detected_name)

            identities[candidate_id] = {
                "name": real_name,
                "file_name": filename,
                "email": contact["email"],
                "phone": contact["phone"],
                "links": contact["links"]
            }

            shown = {
                "name": f"Candidate {number}",
                "file_name": "Hidden (anonymized)",
                "email": "",
                "phone": "",
                "links": []
            }
        else:
            scoring_text = text

            shown = {
                "name": real_name,
                "file_name": filename,
                "email": contact["email"],
                "phone": contact["phone"],
                "links": contact["links"]
            }

        resumes.append({
            "candidate_id": candidate_id,
            "anonymized": anonymize,
            "name": shown["name"],
            "file_name": shown["file_name"],
            "text": scoring_text,
            "status": (
                "Text extracted successfully"
                if text.strip() else "No readable text found"
            ),
            "email": shown["email"],
            "phone": shown["phone"],
            "links": shown["links"],
            "experience_years": experience["years"],
            "experience_source": experience["source"],
            "experience_ranges": experience["ranges"],
            "experience_stated_years": experience["stated_years"],
            "education": education,
            "match_score": 0,
            "matching_skills": [],
            "missing_skills": [],
            "must_missing": [],
            "unverified_claims": [],
            "skill_proficiency": {},
            "score_breakdown": [],
            "score_points": {"earned": 0, "total": 0},
            "score_summary": ""
        })

    resumes = calculate_match_scores(resumes, must_skills, nice_skills)

    # AI semantic match: how close the meaning of each resume is to the
    # job description. Shown beside the skill score; it does not change it.
    ai_scores, ai_method = semantic_scores(
        description, [r["text"] for r in resumes]
    )

    for resume, ai_score in zip(resumes, ai_scores):
        resume["semantic_score"] = ai_score

    # Job role prediction by the trained classifier (empty if not trained)
    for resume in resumes:
        resume["predicted_roles"] = predict_roles(resume["text"])

    results = [
        {key: value for key, value in resume.items() if key != "text"}
        for resume in resumes
    ]

    screening_id = save_screening(description, results, identities, anonymize)

    return jsonify({
        "message": "AI resume matching completed!",
        "screening_id": screening_id,
        "anonymized": anonymize,
        "job_description": description,
        "must_have": must_skills,
        "nice_to_have": nice_skills,
        "semantic_method": ai_method,
        "results": results
    })


# -----------------------------------------
# RUN FLASK APPLICATION
# -----------------------------------------

if __name__ == "__main__":
    # Debug is OFF unless you set FLASK_DEBUG=1 on your own computer
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
