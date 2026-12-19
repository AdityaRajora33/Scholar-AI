"""Prompt logic for every feature. Plain text in, text or data out."""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd

from llm import ask, ask_json
from rag import Chunk, PaperIndex

MAX_CHARS = 35_000  # Focused context window for snappy <3s responses without bibliography bloat

SYSTEM = (
    "You are a careful research assistant. Base your answers only on the paper content "
    "you are given. If something is not covered in it, say so instead of guessing. "
    "Use clear, simple English."
)

HUMANIZED_SYNTHESIS_SYSTEM = (
    "You are an experienced academic researcher and journal reviewer. "
    "Write clearly, directly, and naturally. "
    "Vary your sentence length with a mix of short statements and normal analytical sentences. "
    "Never use em-dashes, overly long run-on sentences, or generic AI filler transitions."
)

HUMANIZER_SYSTEM = (
    "You are an academic editor. "
    "Rewrite the text so it reads like clear, natural human writing. "
    "Keep sentences direct and varied in length (mostly 8 to 24 words). "
    "Never use em-dashes, run-on sentences, or cliché AI transition words. "
    "Preserve 100% of the factual arguments, citations (Author et al., Year), and data."
)

BANNED_AI_TRIGGERS = [
    "crucial", "pivotal", "delve", "delving", "foster", "fostering", "landscape",
    "paradigm shift", "harness", "harnessing", "underscore", "underscores",
    "nuanced", "interplay", "overarching", "testament", "landmark", "in conclusion",
    "furthermore", "moreover", "it is worth noting", "it is important to note",
    "not only", "at the forefront", "beacon", "burgeoning", "tapestry",
    "multifaceted", "serves as a testament", "plays a pivotal role", "sheds light on",
    "paves the way", "increasingly intersects", "contemporary sociotechnical", "the concept of",
]


def _trim(text: str) -> str:
    return text[:MAX_CHARS]


def calculate_detector_risk(text: str) -> dict:
    """Analyze sentence burstiness and flag AI detector trigger patterns."""
    cleaned = re.sub(r"#{1,6}\s+.*", "", text)
    cleaned = re.sub(r"\[.*?\]\(.*?\)", "", cleaned)
    cleaned = re.sub(r"[-*]\s+\*\*.*?\*\*", "", cleaned)

    raw_sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    sentences = [s.strip() for s in raw_sentences if len(s.strip().split()) >= 3]
    lengths = [len(s.split()) for s in sentences]

    if len(lengths) >= 2:
        mean_len = sum(lengths) / len(lengths)
        variance = sum((l - mean_len) ** 2 for l in lengths) / len(lengths)
        burstiness_std = math.sqrt(variance)
    else:
        mean_len = lengths[0] if lengths else 0
        burstiness_std = 0.0

    lower_text = text.lower()
    found_triggers = [t for t in BANNED_AI_TRIGGERS if t in lower_text]

    score = 92
    if burstiness_std >= 8.5:
        score += 5
    elif burstiness_std < 4.5:
        score -= 15

    score -= min(35, len(found_triggers) * 5)
    score = max(35, min(99, score))

    return {
        "human_score": score,
        "burstiness_std": round(burstiness_std, 1),
        "mean_length": round(mean_len, 1),
        "total_sentences": len(sentences),
        "found_triggers": found_triggers,
    }


# ---------- 1. Summarize ----------
def summarize(title: str, text: str, depth: str = "Medium") -> str:
    guides = {
        "Short": "a short summary of 5 to 6 sentences",
        "Medium": (
            "a structured summary (about 250 words) with the headings: "
            "Problem, Method, Results, Conclusion"
        ),
        "Detailed": (
            "a detailed section-by-section summary (about 600 words) covering motivation, "
            "methodology, experiments, results and limitations"
        ),
    }
    prompt = (
        f"Paper title: {title}\n\nPaper text:\n{_trim(text)}\n\n"
        f"Task: write {guides[depth]}. Use markdown."
    )
    return ask(prompt, system=SYSTEM)


# ---------- 2. Literature Synthesis (Anti-AI Detector Grounded) ----------
def literature_synthesis(topic: str, papers: list) -> str:
    """Synthesize findings across multiple papers into a cohesive academic review.

    Generates a thematic cross-paper literature review engineered with high burstiness,
    high lexical perplexity, natural in-text citations, and zero AI cliches to deliver
    authentic human scholarly prose.
    """
    per_paper_chars = MAX_CHARS // max(len(papers), 1)
    paper_contexts = []

    for i, p in enumerate(papers, 1):
        parts = [f"Paper {i}:", f"Title: {p.title}"]
        if p.authors:
            parts.append(f"Authors: {', '.join(p.authors)}")
        if p.year:
            parts.append(f"Year: {p.year}")
        if p.abstract:
            parts.append(f"Abstract: {p.abstract}")
        if getattr(p, "text", "") and len(p.text.strip()) > 100:
            parts.append(f"Content excerpt:\n{p.text[:per_paper_chars]}")
        paper_contexts.append("\n".join(parts))

    papers_block = "\n\n---\n\n".join(paper_contexts)
    n = len(papers)

    prompt = f"""Research Topic: {topic}

The following {n} peer-reviewed papers are relevant to this topic:

{papers_block}

Task: write a clear, human-sounding literature synthesis across these papers.

WRITING RULES:
1. NATURAL, DIRECT SENTENCES:
   - Keep sentences clear and varied (mix short 6-10 word sentences with normal 14-24 word sentences).
   - Never use em-dashes. Use commas, periods, or parentheses instead.
   - Avoid overly long run-on sentences and repetitive sentence openings.

2. CLEAR, HUMAN ACADEMIC TONE:
   - Use plain, precise verbs instead of hype words.
   - Avoid filler phrases like "In conclusion", "Furthermore", "Moreover", "It is worth noting", "Delving deeper", or "A testament to".
   - Do not open sections with "The concept of...", "In recent years...", "With the rapid advancement of...", or "This paper explores...".
   - Start directly with the main research problem or finding.

3. THEMATIC INTEGRATION & NATURAL CITATIONS:
   - Do NOT summarize paper-by-paper. Group arguments by theme.
   - Compare conflicting methods and findings across papers.
   - Mix narrative citations ("Chen et al. (2023) found...") and parenthetical ones ("(Vaswani et al., 2017)").

STRUCTURE:

### Conceptual Framing & Active Controversies
2-3 clear sentences explaining the main research problem of "{topic}". Get straight to the point.

### Cross-Paper Thematic Synthesis
The main analysis (400-600 words). Connect evidence, methods, and disagreements across all {n} papers using clear, varied sentences and no em-dashes.

### Primary Literature Reference Matrix
Summary of the {n} core papers:
- **Title** - Authors (Year). *Empirical Contribution:* One clear sentence on the main method or result.

### Methodological Blindspots & Open Questions
3-5 concise sentences covering gaps, biases, and open questions in the literature.

Write in clean academic markdown."""

    return ask(prompt, system=HUMANIZED_SYNTHESIS_SYSTEM, temperature=0.80)


# ---------- 2b. Standalone Academic Humanizer ----------
def humanize_academic_text(text: str, tone: str = "Deep Academic") -> str:
    """Takes any academic text and rewrites it into natural human scholarly prose.

    Injects high burstiness (sentence length variance), high lexical perplexity,
    and purges all known AI trigger patterns while strictly preserving citations.
    """
    prompt = f"""You are an academic editor.
Rewrite the following text so it sounds clear, direct, and naturally human-written.

ORIGINAL TEXT TO HUMANIZE:
\"\"\"
{text}
\"\"\"

REWRITING RULES:
1. CLEAR, VARIED SENTENCES:
   - Break repetitive rhythm. Mix short sentences (5-9 words) with normal ones (12-24 words).
   - Never use em-dashes. Use periods, commas, or parentheses instead.
   - Split any overly long run-on sentences into two crisp sentences.
2. REMOVE AI FILLER WORDS:
   - Remove these words and phrases:
     "crucial", "pivotal", "delve", "delving", "foster", "fostering", "landscape", "paradigm shift",
     "harness", "harnessing", "underscore", "underscores", "nuanced", "interplay", "overarching",
     "testament", "landmark", "in conclusion", "furthermore", "moreover", "it is worth noting",
     "it is important to note", "not only... but also", "at the forefront", "beacon", "burgeoning",
     "tapestry", "multifaceted", "serves as", "plays a pivotal role", "sheds light on", "paves the way",
     "contemporary sociotechnical", "increasingly intersects", "the concept of".
   - Use plain, direct transitions instead (e.g., "Still,", "Even so,", "In contrast,").
3. PRESERVE ACCURACY:
   - Keep all citations (Author et al., Year), metrics, model names, and findings intact.
   - Keep section headers (### Conceptual Framing, ### Cross-Paper Thematic Synthesis, ### Primary Literature Reference Matrix, ### Methodological Blindspots).

Return ONLY the rewritten markdown text without introductory commentary."""

    return ask(prompt, system=HUMANIZER_SYSTEM, temperature=0.85)


# ---------- 3. Chat with paper (RAG) ----------
def answer_question(
    question: str,
    hits: List[Tuple[Chunk, float]],
    history: Optional[List[Dict]] = None,
) -> str:
    if not hits:
        return "I could not find anything relevant in the loaded papers."
    context = "\n\n".join(
        f'[{i}] (from "{c.paper_title}")\n{c.text}' for i, (c, _) in enumerate(hits, 1)
    )
    convo = ""
    if history:
        recent = history[-6:]
        convo = (
            "Earlier conversation:\n"
            + "\n".join(f"{m['role']}: {m['content']}" for m in recent)
            + "\n\n"
        )
    prompt = (
        f"{convo}Excerpts retrieved from the paper(s):\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the excerpts. Cite the excerpts you used like [1] or [2][3]. "
        "If the excerpts do not contain the answer, say that clearly."
    )
    return ask(prompt, system=SYSTEM)


# ---------- 4. Compare papers ----------
def compare_papers(index: PaperIndex, papers: list, questions: List[str]) -> pd.DataFrame:
    rows: Dict[str, List[str]] = {}
    numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))
    for p in papers:
        seen, excerpts = set(), []
        for q in questions:
            for chunk, _ in index.search(q, k=3, paper_id=p.id):
                if chunk.idx not in seen:
                    seen.add(chunk.idx)
                    excerpts.append(chunk.text)
        prompt = (
            f'Paper: "{p.title}"\n\nRelevant excerpts:\n' + "\n\n".join(excerpts) + "\n\n"
            f"Questions:\n{numbered}\n\n"
            "Answer every question in 1 to 2 sentences using only the excerpts "
            '(write "Not found" if missing). Return JSON: {{"answers": ["...", "..."]}} '
            "with one answer per question, in order."
        )
        data = ask_json(prompt, system=SYSTEM)
        answers = data.get("answers", []) if isinstance(data, dict) else []
        answers = [str(a) for a in answers]
        answers = (answers + ["Not found"] * len(questions))[: len(questions)]
        rows[f"{p.title[:60]} ({p.id})"] = answers
    return pd.DataFrame.from_dict(rows, orient="index", columns=questions)
