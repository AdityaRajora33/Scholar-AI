"""Getting papers: arXiv search, PDF download, PDF text extraction."""
from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass, field
from typing import List

import arxiv
import requests
from pypdf import PdfReader


@dataclass
class Paper:
    id: str
    title: str
    abstract: str = ""
    authors: List[str] = field(default_factory=list)
    year: int = 0
    url: str = ""
    pdf_url: str = ""
    text: str = ""


def search_arxiv(query: str, max_results: int = 8) -> List[Paper]:
    """Search ArXiv with automatic retry on HTTP 429 rate-limit errors."""
    client = arxiv.Client(page_size=max_results, delay_seconds=4, num_retries=5)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            out: List[Paper] = []
            for r in client.results(search):
                out.append(
                    Paper(
                        id=r.get_short_id(),
                        title=" ".join(r.title.split()),
                        abstract=" ".join(r.summary.split()),
                        authors=[a.name for a in r.authors][:6],
                        year=r.published.year,
                        url=r.entry_id,
                        pdf_url=r.pdf_url,
                    )
                )
            return out
        except Exception as exc:
            err_msg = str(exc)
            if "429" in err_msg or "rate" in err_msg.lower():
                if attempt < max_attempts - 1:
                    wait = 5 * (attempt + 1)  # 5s, 10s backoff
                    time.sleep(wait)
                    continue
            raise

    return []


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pdf_bytes_to_text(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages:
        txt = ""
        try:
            txt = page.extract_text(extraction_mode="layout") or ""
        except Exception:  # noqa: BLE001
            try:
                txt = page.extract_text() or ""
            except Exception:  # noqa: BLE001
                txt = ""
        if txt:
            pages.append(txt)
    return clean_text("\n".join(pages))



def download_paper_text(paper: Paper) -> str:
    resp = requests.get(
        paper.pdf_url, timeout=60, headers={"User-Agent": "scholar-ai/1.0"}
    )
    resp.raise_for_status()
    return pdf_bytes_to_text(resp.content)
