"""Help-center search (the "retrieval" part of the agent).

Articles live in app/knowledge_base/*.md, split into sections by '# ' headings.
Search uses a small BM25 implementation, so there is no heavy ML dependency.
A natural next step is swapping this for embeddings + a vector store (e.g. pgvector).
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent / "knowledge_base"
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "to", "of", "and", "or", "in", "on", "for", "my", "i",
    "it", "be", "can", "do", "does", "you", "your", "with", "at", "this", "that", "how",
    "what", "why", "when", "not", "if", "has", "have", "was", "will",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class Article:
    source: str
    title: str
    body: str

    @property
    def tokens(self) -> list[str]:
        # Title words count twice: they describe the section best.
        return tokenize(self.title) * 2 + tokenize(self.body)


def load_articles(kb_dir: Path = KB_DIR) -> list[Article]:
    articles: list[Article] = []
    for path in sorted(kb_dir.glob("*.md")):
        title, lines = None, []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                if title:
                    articles.append(Article(path.stem, title, "\n".join(lines).strip()))
                title, lines = line[2:].strip(), []
            else:
                lines.append(line)
        if title:
            articles.append(Article(path.stem, title, "\n".join(lines).strip()))
    return articles


class KnowledgeBase:
    def __init__(self, articles: list[Article], k1: float = 1.5, b: float = 0.75):
        self.articles = articles
        self.k1, self.b = k1, b
        self._docs = [Counter(a.tokens) for a in articles]
        self._lengths = [sum(d.values()) for d in self._docs]
        self._avg_len = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        df: Counter = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(articles)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, limit: int = 3) -> list[tuple[Article, float]]:
        terms = tokenize(query)
        scored = []
        for article, doc, length in zip(self.articles, self._docs, self._lengths):
            score = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if not tf:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * length / self._avg_len)
                score += self._idf.get(t, 0.0) * tf * (self.k1 + 1) / norm
            if score > 0:
                scored.append((article, round(score, 3)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]


_default_kb: KnowledgeBase | None = None


def default_kb() -> KnowledgeBase:
    global _default_kb
    if _default_kb is None:
        _default_kb = KnowledgeBase(load_articles())
    return _default_kb
