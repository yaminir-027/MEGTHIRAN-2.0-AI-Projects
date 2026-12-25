"""RAG engine (pure Python, no scikit-learn): load documents -> section-aware chunks -> hybrid TF-IDF index -> top-k.
Hybrid = word TF-IDF + character n-gram TF-IDF (handles short terms like 'RAG' and typos)."""
import io
import math
import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader


def read_pdf_bytes(data: bytes) -> str:
    return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)


def load_folder(folder: str = "docs") -> list[tuple[str, str]]:
    """Return [(file name, text)] for .txt/.md/.pdf files in the folder."""
    docs = []
    for path in sorted(Path(folder).glob("*")):
        suffix = path.suffix.lower()
        if suffix in (".txt", ".md"):
            docs.append((path.name, path.read_text(encoding="utf-8")))
        elif suffix == ".pdf":
            docs.append((path.name, read_pdf_bytes(path.read_bytes())))
    return docs


def chunk_document(text: str, source: str, size: int = 320) -> list[dict]:
    """Split on line boundaries; keep the current '=== Section ===' heading on every chunk.
    Very long lines (e.g. 'Domain: T1 ...; T2 ...') are split at ';' / '.' and keep their label."""
    chunks, heading, buf = [], "", ""

    def flush():
        nonlocal buf
        if buf.strip():
            body = f"[{heading}] {buf.strip()}" if heading else buf.strip()
            chunks.append({"source": source, "heading": heading, "text": body})
        buf = ""

    pieces = []  # (label, line)
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("===") and line.endswith("==="):
            pieces.append(("H", line.strip("= ").strip()))
        elif len(line) > size and ":" in line[:70]:
            label, rest = line.split(":", 1)
            for part in re.split(r"(?<=[;.])\s+", rest.strip()):
                pieces.append(("L:" + label.strip(), part))
        else:
            pieces.append(("", line))

    current_label = None
    for kind, line in pieces:
        if kind == "H":
            flush()
            heading, current_label = line, None
            continue
        label = kind[2:] if kind.startswith("L:") else None
        if label != current_label:
            flush()
            current_label = label
        if buf and len(buf) + len(line) > size:
            flush()
        prefix = f"{label}: " if label and not buf else ""
        buf += (" " if buf else "") + prefix + line
    flush()
    return chunks


STOP_WORDS = set("""a about above after again all am an and any are as at be because been before being below
between both but by can did do does doing down during each few for from further had has have having he her here hers
him his how i if in into is it its me more most my no nor not of off on once only or other our out over own same she
should so some such than that the their them then there these they this those through to too under until up very was
we were what when where which while who whom why will with you your""".split())


def word_features(text: str) -> list[str]:
    """Lowercase words, drop stop words, strip simple plurals (contacts -> contact), add bigrams."""
    words = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP_WORDS or len(w) < 2:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        words.append(w)
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


def char_features(text: str) -> list[str]:
    """Character 3-5 grams inside each word (handles typos and short terms like 'rag')."""
    feats = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        padded = f" {w} "
        for n in (3, 4, 5):
            feats.extend(padded[i:i + n] for i in range(len(padded) - n + 1))
    return feats


class TfidfIndex:
    """Tiny sparse TF-IDF with cosine similarity (pure Python)."""

    def __init__(self, docs_features: list[list[str]]):
        n = len(docs_features)
        df = Counter()
        for feats in docs_features:
            df.update(set(feats))
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self.vecs = [self._vec(f) for f in docs_features]

    def _vec(self, feats: list[str]) -> dict:
        v = {t: (1 + math.log(c)) * self.idf[t] for t, c in Counter(feats).items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def scores(self, feats: list[str]) -> list[float]:
        q = self._vec(feats)
        return [sum(w * d.get(t, 0.0) for t, w in q.items()) for d in self.vecs]


class Retriever:
    def __init__(self, docs: list[tuple[str, str]]):
        self.chunks = []
        for name, text in docs:
            self.chunks.extend(chunk_document(text, name))
        if not self.chunks:
            raise ValueError("No documents found. Add .txt, .md or .pdf files to the docs folder.")
        self.doc_names = sorted({c["source"] for c in self.chunks})
        corpus = [c["text"] for c in self.chunks]
        self.word = TfidfIndex([word_features(t) for t in corpus])
        self.char = TfidfIndex([char_features(t) for t in corpus])

    def search(self, query: str, k: int = 5, min_score: float = 0.04) -> list[dict]:
        """Top-k chunks. A chunk must share at least one real word with the query, which
        stops unrelated questions (weather, capitals...) from returning random chunks."""
        ws = self.word.scores(word_features(query))
        cs = self.char.scores(char_features(query))
        scores = [0.5 * w + 0.5 * c for w, c in zip(ws, cs)]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        order = [i for i in ranked if ws[i] > 0 and scores[i] >= min_score][:k]
        if not order:
            return []
        top = scores[order[0]]
        chosen = [i for i in order if scores[i] >= 0.35 * top]
        # Complete the best matching SECTION (for example all of 'Graphic Design') so lists like
        # T1..T6 and P01..P03 are never cut in half.
        for i in chosen:
            head, src = self.chunks[i]["heading"], self.chunks[i]["source"]
            if head:
                section = [j for j, c in enumerate(self.chunks) if c["source"] == src and c["heading"] == head]
                chosen += [j for j in section[:8] if j not in chosen]
                break
        chosen = sorted(chosen)  # keep document order (T1, T2, ... P01, P02 ...)
        return [{**self.chunks[i], "score": float(scores[i])} for i in chosen]