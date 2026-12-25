"""Page-aware SQLite index and non-overwriting PDF organizer."""
import re
import shutil
import sqlite3
import unicodedata
from pathlib import Path

import numpy as np
import pymupdf

from .encoders import IMAGE_MODEL, REVISIONS, TEXT_MODEL, batches, encoder, read_rgb

EXTENSIONS = {"paper": {".pdf"}, "image": {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}}
VERSIONS = {"paper": REVISIONS[TEXT_MODEL] + "-page1", "image": REVISIONS[IMAGE_MODEL] + "-rgb1"}
GLOSSARY = {
    "架构": "architecture", "注意力": "attention", "翻译": "translation",
    "视觉": "visual", "图像": "image", "残差": "residual", "检测": "detection",
    "分割": "segmentation", "扩散": "diffusion", "去噪": "denoising",
    "强化学习": "reinforcement", "策略": "policy", "机器人": "robot",
    "语言": "language", "检索": "retrieval", "训练": "training", "生成": "generation",
}
TOPICS = {
    "cv": "computer vision, object detection, visual recognition, image segmentation, image classification",
    "nlp": "natural language processing, language models, machine translation, text retrieval, sentences",
    "rl": "reinforcement learning, policy optimization, rewards, agents, decision making",
    "multimodal": "multimodal learning, vision language models, image text matching, captioning",
    "generative": "generative models, image generation, diffusion models, variational autoencoders",
    "robotics": "robotics, embodied intelligence, robotic manipulation, robot control, vision language action",
}


def scan(root, kind):
    if not root.is_dir():
        raise NotADirectoryError(root)
    return sorted(p for p in root.rglob("*") if not p.is_symlink() and p.is_file()
                  and p.suffix.lower() in EXTENSIONS[kind])


def pages(path):
    with pymupdf.open(path) as doc:
        for page in doc:
            text = unicodedata.normalize("NFKC", page.get_text())
            text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
            text = " ".join(text.split())
            if text:
                yield page.number + 1, text


def chunk_width(text):
    return 320 if len(re.findall("[\u4e00-\u9fff]", text)) > len(text) / 5 else 900


def chunks(path):
    for number, text in pages(path):
        width = chunk_width(text)
        start = 0
        while start < len(text):
            end = start + width
            if end < len(text):
                boundary = text.rfind(" ", start + width * 3 // 4, end)
                if boundary > 0:
                    end = boundary
            yield number, text[start:end]
            if end >= len(text):
                break
            start = end - width // 8


def parse_topics(value):
    topics = list(dict.fromkeys(t.strip() for t in value.replace("，", ",").split(",") if t.strip()))
    if not topics or any(t in {".", ".."} or re.search(r'[\\/:*?"<>|\x00-\x1f]', t) for t in topics):
        raise ValueError("Provide comma-separated topic names without path separators.")
    return topics


def classify(paths, topics):
    model = encoder("paper")
    hints = [TOPICS.get(t.lower(), t) for t in topics]
    topic_vectors = model.texts(hints, query=True)
    abstracts, valid, errors = [], [], []
    for path in paths:
        try:
            first = next(pages(path), None)
            if not first:
                raise ValueError("No extractable text")
            text = first[1]
            parts = re.split(r"\babstract\b|摘要", text, maxsplit=1, flags=re.I)
            abstracts.append(text[:150] + " " + parts[-1][:1100])
            valid.append(path)
        except (ValueError, RuntimeError, OSError) as exc:
            errors.append({"path": str(path), "error": str(exc)})
    if not valid:
        return [], errors
    scores = model.texts(abstracts) @ topic_vectors.T
    return [(p, topics[s.argmax()], round(float(s.max()), 5)) for p, s in zip(valid, scores)], errors


def move_unique(src, folder, reserved, dry_run):
    if folder.is_symlink():
        raise ValueError("Topic directory cannot be a symlink")
    if src.parent == folder:
        return src
    if not dry_run:
        folder.mkdir(parents=True, exist_ok=True)
    i = 0
    while True:
        dst = folder / (src.name if i == 0 else f"{src.stem}_{i}{src.suffix}")
        i += 1
        if dst in reserved or dst.exists() or dst.is_symlink():
            continue
        if dry_run:
            reserved.add(dst)
            return dst
        try:
            out = dst.open("xb")
        except FileExistsError:
            continue
        try:
            with out, src.open("rb") as inp:
                shutil.copyfileobj(inp, out)
            shutil.copystat(src, dst)
        except BaseException:
            dst.unlink(missing_ok=True)
            raise
        # Keep the completed copy if deleting the source fails or is interrupted.
        src.unlink()
        return dst


class Library:
    def __init__(self, db):
        db.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db)
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS files(
                path TEXT PRIMARY KEY, kind TEXT, version TEXT, size INTEGER, mtime INTEGER);
            CREATE TABLE IF NOT EXISTS chunks(
                path TEXT REFERENCES files(path) ON DELETE CASCADE ON UPDATE CASCADE,
                page INTEGER, content TEXT, vector BLOB);
            CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
        """)

    def close(self):
        self.conn.close()

    def index(self, root, kind):
        return self._index_paths(scan(root, kind), kind, root)

    def _index_paths(self, paths, kind, root=None):
        known = {Path(p): (v, n, m) for p, v, n, m in self.conn.execute(
            "SELECT path, version, size, mtime FROM files WHERE kind=?", (kind,))}
        present = set(paths)
        stale = [p for p in known if root is not None and p.is_relative_to(root) and p not in present]
        stats = dict(files=len(paths), indexed=0, skipped=0, removed=len(stale), errors=[])
        with self.conn:
            self.conn.executemany("DELETE FROM files WHERE path=?", [(str(p),) for p in stale])
        todo = []
        for p in paths:
            stat = p.stat()
            signature = (VERSIONS[kind], stat.st_size, stat.st_mtime_ns)
            if known.get(p) == signature:
                stats["skipped"] += 1
            else:
                todo.append((p, signature))
        for batch in batches(todo, 32 if kind == "image" else 1):
            records, inputs = [], []
            for p, signature in batch:
                try:
                    if kind == "image":
                        inputs.append(read_rgb(p))
                        pieces = [(None, "")]
                    else:
                        pieces = list(chunks(p))
                        if not pieces:
                            raise ValueError("No extractable text. OCR required.")
                        inputs.extend(t for _, t in pieces)
                    records.append((p, signature, pieces))
                except (OSError, RuntimeError, ValueError) as exc:
                    stats["errors"].append(dict(path=str(p), error=str(exc)))
                    with self.conn:
                        self.conn.execute("DELETE FROM files WHERE path=?", (str(p),))
            if not inputs:
                continue
            model = encoder(kind)
            vectors = iter(model.images(inputs) if kind == "image" else model.texts(inputs))
            with self.conn:
                for p, signature, pieces in records:
                    self.conn.execute("DELETE FROM files WHERE path=?", (str(p),))
                    self.conn.execute("INSERT INTO files VALUES(?,?,?,?,?)", (str(p), kind, *signature))
                    self.conn.executemany("INSERT INTO chunks VALUES(?,?,?,?)", (
                        (str(p), page, text, next(vectors).astype("<f4").tobytes())
                        for page, text in pieces))
                    stats["indexed"] += 1
        return stats

    def search(self, kind, query, limit):
        if not query.strip() or limit < 1:
            raise ValueError("Query cannot be empty and k must be positive.")
        cursor = self.conn.execute("""
            SELECT path,page,content,vector FROM chunks JOIN files USING(path)
            WHERE kind=? AND version=? ORDER BY path, page""", (kind, VERSIONS[kind]))
        best = {}
        terms = set(re.findall(r"[a-zA-Z0-9-]{3,}", query.lower()))
        terms.update(en for zh, en in GLOSSARY.items() if zh in query)
        q = None
        while rows := cursor.fetchmany(1024):
            if q is None:
                model = encoder(kind)
                if kind == "paper":
                    # Subtract a generic question direction to downweight generic passages.
                    vectors = model.texts([query, "这篇论文的主要内容和方法是什么？",
                                           "What is the main contribution of this paper?"], query=True)
                    q = vectors[0] - 0.6 * vectors[1:].mean(0)
                else:
                    q = model.texts([query])[0]
            matrix = np.stack([np.frombuffer(r[3], "<f4") for r in rows])
            for (path, page, text, _), score in zip(rows, matrix @ q):
                if page:
                    score += 0.018 / page
                    if terms:
                        tokens = set(re.findall(r"[a-zA-Z0-9-]{3,}", text.lower()))
                        score += 0.02 * len(terms & tokens) / len(terms)
                if path in best and best[path]["score"] >= score:
                    continue
                hit = dict(path=path, score=float(score))
                if page:
                    starts = [text.lower().find(t) for t in terms if t in text.lower()]
                    start = max(0, min(starts, default=0) - 60)
                    hit.update(page=page, snippet=text, offset=start)
                best[path] = hit
        ranked = sorted(best.values(), key=lambda hit: -hit["score"])
        hits = [hit for hit in ranked if Path(hit["path"]).is_file()][:limit]
        for hit in hits:
            if "page" in hit:
                hit["snippet"] = self._snippet(hit, hit.pop("offset"))
        return hits

    def _snippet(self, hit, offset):
        # Reassemble just the matching page so a chunk boundary cannot truncate a word.
        parts = self.conn.execute("SELECT content FROM chunks WHERE path=? AND page=? ORDER BY rowid",
                                  (hit["path"], hit["page"])).fetchall()
        page = parts[0][0]
        for (piece,) in parts[1:]:
            overlap = next(n for n in (900 // 8, 320 // 8, 0) if page.endswith(piece[:n]))
            page += piece[overlap:]
        start = max(0, page.find(hit["snippet"]) + offset)
        if start and " " in page[max(0, start-30):start]:
            start = page.rfind(" ", max(0, start-30), start) + 1
        end = min(start + 240, len(page))
        if end < len(page) and " " in page[end-30:end]:
            end = page.rfind(" ", end-30, end)
        return ("…" if start else "") + page[start:end].strip() + ("…" if end < len(page) else "")

    def organize(self, source, topics, destination=None, dry_run=False):
        if source.is_file() and source.suffix.lower() == ".pdf":
            paths, root = [source], source.parent
        else:
            paths, root = scan(source, "paper"), source
        root = destination or root
        plan, errors = classify(paths, topics) if paths else ([], [])
        reserved, results = set(), []
        for src, topic, score in plan:
            try:
                dst = move_unique(src, root / topic, reserved, dry_run)
                if not dry_run and src != dst:
                    with self.conn:
                        self.conn.execute("DELETE FROM files WHERE path=?", (str(dst),))
                        self.conn.execute("UPDATE files SET path=? WHERE path=?", (str(dst), str(src)))
                results.append(dict(source=str(src), topic=topic, score=score, path=str(dst)))
            except (ValueError, OSError) as exc:
                errors.append(dict(path=str(src), error=str(exc)))
        if results and not dry_run:
            stats = self._index_paths([Path(r["path"]) for r in results], "paper")
            errors.extend(stats["errors"])
        return dict(dry_run=dry_run, papers=results, errors=errors)
