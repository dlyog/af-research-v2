# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Turn a folder of documents into a training dataset in Hugging Face format.

    af dataset build example        # from a workspace (af init); the script works on ./dataprep

Each project folder under the workspace's dataprep/ has three stages:

    raw/        documents as you collected them: .txt .md .html .pdf .docx .doc .rtf .jsonl
    curated/    extracted, cleaned, deduplicated text, split into chunks (documents.jsonl)
    dataset/    parquet shards with a "text" column, the format of Hugging Face datasets:
                shard_00000.parquet ... for training, the last shard for validation,
                plus dataset_info.json and a dataset card (README.md)

Training reads only the dataset/ stage. Needs pyarrow; PDF files also need pypdf.
"""
from __future__ import annotations

import argparse
import hashlib
import html.parser
import json
import re
import shutil
import subprocess
import sys
import unicodedata
import zipfile
from pathlib import Path
from xml.etree import ElementTree

WORK = Path.cwd()                         # the workspace: dataprep/<name>/ and profiles/ live here
HERE = WORK / "dataprep"
TEMPLATES = Path(__file__).resolve().parent / "templates"
CHUNK_CHARS = 3000          # about one page; the baseline packs documents into 1,024-token rows
MIN_CHARS = 200             # smaller pieces are dropped as noise
ROW_GROUPS = 16             # several per shard, so every training process gets its own share
MIN_PIECES = 8              # each process (up to 8 per chip) reads its own row groups


# -- raw -> text: one extractor per format ------------------------------------------------
class _HTMLText(html.parser.HTMLParser):
    SKIP = {"script", "style", "head", "nav", "svg"}
    BLOCK = {"p", "div", "section", "article", "li", "tr", "h1", "h2", "h3", "h4", "pre", "br", "table"}

    def __init__(self):
        super().__init__()
        self.parts, self.skipping = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skipping += 1
        elif tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skipping:
            self.skipping -= 1

    def handle_data(self, data):
        if not self.skipping:
            self.parts.append(data)


def from_html(path):
    p = _HTMLText()
    p.feed(path.read_text(encoding="utf-8", errors="replace"))
    return "".join(p.parts)


def from_pdf(path):
    try:
        from pypdf import PdfReader
    except ImportError:
        raise RuntimeError("PDF files need pypdf: pip install pypdf")
    return "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def from_docx(path):
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    root = ElementTree.fromstring(zipfile.ZipFile(path).read("word/document.xml"))
    return "\n\n".join("".join(t.text or "" for t in para.iter(ns + "t")) for para in root.iter(ns + "p"))


def from_converter(path):
    """Old Word (.doc) and RTF: macOS textutil, antiword, or LibreOffice, whichever exists."""
    if shutil.which("textutil"):
        return subprocess.run(["textutil", "-convert", "txt", "-stdout", str(path)],
                              capture_output=True, text=True, check=True).stdout
    if path.suffix.lower() == ".doc" and shutil.which("antiword"):
        return subprocess.run(["antiword", str(path)], capture_output=True, text=True, check=True).stdout
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if office:
        out = path.parent / ".convert"
        subprocess.run([office, "--headless", "--convert-to", "txt:Text", "--outdir", str(out), str(path)],
                       capture_output=True, check=True)
        text = (out / (path.stem + ".txt")).read_text(errors="replace")
        shutil.rmtree(out, ignore_errors=True)
        return text
    raise RuntimeError(f"{path.suffix} files need textutil (macOS), antiword or LibreOffice")


def from_jsonl(path):
    texts = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            record = json.loads(line)
            texts.append(record.get("text", "") if isinstance(record, dict) else str(record))
    return "\n\n".join(texts)


EXTRACTORS = {
    ".txt": lambda p: p.read_text(encoding="utf-8", errors="replace"),
    ".md": lambda p: p.read_text(encoding="utf-8", errors="replace"),
    ".rst": lambda p: p.read_text(encoding="utf-8", errors="replace"),
    ".html": from_html, ".htm": from_html,
    ".pdf": from_pdf,
    ".docx": from_docx,
    ".doc": from_converter, ".rtf": from_converter,
    ".jsonl": from_jsonl,
}


# -- text -> curated chunks --------------------------------------------------------------
def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunks(text: str, size: int = CHUNK_CHARS):
    """Split on paragraph breaks into pieces of about `size` characters."""
    piece = ""
    for para in text.split("\n\n"):
        while len(para) > size:  # one very long paragraph: cut at a sentence end if possible
            cut = para.rfind(". ", 0, size)
            cut = cut + 1 if cut > size // 2 else size
            yield (piece + "\n\n" + para[:cut]).strip() if piece else para[:cut]
            piece, para = "", para[cut:].strip()
        if piece and len(piece) + len(para) + 2 > size:
            yield piece
            piece = para
        else:
            piece = f"{piece}\n\n{para}" if piece else para
    if piece:
        yield piece


def curate(project: Path) -> list[dict]:
    raw, curated = project / "raw", project / "curated"
    if not raw.is_dir() or not any(raw.iterdir()):
        sys.exit(f"put your documents in {raw}")
    curated.mkdir(exist_ok=True)
    records, seen, report = [], set(), []
    for path in sorted(p for p in raw.rglob("*") if p.is_file() and not p.name.startswith(".")):
        rel = path.relative_to(raw).as_posix()
        extract = EXTRACTORS.get(path.suffix.lower())
        if extract is None:
            report.append(f"skipped   {rel}  (unsupported format)")
            continue
        try:
            text = clean(extract(path))
        except Exception as e:
            report.append(f"failed    {rel}  ({e})")
            continue
        kept = 0
        for i, piece in enumerate(chunks(text)):
            digest = hashlib.sha256(piece.encode()).hexdigest()
            if len(piece) < MIN_CHARS or digest in seen:
                continue
            seen.add(digest)
            records.append({"id": f"{rel}#{i}", "source": rel, "text": piece})
            kept += 1
        report.append(f"extracted {rel}  ({len(text):,} characters, {kept} chunks)")
    with open(curated / "documents.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (curated / "report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"curated: {len(records)} chunks from {len({r['source'] for r in records})} documents "
          f"-> {curated / 'documents.jsonl'}")
    return records


# -- curated -> Hugging Face dataset -----------------------------------------------------
def build(project: Path, records: list[dict], val_fraction: float, train_shards: int) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("building parquet shards needs pyarrow: pip install pyarrow")
    sources = sorted({r["source"] for r in records})
    if len(sources) < 2:
        sys.exit("need at least two documents: one is held out for validation")
    # Hold out whole documents, so no document is in both training and validation.
    n_val = max(1, round(len(sources) * val_fraction))
    order = sorted(sources, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    val_sources = set(order[:n_val])
    train = [r["text"] for r in records if r["source"] not in val_sources]
    val = [r["text"] for r in records if r["source"] in val_sources]
    # Small held-out sets: split into smaller pieces so every evaluation process gets some.
    size = CHUNK_CHARS
    while len(val) < MIN_PIECES and size > 400:
        size //= 2
        val = [piece for text in val for piece in chunks(text, size)]
    if len(train) < MIN_PIECES or len(val) < MIN_PIECES:
        sys.exit(f"too little text: {len(train)} training and {len(val)} validation pieces; "
                 f"at least {MIN_PIECES} of each are needed. Add more documents.")
    out = project / "dataset"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()

    def write(texts, index, groups=ROW_GROUPS):
        rows = max(1, -(-len(texts) // groups))  # ceil: about `groups` row groups per shard
        pq.write_table(pa.table({"text": texts}), out / f"shard_{index:05d}.parquet", row_group_size=rows)

    train_shards = max(1, min(train_shards, len(train)))
    for i in range(train_shards):
        write(train[i::train_shards], i)
    write(val, train_shards, groups=len(val))  # one row group per validation piece
    info = {
        "format": "parquet shards with a 'text' column (Hugging Face datasets layout)",
        "file_pattern": "shard_{index:05d}.parquet",
        "text_column": "text",
        "train_shards": list(range(train_shards)),
        "val_shard": train_shards,
        "documents": {"train": len(sources) - n_val, "validation": n_val},
        "chunks": {"train": len(train), "validation": len(val)},
        "characters": {"train": sum(map(len, train)), "validation": sum(map(len, val))},
        "validation_sources": sorted(val_sources),
    }
    (out / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")
    (out / "README.md").write_text(
        "---\nconfigs:\n- config_name: default\n  data_files:\n  - split: train\n    path:\n"
        + "".join(f"    - shard_{i:05d}.parquet\n" for i in range(train_shards))
        + f"  - split: validation\n    path: shard_{train_shards:05d}.parquet\n---\n\n"
        f"# {project.name}\n\nBuilt by AutonomousFrontier dataprep from {len(sources)} documents "
        f"({info['characters']['train'] + info['characters']['validation']:,} characters). "
        "One `text` column; whole documents are held out for validation.\n")
    print(f"dataset: {len(train)} training chunks in {train_shards} shard(s), {len(val)} validation chunks "
          f"from {n_val} held-out document(s) -> {out}")
    # A training profile for this dataset: the AWS baseline with its data pointed here.
    name = f"docs-{project.name}"
    profiles = WORK / "profiles"
    target = profiles / name
    if not (target / "profile.json").exists():
        base = profiles / "aws-baseline"
        if not (base / "profile.json").exists():
            base = TEMPLATES / "profiles" / "aws-baseline"
        shutil.copytree(base, target, ignore=shutil.ignore_patterns("__pycache__"))
    spec = json.loads((target / "profile.json").read_text())
    spec["data"] = {"source": "local", "path": str(out.relative_to(WORK))}
    spec["description"] = f"The AWS baseline trained on the documents in dataprep/{project.name}."
    (target / "profile.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(f"profile: profiles/{name}\n\ntrain on it:  af --profile {name} <node> train 5min")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", help="folder under dataprep/, e.g. example or custom")
    ap.add_argument("--val-fraction", type=float, default=0.1, help="share of documents held out (default 0.1)")
    ap.add_argument("--train-shards", type=int, default=1, help="number of training shards (default 1)")
    a = ap.parse_args()
    project = (HERE / a.project).resolve()
    if not project.is_dir():
        sys.exit(f"no folder {project}; create it with a raw/ folder inside")
    build(project, curate(project), a.val_fraction, a.train_shards)


if __name__ == "__main__":
    main()
