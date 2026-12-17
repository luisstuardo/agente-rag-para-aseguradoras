import argparse
from pathlib import Path
from typing import Callable

import lancedb
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "data" / "policies"
INDEX_DIR = ROOT / "data" / "lancedb"
TABLE_NAME = "policies"
EMBEDDING_MODEL = "text-embedding-3-large"


def policy_paths() -> list[Path]:
    return sorted(
        path for path in POLICY_DIR.glob("*") if path.is_file() and path.suffix.lower() == ".pdf"
    )


def extract_chunks(paths: list[Path], report: Callable[[str], None] = print) -> list[dict]:
    if not paths:
        raise ValueError("No hay PDFs para indexar.")
    for path in paths:
        if not path.is_file() or path.suffix.lower() != ".pdf":
            raise ValueError(f"Se esperaba un PDF válido: {path.name}")

    report("Cargando Docling y el tokenizador…")
    from docling.chunking import HybridChunker
    from docling.document_converter import DocumentConverter

    from .tokenizer import OpenAITokenizer

    converter = DocumentConverter()
    chunker = HybridChunker(tokenizer=OpenAITokenizer(), merge_peers=True)
    rows = []
    for path in paths:
        report(f"Leyendo {path.name}…")
        document = converter.convert(path).document
        document_rows = []
        for chunk in chunker.chunk(dl_doc=document):
            headings = chunk.meta.headings or []
            pages = sorted(
                {
                    location.page_no
                    for item in chunk.meta.doc_items
                    for location in item.prov
                    if location.page_no is not None
                }
            )
            document_rows.append(
                {
                    "text": chunker.contextualize(chunk),
                    "metadata": {
                        "filename": path.name,
                        "page_numbers": pages or None,
                        "title": headings[-1] if headings else None,
                    },
                }
            )
        if not document_rows:
            raise ValueError(f"El documento {path.name} no produjo fragmentos.")
        rows.extend(document_rows)
        report(f"{path.name} · {len(document_rows)} fragmentos")
    return rows


def save_index(rows: list[dict]) -> int:
    from lancedb.embeddings import get_registry
    from lancedb.pydantic import LanceModel, Vector

    load_dotenv(ROOT / ".env")
    embedder = get_registry().get("openai").create(name=EMBEDDING_MODEL)

    class ChunkMetadata(LanceModel):
        filename: str
        page_numbers: list[int] | None
        title: str | None

    class PolicyChunk(LanceModel):
        text: str = embedder.SourceField()
        vector: Vector(embedder.ndims()) = embedder.VectorField()
        metadata: ChunkMetadata

    db = lancedb.connect(INDEX_DIR)
    table = db.create_table(TABLE_NAME, data=rows, schema=PolicyChunk, mode="overwrite")
    return table.count_rows()


def open_index():
    if not INDEX_DIR.exists():
        return None
    db = lancedb.connect(INDEX_DIR)
    if TABLE_NAME not in db.list_tables().tables:
        return None
    return db.open_table(TABLE_NAME)


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexar pólizas PDF para el asistente.")
    parser.add_argument("pdfs", type=Path, nargs="*", help="PDFs que formarán el índice")
    parser.add_argument("--dry-run", action="store_true", help="Extraer sin invocar OpenAI")
    args = parser.parse_args()
    rows = extract_chunks(args.pdfs or policy_paths(), report=lambda message: print(message, flush=True))
    if not args.dry_run:
        print(f"Índice de pólizas · {save_index(rows)} fragmentos")


if __name__ == "__main__":
    main()
