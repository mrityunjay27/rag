import argparse
import uuid

from app.db.database import get_connection
from app.ingestion.loader import load_document
from app.ingestion.chunker import chunk_text
from app.embeddings.embedder import generate_embedding


def store_document(
    file_path: str,
    tenant_id: str | None = None,
    document_type: str | None = None,
):
    """Load, chunk, embed, and insert a document into document_chunks.

    `file_path` is stored as `source`; `tenant_id` and `document_type` are
    written alongside every chunk. Commits on success and rolls back on error.
    """

    text = load_document(file_path)
    chunks = chunk_text(text)

    document_id = str(uuid.uuid4())

    connection = get_connection()
    cursor = connection.cursor()

    try:
        for index, chunk in enumerate(chunks):
            embedding = generate_embedding(chunk)

            cursor.execute(
                """
                INSERT INTO document_chunks (
                    id,
                    document_id,
                    source,
                    chunk_index,
                    content,
                    embedding,
                    tenant_id,
                    document_type
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    str(uuid.uuid4()),
                    document_id,
                    file_path,
                    index,
                    chunk,
                    embedding,
                    tenant_id,
                    document_type,
                ),
            )

        connection.commit()

        print(f"Stored {len(chunks)} chunks successfully!")
        print(f"Document ID: {document_id}")

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()


def parse_args(argv=None):
    """Parse CLI arguments for document ingestion."""

    parser = argparse.ArgumentParser(
        description="Ingest a document into the RAG vector store.",
    )

    parser.add_argument(
        "--file",
        required=True,
        help="Path to the document to ingest (e.g. data/documents/auth.md).",
    )

    parser.add_argument(
        "--tenant-id",
        "--tenant_id",
        dest="tenant_id",
        default=None,
        help="Tenant identifier that owns the document.",
    )

    parser.add_argument(
        "--document-type",
        "--document_type",
        dest="document_type",
        default=None,
        help="Document type label (max 50 characters).",
    )

    return parser.parse_args(argv)


def main(argv=None):
    """CLI entry point: validate arguments and ingest the requested file."""

    args = parse_args(argv)

    if args.document_type is not None and len(args.document_type) > 50:
        raise SystemExit(
            "Invalid --document-type: max length is 50 characters."
        )

    store_document(
        file_path=args.file,
        tenant_id=args.tenant_id,
        document_type=args.document_type,
    )


if __name__ == "__main__":
    main()