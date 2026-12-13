import argparse
import uuid

from app.db.database import get_connection
from app.ingestion.loader import load_document
from app.ingestion.chunker import create_parent_child_chunks
from app.ingestion.contextualizer import contextualize_chunk
from app.embeddings.embedder import generate_embedding


def store_document(
    file_path: str,
    tenant_id: str | None = None,
    document_type: str | None = None,
):
    """Load, chunk, contextualize, embed, and insert a document.

    Builds parent sections and child chunks. Parents are stored first without
    an embedding. For each child, Groq writes a short context from the parent
    section, that context is prepended to the original child, and the embedding
    is generated from the combined text. Child rows keep the original `content`
    for generation and the combined text in `contextualized_content`.
    `file_path` is stored as `source`; `tenant_id` and `document_type` are
    written alongside every row. Commits on success and rolls back on error.
    """

    text = load_document(file_path)
    parent_child_chunks = create_parent_child_chunks(text)

    document_id = str(uuid.uuid4())

    connection = get_connection()
    cursor = connection.cursor()

    parent_count = 0
    child_count = 0

    try:
        for parent_index, item in enumerate(parent_child_chunks):

            parent_id = str(uuid.uuid4())

            cursor.execute(
                """
                INSERT INTO document_chunks (
                    id,
                    document_id,
                    parent_id,
                    source,
                    chunk_index,
                    chunk_type,
                    content,
                    contextualized_content,
                    embedding,
                    tenant_id,
                    document_type
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    parent_id,
                    document_id,
                    None,
                    file_path,
                    parent_index,
                    "parent",
                    item["parent"],
                    None,
                    None,
                    tenant_id,
                    document_type,
                ),
            )

            parent_count += 1

            parent_content = item["parent"]

            for child_index, child in enumerate(item["children"]):

                description = contextualize_chunk(
                    parent_content=parent_content,
                    child_content=child,
                )

                contextualized_content = (
                    description + "\n\n" + child
                )

                embedding = generate_embedding(contextualized_content)

                cursor.execute(
                    """
                    INSERT INTO document_chunks (
                        id,
                        document_id,
                        parent_id,
                        source,
                        chunk_index,
                        chunk_type,
                        content,
                        contextualized_content,
                        embedding,
                        tenant_id,
                        document_type
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        str(uuid.uuid4()),
                        document_id,
                        parent_id,
                        file_path,
                        child_index,
                        "child",
                        child,
                        contextualized_content,
                        embedding,
                        tenant_id,
                        document_type,
                    ),
                )

                child_count += 1

        connection.commit()

        print(
            f"Stored {parent_count} parent chunks and "
            f"{child_count} child chunks successfully!"
        )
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