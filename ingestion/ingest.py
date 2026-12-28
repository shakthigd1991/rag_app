
import hashlib
import logging

from ingestion.state import (
    initialize_database,
    get_document,
    save_document
)

from ingestion.s3_loader import (
    list_markdown_files,
    load_markdown_from_s3
)

from ingestion.chunker import chunk_documents

from pipeline.index import (
    vector_store,
    index
)

from config import (
    S3_BUCKET,
    PINECONE_NAMESPACE
)

logger = logging.getLogger(__name__)


def create_document_id(bucket, key):

    value = f"{bucket}:{key}"

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def sync_documents():

    initialize_database()

    files = list_markdown_files()

    processed = 0
    total_chunks = 0
    skipped = 0
    failed = []

    logger.info("Found %d Markdown files", len(files))

    for file in files:

        key = file["key"]
        etag = file["etag"]

        existing = get_document(key)

        # Skip only successfully processed unchanged files
        if existing and existing[1] == etag:
            skipped += 1
            continue

        try:

            logger.info("Processing: %s", key)

            # 1. Load Markdown from S3
            document = load_markdown_from_s3(key)

            # 2. Chunk document
            chunks = chunk_documents([document])

            if not chunks:
                skipped += 1
                continue

            # 3. Generate document ID
            document_id = create_document_id(
                S3_BUCKET,
                key
            )

            # 4. Add metadata
            for i, chunk in enumerate(chunks):

                chunk.metadata["document_id"] = document_id
                chunk.metadata["chunk_number"] = i

            # 5. Check whether namespace exists
            stats = index.describe_index_stats()

            namespaces = getattr(
                stats,
                "namespaces",
                None
            )

            if namespaces is None and isinstance(stats, dict):
                namespaces = stats.get("namespaces", {})

            namespaces = namespaces or {}

            # 6. Delete old vectors only if namespace exists
            if existing and PINECONE_NAMESPACE in namespaces:

                index.delete(
                    filter={
                        "document_id": document_id
                    },
                    namespace=PINECONE_NAMESPACE
                )

                logger.info(
                    "Deleted previous vectors for %s",
                    key
                )

            # 7. Generate vector IDs
            ids = [
                f"{document_id}_{i}"
                for i in range(len(chunks))
            ]

            # 8. Embed and insert into Pinecone
            vector_store.add_documents(
                documents=chunks,
                ids=ids
            )

            # 9. Save state ONLY after successful insertion
            save_document(
                s3_key=key,
                etag=etag,
                document_id=document_id,
                chunk_count=len(chunks)
            )

            processed += 1
            total_chunks += len(chunks)

            logger.info(
                "Successfully processed %s: %d chunks",
                key,
                len(chunks)
            )

        except Exception as exc:

            logger.exception(
                "Failed processing %s",
                key
            )

            failed.append({
                "key": key,
                "error": str(exc)
            })

    return {
        "documents": processed,
        "chunks": total_chunks,
        "skipped": skipped,
        "failed": failed
    }
