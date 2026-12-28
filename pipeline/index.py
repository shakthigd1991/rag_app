
import logging

from pinecone import Pinecone

from langchain_pinecone import PineconeVectorStore

from pipeline.embeddings import embeddings

from config import (
    PINECONE_API_KEY,
    PINECONE_INDEX,
    PINECONE_NAMESPACE
)

logger = logging.getLogger(__name__)


# Pinecone Client
pc = Pinecone(
    api_key=PINECONE_API_KEY
)


# Pinecone Index
index = pc.Index(
    PINECONE_INDEX
)


# Vector Store
vector_store = PineconeVectorStore(
    index=index,
    embedding=embeddings,
    namespace=PINECONE_NAMESPACE
)


# Store Documents
def store_documents(documents, ids):

    vector_store.add_documents(
        documents=documents,
        ids=ids
    )

    logger.info(
        "Stored %d documents in Pinecone",
        len(documents)
    )

    return len(documents)
