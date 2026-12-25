
import hashlib

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


DB_PATH = "vector_db"

COLLECTION_NAME = "customer_support"
WEBSITE_COLLECTION_NAME = "website_knowledge"


# --------------------------------------------------
# EMBEDDINGS
# --------------------------------------------------

def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# --------------------------------------------------
# VECTOR STORES
# --------------------------------------------------

def get_vector_store():

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=DB_PATH
    )


def get_website_vector_store():

    return Chroma(
        collection_name=WEBSITE_COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=DB_PATH
    )


# --------------------------------------------------
# DOCUMENT OPERATIONS
# --------------------------------------------------

def document_exists(document_hash):

    vector_store = get_vector_store()

    result = vector_store.get(
        where={"document_hash": document_hash}
    )

    return len(result["ids"]) > 0


def add_documents(chunks, document_hash):

    vector_store = get_vector_store()

    if document_exists(document_hash):
        return 0

    ids = [
        f"{document_hash}_{index}"
        for index in range(len(chunks))
    ]

    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    return len(chunks)


def get_all_documents():

    vector_store = get_vector_store()

    result = vector_store.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in result["metadatas"]:

        if not metadata:
            continue

        document_hash = metadata.get("document_hash")
        source = metadata.get("source", "Unknown")

        if document_hash:
            documents[document_hash] = source

    return documents


def delete_document(document_hash):

    vector_store = get_vector_store()

    result = vector_store.get(
        where={"document_hash": document_hash}
    )

    ids = result["ids"]

    if ids:
        vector_store.delete(ids=ids)
        return len(ids)

    return 0


# --------------------------------------------------
# WEBSITE OPERATIONS
# --------------------------------------------------

def generate_website_id(website_url):

    return hashlib.sha256(
        website_url.encode("utf-8")
    ).hexdigest()


def website_exists(website_id):

    vector_store = get_website_vector_store()

    result = vector_store.get(
        where={"website_id": website_id}
    )

    return len(result["ids"]) > 0


def add_website_documents(chunks, website_url):

    vector_store = get_website_vector_store()

    website_id = generate_website_id(website_url)

    if website_exists(website_id):
        return 0

    ids = []

    for index, chunk in enumerate(chunks):

        chunk.metadata["website_id"] = website_id
        chunk.metadata["website_url"] = website_url
        chunk.metadata["source_type"] = "website"

        ids.append(f"{website_id}_{index}")

    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    return len(chunks)


def get_all_websites():

    vector_store = get_website_vector_store()

    result = vector_store.get(
        include=["metadatas"]
    )

    websites = {}

    for metadata in result["metadatas"]:

        if not metadata:
            continue

        website_id = metadata.get("website_id")

        if website_id:

            websites[website_id] = {
                "url": metadata.get("website_url", ""),
                "title": metadata.get("title", "")
            }

    return websites


def delete_website(website_id):

    vector_store = get_website_vector_store()

    result = vector_store.get(
        where={"website_id": website_id}
    )

    ids = result["ids"]

    if ids:
        vector_store.delete(ids=ids)
        return len(ids)

    return 0


# --------------------------------------------------
# WEBSITE SEARCH
# --------------------------------------------------

def search_customer_websites(question, customer_id=None, k=4):

    vector_store = get_website_vector_store()

    # No customer filtering: search the common website collection.
    return vector_store.similarity_search(
        question,
        k=k
    )
