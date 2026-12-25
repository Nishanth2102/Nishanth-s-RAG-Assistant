
import os
import sqlite3
import streamlit as st

from dotenv import load_dotenv

from backend.document_processor import process_document
from backend.website_processor import crawl_website

from backend.vector_store import (
    add_documents,
    document_exists,
    get_all_documents,
    delete_document,
    add_website_documents,
    generate_website_id,
    website_exists,
    get_all_websites,
    delete_website
)

from backend.rag_pipeline import answer_question

from backend.memory_manager import (
    initialize_database,
    create_conversation,
    save_message,
    get_conversations,
    get_messages,
    delete_conversation,
    DATABASE_PATH
)


load_dotenv()

st.set_page_config(
    page_title="Nishanth's AI",
    page_icon="🤖",
    layout="wide"
)

initialize_database()

if not os.getenv("GOOGLE_API_KEY"):
    st.error("Configure GOOGLE_API_KEY in your .env file.")
    st.stop()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# CHAT FUNCTIONS
# --------------------------------------------------

def start_new_chat():

    conversation_id = create_conversation("New Chat")

    st.session_state.conversation_id = conversation_id
    st.session_state.messages = []


def load_chat(conversation_id):

    st.session_state.conversation_id = conversation_id

    stored_messages = get_messages(conversation_id)

    st.session_state.messages = [
        {"role": role, "content": content}
        for role, content, created_at in stored_messages
    ]


def update_conversation_title(conversation_id, title):

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        connection.execute(
            """
            UPDATE conversations
            SET title = ?
            WHERE id = ?
            """,
            (title, conversation_id)
        )

        connection.commit()

    finally:
        connection.close()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🤖 Nishanth's AI")

    st.divider()

    # ----------------------------------------------
    # CHAT HISTORY
    # ----------------------------------------------

    st.subheader("💬 Chat History")

    if st.button("➕ New Chat", use_container_width=True):
        start_new_chat()
        st.rerun()

    conversations = get_conversations()

    for conversation in conversations:

        chat_id = conversation[0]
        chat_title = conversation[1]

        col1, col2 = st.columns([4, 1])

        with col1:

            if st.button(
                chat_title,
                key=f"chat_{chat_id}",
                use_container_width=True
            ):

                load_chat(chat_id)
                st.rerun()

        with col2:

            if st.button(
                "🗑️",
                key=f"delete_chat_{chat_id}"
            ):

                delete_conversation(chat_id)

                if st.session_state.conversation_id == chat_id:
                    st.session_state.conversation_id = None
                    st.session_state.messages = []

                st.rerun()

    if st.session_state.conversation_id is None:
        start_new_chat()

    st.divider()

    # ----------------------------------------------
    # DOCUMENT KNOWLEDGE BASE
    # ----------------------------------------------

    st.header("📚 Document Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX or TXT",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    if st.button(
        "Process Documents",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning("Please upload documents.")

        else:

            for uploaded_file in uploaded_files:

                try:

                    with st.spinner(
                        f"Processing {uploaded_file.name}..."
                    ):

                        chunks, document_hash = process_document(
                            uploaded_file
                        )

                        if document_exists(document_hash):

                            st.info(
                                f"{uploaded_file.name} is already indexed."
                            )

                        else:

                            count = add_documents(
                                chunks,
                                document_hash
                            )

                            st.success(
                                f"{uploaded_file.name}: "
                                f"{count} chunks added."
                            )

                except Exception as error:

                    st.error(
                        f"{uploaded_file.name}: {error}"
                    )

    st.divider()

    # ----------------------------------------------
    # INDEXED DOCUMENTS
    # ----------------------------------------------

    st.subheader("📄 Indexed Documents")

    documents = get_all_documents()

    if documents:

        labels = {
            f"{name} ({doc_hash[:8]})": doc_hash
            for doc_hash, name in documents.items()
        }

        selected_document = st.selectbox(
            "Select document",
            options=list(labels.keys())
        )

        if st.button("Delete Selected Document"):

            count = delete_document(labels[selected_document])

            st.success(f"Deleted {count} chunks.")
            st.rerun()

    else:

        st.info("No documents indexed.")

    st.divider()

    # ----------------------------------------------
    # WEBSITE KNOWLEDGE BASE
    # ----------------------------------------------

    st.header("🌐 Website Knowledge Base")

    website_url = st.text_input(
        "Enter website URL",
        placeholder="https://example.com"
    )

    if st.button(
        "Crawl and Index Website",
        use_container_width=True
    ):

        if not website_url.strip():

            st.warning("Please enter a website URL.")

        else:

            try:

                with st.spinner(
                    "Crawling website and extracting content..."
                ):

                    chunks, canonical_url, page_count = crawl_website(
                        website_url.strip()
                    )

                    website_id = generate_website_id(canonical_url)

                    if website_exists(website_id):

                        st.info("This website is already indexed.")

                    else:

                        count = add_website_documents(
                            chunks,
                            canonical_url
                        )

                        st.success(
                            f"Website indexed successfully! "
                            f"{page_count} pages visited, "
                            f"{count} chunks stored."
                        )

            except Exception as error:

                st.error(f"Website indexing failed: {error}")

    st.divider()

    # ----------------------------------------------
    # INDEXED WEBSITES
    # ----------------------------------------------

    st.subheader("🌍 Indexed Websites")

    websites = get_all_websites()

    if websites:

        website_labels = {
            f"{details['url']} ({website_id[:8]})": website_id
            for website_id, details in websites.items()
        }

        selected_website = st.selectbox(
            "Select website",
            options=list(website_labels.keys())
        )

        if st.button("Delete Selected Website"):

            deleted_count = delete_website(
                website_labels[selected_website]
            )

            st.success(
                f"Deleted {deleted_count} website chunks."
            )

            st.rerun()

    else:

        st.info("No websites indexed.")


# --------------------------------------------------
# MAIN CHAT INTERFACE
# --------------------------------------------------

st.title("🤖 Nishanth's RAG Assistant")

st.caption(
    "Ask questions about all uploaded documents and indexed websites."
)


# ----------------------------------------------
# DISPLAY CHAT MESSAGES
# ----------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------------------------
# USER QUESTION
# --------------------------------------------------

question = st.chat_input("Ask your question here...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    save_message(
        st.session_state.conversation_id,
        "user",
        question
    )

    with st.chat_message("user"):
        st.markdown(question)

    previous_history = st.session_state.messages[:-1]

    with st.chat_message("assistant"):

        with st.spinner("Searching knowledge base..."):

            try:

                answer, source_documents = answer_question(
                    question,
                    previous_history
                )

                st.markdown(answer)

                if source_documents:

                    with st.expander("📄 View Answer Sources"):

                        displayed_sources = set()

                        for doc in source_documents:

                            source = doc.metadata.get(
                                "source",
                                doc.metadata.get(
                                    "page_url",
                                    "Unknown"
                                )
                            )

                            if source in displayed_sources:
                                continue

                            displayed_sources.add(source)

                            st.markdown(f"**Source:** {source}")

                            st.caption(doc.page_content[:300])

            except Exception as error:

                answer = (
                    "Sorry, something went wrong while "
                    "generating your response."
                )

                st.error(f"Error: {error}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    save_message(
        st.session_state.conversation_id,
        "assistant",
        answer
    )

    if len(st.session_state.messages) == 2:

        title = question[:40]

        update_conversation_title(
            st.session_state.conversation_id,
            title
        )

    st.rerun()
