
import hashlib
from io import BytesIO

from pypdf import PdfReader
from docx import Document as WordDocument

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def get_file_hash(file_bytes):
    """Generate a unique SHA-256 document hash."""

    return hashlib.sha256(file_bytes).hexdigest()


def process_document(uploaded_file):

    file_name = uploaded_file.name
    file_extension = file_name.split(".")[-1].lower()

    file_bytes = uploaded_file.getvalue()

    document_hash = get_file_hash(file_bytes)

    documents = []

    # PDF Processing
    if file_extension == "pdf":

        reader = PdfReader(BytesIO(file_bytes))

        for page_number, page in enumerate(reader.pages):

            text = page.extract_text() or ""

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file_name,
                            "page": page_number,
                            "document_hash": document_hash
                        }
                    )
                )

    # DOCX Processing
    elif file_extension == "docx":

        word_file = WordDocument(BytesIO(file_bytes))

        paragraphs = [
            paragraph.text
            for paragraph in word_file.paragraphs
            if paragraph.text.strip()
        ]

        # Extract table content also
        tables = []

        for table in word_file.tables:

            for row in table.rows:

                row_text = " | ".join(
                    cell.text.strip()
                    for cell in row.cells
                )

                if row_text.strip():
                    tables.append(row_text)

        text = "\n".join(paragraphs + tables)

        if text.strip():

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_name,
                        "document_hash": document_hash
                    }
                )
            )

    # TXT Processing
    elif file_extension == "txt":

        text = file_bytes.decode(
            "utf-8-sig",
            errors="replace"
        )

        if text.strip():

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_name,
                        "document_hash": document_hash
                    }
                )
            )

    else:

        raise ValueError(
            "Unsupported file format. "
            "Upload PDF, DOCX or TXT."
        )

    if not documents:

        raise ValueError(
            "No readable text found in the document."
        )

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = text_splitter.split_documents(documents)

    return chunks, document_hash
