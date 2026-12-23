from pypdf import PdfReader
from langchain_core.documents import Document


def load_pages(path: str) -> list[Document]:
    """One Document per page; metadata page is page number (1-based)."""
    reader = PdfReader(path)
    docs = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text:
            docs.append(Document(page_content=text,
                                 metadata={"page": number, "source": path}))
    return docs