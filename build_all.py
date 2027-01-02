from langchain_text_splitters import RecursiveCharacterTextSplitter
from loader import load_pages
import vector_store

PDF="/Users/swapnidubey/Downloads/DataScience_ExamReady_Notes.pdf"

def build_chunks(path: str = PDF, chunk_size: int = 1200, chunk_overlap: int = 200):
    pages = load_pages(path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(pages)

if __name__ == "__main__":
    docs=build_chunks()
    vector_store.build_index(docs)
    print("stored",len(docs), "chunks")
    vector_store.client.close()
