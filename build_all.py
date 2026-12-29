from langchain_text_splitters import RecursiveCharacterTextSplitter
from loader import load_pages
import vector_store

PDF="/Users/swapnidubey/Downloads/DataScience_ExamReady_Notes.pdf"

def build_chunks(path: str= PDF):
    pages=load_pages(PDF)
    splitter=RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    return splitter.split_documents(pages)

if __name__ == "__main__":
    docs=build_chunks()
    vector_store.build_index(docs)
    print("stored",len(docs), "chunks")
    vector_store.client.close()
