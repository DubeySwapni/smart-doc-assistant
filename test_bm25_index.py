import time
import bm25
from bm25_index import BM25Index
from loader import load_pages
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF = "/Users/swapnidubey/Downloads/DataScience_ExamReady_Notes.pdf"
pages = load_pages(PDF)
docs = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200).split_documents(pages)
texts = [d.page_content for d in docs]
index = BM25Index(texts)

for q in ["smote", "mean smote", "missing data income", "outliers boxplot fences"]:
    old = dict(bm25.search(q, texts, len(texts)))
    new = dict(index.search(q, len(texts)))
    assert old.keys() == new.keys(), q
    assert all(abs(old[i] - new[i]) < 1e-9 for i in old), q
print("scores match the old implementation")

t = time.time(); bm25.search("mean smote", texts, len(texts)); print("old:", round(time.time() - t, 3))
t = time.time(); index.search("mean smote", len(texts)); print("new:", round(time.time() - t, 4))