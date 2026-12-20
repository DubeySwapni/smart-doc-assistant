from chunker import chunk_text
from load_pdf import load_pdf
import vector_store

text=load_pdf("/Users/swapnidubey/Downloads/DataScience_ExamReady_Notes.pdf")
chunks=chunk_text(text, 200, 40)
vector_store.build_index(chunks)
print("stored", len(chunks), "chunks")
