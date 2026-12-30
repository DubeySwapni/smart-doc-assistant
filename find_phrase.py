import sys
from build_all import build_chunks

term = " ".join(sys.argv[1:]).lower()
docs = build_chunks()

for i, d in enumerate(docs):
    text = " ".join(d.page_content.split())
    pos = text.lower().find(term)
    if pos != -1:
        start = max(0, pos - 80)
        print(f"chunk {i} page {d.metadata['page']}: ...{text[start:pos + 160]}...")
        