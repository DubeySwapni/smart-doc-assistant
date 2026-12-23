from langchain_text_splitters import RecursiveCharacterTextSplitter

text = (
    "SMOTE creates synthetic points.\n\n"
    "It picks a minority point and a neighbour.\n\n"
    "Then it interpolates between them."
)

for size in [80, 40]:
    splitter=RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=0)
    chunks=splitter.split_text(text)
    print("chunk_size", size,"->",len(chunks),"chunks")
    for c in chunks:
        print(" ", len(c), repr(c))

        