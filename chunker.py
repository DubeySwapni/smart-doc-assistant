 # we need this function to break large pieces of data into small manageable piece called chunks and the process is chunking 
 # llms have a fixed context window (token limits); we cannot give it a large document at once , we need to get it broken into chunks
 # it also gives better accuracy cause searching smaller chunks in databases is easier
def chunk_text(text: str, size: int, overlap: int) -> list[str]:

    if size<=0:
        raise ValueError("Size must be greater than 0")
    if overlap >= size or overlap<0 :
        raise ValueError("overlap must be non negative and less than the size")
    
    words = text.split()
    if not words:
        return []
    

    chunks: list[str] =[]
    step = size-overlap

    for start in range (0, len(words), step):
        chunk = " ".join(words[start: start+size])
        chunks.append(chunk)
        if size+start >= len(words):
            break

    return chunks

 # too small chunks causes loss of context and meaning and also causes hallucinations
 # too large chunks causes wastage of llm token limits, unrelated topics may get into one chunk and seach accuracy drops as large area to search
 # no overlap (overlap=0) then data gets sliced in half hence we loose facts (they might get splited into 2 chunks)
 # overlap should of 10% to 20% of chunk size