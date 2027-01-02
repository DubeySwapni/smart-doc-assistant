import os
import re
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from retriever import retrieve

load_dotenv()

SYSTEM = (
    "You answer questions using ONLY the numbered sources provided. "
    "Cite the sources you use as [1], [2] after each claim. "
    "If the sources do not contain the answer, reply exactly: "
    "\"I can't find this in the document.\" Do not use outside knowledge."
    " Write plain text only: no LaTeX and no markdown formatting."
)

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Sources:\n{sources}\n\nQuestion: {question}"),
])

llm = ChatGroq(model=os.environ["GROQ_MODEL"], temperature=0)
chain = prompt | llm | StrOutputParser()


def clean(text: str) -> str:
    return " ".join(text.split())


def format_sources(results) -> str:
    blocks = []
    for n, (doc, _score) in enumerate(results, start=1):
        blocks.append(f"[{n}] (page {doc.metadata['page']}) {clean(doc.page_content)}")
    return "\n\n".join(blocks)

NOT_FOUND = "I can't find this in the document."

def answer(question: str, k: int = 4) -> dict:
    results = retrieve(question, k)
    if not results:
        return {"answer": NOT_FOUND, "sources": []}
    text = chain.invoke({"sources": format_sources(results), "question": question})
    if "find this in the document" in text.lower():
        return {"answer": text, "sources": []}
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    sources = [
        {"n": n, "page": doc.metadata["page"], "text": clean(doc.page_content)}
        for n, (doc, _score) in enumerate(results, start=1)
        if n in cited
    ]
    return {"answer": text, "sources": sources}