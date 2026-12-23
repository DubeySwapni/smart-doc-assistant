from loader import load_pages

pages = load_pages("/Users/swapnidubey/Downloads/DataScience_ExamReady_Notes.pdf")
print(len(pages), pages[0].metadata["page"], pages[-1].metadata["page"])