import os
from dotenv import load_dotenv
load_dotenv()

from rag_engine import extract_document_text, split_text_into_chunks, build_faiss_index, retrieve_relevant_chunks, generate_summary, answer_question

# Assume there is a NovaGrid document in the directory, but let's just test the function directly
# with dummy data if we don't know the exact file. Let's list files to see if there is a pdf or txt
import glob
files = glob.glob("*.pdf") + glob.glob("*.txt")
files = [f for f in files if f != "requirements.txt"]

if not files:
    print("No document found to test.")
else:
    file_name = files[0]
    print(f"Testing with {file_name}")
    with open(file_name, "rb") as f:
        pages = extract_document_text(file_name, f.read())
    chunks = split_text_into_chunks(pages)
    summary = generate_summary(chunks)
    
    print("--- Summary ---")
    print(summary.replace("$", "\\$"))
    
    index = build_faiss_index(chunks)
    retrieved = retrieve_relevant_chunks("What is NovaGrid's revenue and funding?", index, chunks)
    answer, sources = answer_question("What is NovaGrid's revenue and funding?", retrieved)
    
    print("\n--- Answer ---")
    print(answer.replace("$", "\\$"))
    
    print("\n--- Sources ---")
    for s in sources:
        print(s['text'].replace("$", "\\$"))
