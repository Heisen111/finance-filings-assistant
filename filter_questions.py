import json, os

pdf_names = {f[:-4] for f in os.listdir("data/pdfs") if f.endswith(".pdf")}

kept = []
with open("data/financebench_open_source.jsonl") as f:
    for line in f:
        row = json.loads(line)
        if row["doc_name"] in pdf_names:
            kept.append(row)

with open("data/questions_filtered.jsonl", "w") as f:
    for row in kept:
        f.write(json.dumps(row) + "\n")

print(f"Kept {len(kept)} questions from {len(pdf_names)} PDFs")