import gradio as gr
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline

data = []  # initialize the list
with open("badminton_dataset.jsonl") as f:
    for line in f:
        data.append(json.loads(line))

questions = [d["question"] for d in data]
answers = [d["answer"] for d in data]

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embed_model.encode(questions).astype('float32')

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

generator = pipeline(
    "text-generation",
    model="google/flan-t5-base"
)

def chatbot(query):
    query_embedding = embed_model.encode([query]).astype('float32')
    D, I = index.search(query_embedding, k=2)

    context = ""
    for i in I[0]:
        context += answers[i] + "\n"

    prompt = f"""
Use the context below to answer the badminton question.

Context:
{context}

Question:
{query}
"""

    result = generator(prompt, max_length=150)[0]["generated_text"]
    return result

demo = gr.Interface(
    fn=chatbot,
    inputs=gr.Textbox(label="Ask a badminton question"),
    outputs="text",
    title="🏸 Badminton AI Chatbot"
)

demo.launch()