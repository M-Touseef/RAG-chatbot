import gradio as gr
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# Load dataset
data = []
with open("badminton_dataset.jsonl") as f:
    for line in f:
        data.append(json.loads(line.strip()))

# Extract questions and answers based on your dataset keys
questions = [d["instruction"] for d in data]
answers = [d["response"] for d in data]

# Initialize embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Encode questions and ensure float32 for FAISS
embeddings = embed_model.encode(questions).astype('float32')

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Initialize text generation pipeline
generator = pipeline(
    "text-generation",
    model="google/flan-t5-base"
)

# Chatbot function
def chatbot(query):
    query_embedding = embed_model.encode([query]).astype('float32')
    D, I = index.search(query_embedding, k=2)  # get top-2 similar questions

    context = ""
    for i in I[0]:
        if i < len(answers):  # safety check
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

# Gradio interface
demo = gr.Interface(
    fn=chatbot,
    inputs=gr.Textbox(label="Ask a badminton question"),
    outputs="text",
    title="🏸 Badminton AI Chatbot"
)

demo.launch()