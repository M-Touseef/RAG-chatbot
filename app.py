import gradio as gr
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# Example dataset
data = [
 {"question": "What is the height of a badminton net?",
  "answer": "The badminton net height is 1.55 meters at the edges and 1.524 meters at the center."},

 {"question": "What is a smash in badminton?",
  "answer": "A smash is a powerful overhead shot hit downward into the opponent's court."},

 {"question": "How many points are needed to win a badminton game?",
  "answer": "A badminton game is played to 21 points. A player must win by at least 2 points."}
]

questions = [d["question"] for d in data]
answers = [d["answer"] for d in data]

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = embed_model.encode(questions)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base"
)

def chatbot(query):

    query_embedding = embed_model.encode([query])
    D, I = index.search(np.array(query_embedding), k=2)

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