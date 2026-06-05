---
title: Badminton Hybrid Chatbot
emoji: 🏸
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.9.0
app_file: app.py
pinned: false
license: mit
---

# Badminton Hybrid Chatbot

A Gradio chatbot grounded in the included badminton dataset. It combines
semantic retrieval, BM25 keyword matching, and FLAN-T5 synthesis.

The first startup downloads the embedding model and builds `index_cache`.
The first question requiring synthesis also downloads FLAN-T5. Direct,
high-confidence matches return the source answer without loading FLAN-T5.

The cache is automatically rebuilt when the dataset or embedding model changes.
