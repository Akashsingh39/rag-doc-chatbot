# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation combines a retriever with a language model. Instead of relying only on what the model memorized during training, the system fetches relevant passages from a knowledge base at question time and gives them to the model as context.

## Why use RAG?

RAG reduces hallucinations because answers are grounded in real documents. It also lets you use private or frequently changing data without retraining the model, and it makes citations possible since each answer traces back to specific passages.

## Pipeline stages

Indexing: documents are parsed, split into chunks of a few hundred tokens, converted to embedding vectors, and stored in a vector database along with metadata such as filename and page number.

Retrieval: the user's question is embedded with the same model, and the vector database returns the chunks with the highest cosine similarity.

Generation: the retrieved chunks are placed in the prompt with an instruction to answer only from the context. The model produces an answer and cites the passages it used.

## Common pitfalls

Poor chunking is the most common cause of bad answers. Chunks that are too small lose context, while chunks that are too large dilute the signal. Follow-up questions such as "what about the second one?" must be rewritten into standalone queries before retrieval.
