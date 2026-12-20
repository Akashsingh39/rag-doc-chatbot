"""Claude calls: answer generation and follow-up question rewriting."""
from typing import Dict, List

import anthropic

SYSTEM_PROMPT = """You are a document Q&A assistant.
Answer ONLY using the numbered context passages provided.
- Cite the passages you used like [1] or [2][3].
- If the context does not contain the answer, say: "I couldn't find that in the uploaded documents."
- Do not use outside knowledge. Be concise and accurate."""


class LLM:
    def __init__(self, api_key: str, model: str, max_tokens: int = 1000):
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens

    def rewrite_question(self, question: str, history: List[Dict]) -> str:
        """Turn a follow-up like 'what about the second one?' into a standalone query."""
        if not history:
            return question
        convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=150,
            system="Rewrite the user's last question as a standalone search query using the "
                   "conversation for context. Output only the rewritten query.",
            messages=[{"role": "user", "content": f"Conversation:\n{convo}\n\nLast question: {question}"}],
        )
        return resp.content[0].text.strip() or question

    def answer(self, question: str, hits: List[Dict], history: List[Dict]) -> str:
        context = "\n\n".join(
            f"[{i}] ({h['source']}, p.{h['page']})\n{h['text']}" for i, h in enumerate(hits, start=1)
        )
        messages = [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
        messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=SYSTEM_PROMPT, messages=messages
        )
        return resp.content[0].text.strip()
