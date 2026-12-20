"""Command-line interface.

  python cli.py ingest data/sample
  python cli.py ask "What is RAG?"
  python cli.py chat
"""
import argparse

from src.rag import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG document Q&A")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="Index a file or folder")
    p_ing.add_argument("path")
    p_ask = sub.add_parser("ask", help="Ask one question")
    p_ask.add_argument("question")
    sub.add_parser("chat", help="Interactive chat")
    args = parser.parse_args()

    rag = RAGPipeline()

    if args.cmd == "ingest":
        for name, n in rag.ingest_path(args.path).items():
            print(f"{name}: {n} chunks indexed")
    elif args.cmd == "ask":
        res = rag.ask(args.question)
        print(res["answer"])
        for i, s in enumerate(res["sources"], start=1):
            print(f"  [{i}] {s['source']} (page {s['page']})")
    else:
        history = []
        print("Type 'exit' to quit.")
        while (q := input("\nYou: ").strip()).lower() not in {"exit", "quit"}:
            if not q:
                continue
            res = rag.ask(q, history)
            print(f"\nAssistant: {res['answer']}")
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": res["answer"]}]


if __name__ == "__main__":
    main()
