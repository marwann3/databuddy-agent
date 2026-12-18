"""DataBuddy multi-agent: command line entry point.

    python main.py --ingest                      build (or rebuild) the knowledge base index
    python main.py --mode supervisor             chat with the supervisor team
    python main.py --mode swarm                  chat with the swarm
    python main.py --mode single                 chat with the single-agent baseline
    python main.py --eval --quick                compare the three systems on a fast subset
    python main.py --eval                        full evaluation (17 cases x 3 systems)
"""
import argparse
import asyncio

from src import config
from src.data.sample_data import generate_sales_csv


async def chat(mode: str) -> None:
    from src.agents.teams import build_team

    team = build_team(mode)
    print(f"DataBuddy ({mode}). Type your question. Commands: /new = new conversation, exit = quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if question == "/new":
            team.new_conversation()
            print("(new conversation)\n")
            continue
        result = await team.ask(question)
        print(f"\nDataBuddy: {result.answer}\n  [{result.summary()}]\n")


async def evaluate(modes, quick: bool, pause: float) -> None:
    from src.evaluation.evaluate import evaluate_retrieval, run_evaluation, save_results, summarize

    hits = evaluate_retrieval()
    print(f"Retrieval hit@3: {hits.attrs['hit_rate']:.0%}\n")
    results = await run_evaluation(modes, quick=quick, pause=pause)
    save_results(results)
    print("\n", summarize(results).to_string())
    print(f"\nSaved: {config.EVAL_DIR / 'results.csv'} and comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="DataBuddy multi-agent data analyst")
    parser.add_argument("--mode", choices=["single", "supervisor", "swarm"], default="supervisor")
    parser.add_argument("--ingest", action="store_true", help="rebuild the knowledge base index")
    parser.add_argument("--eval", action="store_true", help="run the evaluation")
    parser.add_argument("--quick", action="store_true", help="evaluation: use the fast subset of cases")
    parser.add_argument("--modes", nargs="+", default=["single", "supervisor", "swarm"])
    parser.add_argument("--pause", type=float, default=2.0, help="seconds between questions (rate limits)")
    args = parser.parse_args()

    generate_sales_csv(config.DATA_PATH)
    if args.ingest:
        from src.retrieval.knowledge import get_index

        get_index(rebuild=True)
        print("Knowledge base indexed.")
        return
    if args.eval:
        asyncio.run(evaluate(args.modes, args.quick, args.pause))
    else:
        asyncio.run(chat(args.mode))


if __name__ == "__main__":
    main()
