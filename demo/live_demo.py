"""Live demo: one BIRD question, one step swapped, the final answer changes.

Runs BIRD question 1037 through the SQL pipeline twice:
  1. every step on Gemini 3.5 Flash (the baseline)
  2. only the Selector on Flash-Lite, everything else still on Flash

and prints, side by side, what each Selector kept, the per-step tokens and
cost, the final SQL, the number it returns, and whether it matches the gold
answer. Replies come from the disk cache when they are there, so on a
machine that has run the SQL pilot the demo needs no API calls.

From the repository root:

    python demo/live_demo.py            # question 1037
    python demo/live_demo.py --qid 87   # any question in the BIRD sample
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.verifiers import verify_sql  # noqa: E402
from run_pipeline import DB_DIR, load_sql_task, run_sql_trace  # noqa: E402

CONFIGS = {
    "All Flash (baseline)": "flash",
    "Selector -> Flash-Lite": {"sql.selector": "flash-lite",
                               "sql.decomposer": "flash",
                               "sql.refiner": "flash"},
}


def first_value(db_path: Path, sql: str) -> str:
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as con:
            rows = con.execute(sql).fetchmany(3)
    except Exception as exc:  # show the error instead of stopping the demo
        return f"error: {exc}"
    if not rows:
        return "(no rows)"
    return ", ".join(str(r[0]) if len(r) == 1 else str(r) for r in rows)


def show_selection(selection) -> None:
    if not isinstance(selection, dict):
        print("    (no selection parsed)")
        return
    for table, cols in selection.items():
        if cols == "drop_all":
            continue
        print(f"    {table}: {cols if cols == 'keep_all' else ', '.join(cols)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qid", default="1037")
    args = parser.parse_args()

    task = load_sql_task(args.qid)
    db_path = Path(DB_DIR) / task["db_id"] / f"{task['db_id']}.sqlite"
    if not db_path.is_file():
        sys.exit("BIRD databases not found: run `python -m pipelines.download_data` first.")

    print(f"\nBIRD question {args.qid} ({task['db_id']}, {task.get('difficulty', '?')})")
    print(f"Q: {task['question']}")
    print(f"Gold answer: {first_value(db_path, task['SQL'])}\n")

    for name, models in CONFIGS.items():
        trace = run_sql_trace(args.qid, models)
        selector = next(s for s in trace["steps"] if s["step"] == "sql.selector")
        sql = trace["final_sql"]
        correct = verify_sql(db_path, sql, task["SQL"])
        print("=" * 78)
        print(name)
        print("-" * 78)
        print("  Selector kept:")
        show_selection(selector["output"])
        print("\n  Step              model          in    out      cost   cached")
        for c in trace["calls"]:
            print(f"  {c['step']:<17} {c['model'][:12]:<12} {c['tokens_in']:>6} {c['tokens_out']:>5}"
                  f"  ${c['cost']:.5f}   {c['cached']}")
        print(f"  {'TOTAL':<30} {trace['total_tokens_in']:>6} {trace['total_tokens_out']:>5}"
              f"  ${trace['total_cost']:.5f}")
        print("\n  Final SQL:")
        for line in sql.strip().splitlines():
            print(f"    {line.strip()}")
        print(f"\n  Answer: {first_value(db_path, sql)}")
        print(f"  Correct: {'YES' if correct else 'NO'}\n")


if __name__ == "__main__":
    main()
