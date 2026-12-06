"""Reproduce every number, table and figure in the paper.

    python run_all.py            # full pipeline (~1-2 h on a laptop CPU, mostly BERTopic stability runs)
    python run_all.py --skip-topics --skip-benchmark   # fast path (~10 min)
"""
import subprocess
import sys

STEPS = [
    ("s01_build_corpus.py", None),
    ("s02a_lexicon_expansion.py", None),
    ("s02_features.py", None),
    ("s03_statistics.py", None),
    ("s03b_retrieval_robustness.py", None),
    ("s04_topics.py", "--skip-topics"),
    ("s05_sentiment_benchmark.py", "--skip-benchmark"),
    ("s06_validation.py", None),
    ("s07_figures.py", None),
    ("s08_lancet_figures.py", None),
]

if __name__ == "__main__":
    for script, skip_flag in STEPS:
        if skip_flag and skip_flag in sys.argv:
            print(f"--- skipping {script}")
            continue
        print(f"\n=========== {script} ===========", flush=True)
        subprocess.run([sys.executable, f"src/{script}"], check=True)
