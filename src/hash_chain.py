"""
hash_chain.py
Tamper-evident hash chain over pipeline artifacts. Each record stores the
SHA-256 of the file plus the SHA-256 of (prev_hash + file_sha), forming a
chain: altering any earlier artifact breaks every later link.

Author: Vedant Konde
Writes / verifies outputs/hash_chain.json.
"""

import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Chain order matters: data first, then derived artifacts.
ARTIFACTS = [
    "data/transactions_100k.csv",
    "outputs/sql/01_baseline_kris.csv",
    "outputs/ml_metrics.json",
    "outputs/scored_test_txns.csv",
    "deliverables/Fraud_vs_Conversion_Unit_Economics.xlsx",
    "deliverables/Executive_Strategy_Deck.pdf",
]

GENESIS = "0" * 64


def _sha256(path: str) -> str:
    with open(os.path.join(ROOT, path), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def build() -> list:
    chain = []
    prev = GENESIS
    for rel in ARTIFACTS:
        fsha = _sha256(rel)
        link = hashlib.sha256((prev + fsha).encode()).hexdigest()
        chain.append({"file": rel, "sha256": fsha, "prev": prev,
                     "link": link})
        prev = link
    out = os.path.join(ROOT, "outputs", "hash_chain.json")
    with open(out, "w") as fh:
        json.dump({"genesis": GENESIS, "records": chain}, fh, indent=2)
    return chain


def verify(chain: list = None) -> bool:
    """Re-verify every link. Pass None to read outputs/hash_chain.json."""
    if chain is None:
        chain = json.load(open(os.path.join(ROOT, "outputs", "hash_chain.json")))
        chain = chain["records"]
    prev = GENESIS
    for rec in chain:
        fsha = _sha256(rec["file"])
        link = hashlib.sha256((prev + fsha).encode()).hexdigest()
        if fsha != rec["sha256"] or link != rec["link"] or rec["prev"] != prev:
            return False
        prev = link
    return True


if __name__ == "__main__":
    c = build()
    print(f"hashed {len(c)} artifacts; verify={verify(c)}")
