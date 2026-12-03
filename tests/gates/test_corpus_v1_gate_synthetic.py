"""Runs the corpus-v1 gate (tests/gates/test_corpus_v1.py) as a script on a small synthetic corpus (CPU, about 55 MB in a temp dir, numpy + pyarrow).
Run: PYTHONPATH=. python -m pytest -q tests/gates/test_corpus_v1_gate_synthetic.py"""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_corpus_v1_edges import EOS, REPO, write_shard

GATE = os.path.join(REPO, "tests", "gates", "test_corpus_v1.py")
LANGS = ["hi", "bn", "te", "kn", "ta", "mr", "gu", "sa", "ml", "or"]          # the languages of the default split CSV (corpus_v1.INDIC_SPLIT_V2)


def docs_of(rng, n_tokens, max_len=3000):
    """Documents (each ends with EOS, no other EOS) with exactly n_tokens tokens."""
    out, left = [], n_tokens
    while left:
        k = min(left, int(rng.integers(20, max_len)))
        out.append(np.append(rng.integers(0, 130000, k - 1), EOS)); left -= k
    return out


def run_gate(tmp_path, mid_eos=False, code_pack="code-rust"):
    """16 packs: 11 Indic (sangraha-s inside hi) + 5 other lanes; one train and one validation shard each. Returns the gate's CompletedProcess."""
    corpus, v5_root = tmp_path / "shards", tmp_path / "root"
    rng = np.random.default_rng(0); T, extra = 2048, 3
    packs = [(f"ind-{l}-fw2", "indic", l, 128) for l in LANGS] + [("ind-hi-sangraha-s", "indic", "hi", 128)]
    packs += [(p, p.split("-")[0], "x", 1024) for p in (code_pack, "en-web", "math-web", "sci-papers", "chat-mix")]   # these bind max_budget:
    for pack, lane, lang, rows in packs:                                                    # 1,024 rows each keep 1 row < 0.001 epoch
        write_shard(str(corpus), f"{pack}-train-000000", pack, lane, lang, "train", docs_of(rng, rows * T + extra))   # no partial last chunk
        val = docs_of(rng, 20_000)
        if mid_eos and pack == "en-web": val[0][5] = EOS                                     # a validation document with a second EOS
        write_shard(str(corpus), f"{pack}-validation-000000", pack, lane, lang, "validation", val)
    (v5_root / "tests" / "gates").mkdir(parents=True)                                       # the gate writes its golden file under $V5_ROOT
    env = dict(os.environ, PYTHONPATH=REPO, V5_CORPUS_V1=str(corpus), V5_ROOT=str(v5_root))
    return subprocess.run([sys.executable, GATE], env=env, capture_output=True, text=True, timeout=600)


def test_gate_passes_on_a_clean_corpus(tmp_path):
    r = run_gate(tmp_path)
    assert r.returncode == 0 and r.stdout.strip().endswith("CORPUS_V1_GATES_PASS"), r.stdout[-3000:] + r.stderr[-3000:]


def test_gate_exits_1_on_fail(tmp_path):
    r = run_gate(tmp_path, mid_eos=True)
    assert r.stdout.strip().endswith("CORPUS_V1_GATES_FAIL") and r.returncode == 1              # was: FAIL printed, exit code 0


def test_gate_counts_the_payloads_it_hashed(tmp_path):
    r = run_gate(tmp_path, code_pack="code-go")                                               # the gate names code-rust-train-000000: absent
    assert '"a_sha256_checked": 17' in r.stdout and r.stdout.strip().endswith("CORPUS_V1_GATES_FAIL")   # was: "18" checked and PASS
