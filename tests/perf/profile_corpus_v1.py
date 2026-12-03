"""Time every stage of the corpus-v1 gate (tests/gates/test_corpus_v1.py) on a shard folder, then cProfile the loader's get_batch.
CPU only. Usage: PYTHONPATH=. python tests/perf/profile_corpus_v1.py <shard folder> [batches=200]   (a synthetic folder: tests/perf/synth_corpus_v1.py)"""
import cProfile, hashlib, io, json, os, pstats, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.data import corpus_v1 as C
from v5.data.loader import V5Loader
from v5.eval.metric_v1 import metric_v1

root = sys.argv[1]; nb = int(sys.argv[2]) if len(sys.argv) > 2 else 200
B, T, X, EOS = 64, 2048, 3, 130822
t, out = time.perf_counter(), {}
def lap(name):
    global t
    now = time.perf_counter(); out[name] = round(now - t, 3); t = now

M = C.read_manifests(root); lap("read_manifests")
S = [C.load_shard(m) for m in M]; lap("load_shard x%d" % len(S))
for sh in S:
    if len(sh.doc_starts): np.asarray(sh.tokens[np.concatenate([sh.doc_starts[1:], [len(sh.tokens)]]) - 1])
lap("gate (a): token at every document end")
for sh, m in zip(S, M):
    if m["split"] == "validation": int((np.asarray(sh.tokens) == EOS).sum())
lap("gate (a): EOS count over validation payloads")
for m in M:
    if m["split"] == "validation" or m["shard_id"] in ("ind-hi-fw2-train-000000", "code-rust-train-000000"):
        h = hashlib.sha256()
        with open(os.path.join(m["_root"], m["payload_uri"]), "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
lap("gate (a): sha256 of validation + 2 train payloads")
import pyarrow.parquet as pq
docs = {}
for m in M: docs.setdefault((m["pack_id"], m["split"]), set()).update(pq.read_table(os.path.join(m["_root"], m["sample_metadata_uri"]), columns=["doc_id"]).column("doc_id").to_pylist())
lap("gate (b): doc_id sets")
built = C.build_weights(M); lap("build_weights")
tr = [s for s, m in zip(S, M) if m["split"] == "train"]
L = V5Loader(tr, built["weights"], B, T, X, seed=1234, max_epochs=3.0); lap("V5Loader()")
for n in range(nb): L.get_batch(n)
lap(f"get_batch x{nb} (B {B}, T {T}, extra {X})")
mb = C.max_budget(built, 3.0, seq_len=T, extra=X); L.check_repeats(int(mb * 0.999 // (B * T))); lap(f"check_repeats at max budget ({int(mb * 0.999 // (B * T)):,} batches)")
V = 131072
metric_v1(lambda i, tg, v: np.where(v, np.log(V), 0.0), M, window=2048, batch=64, max_docs_per_shard=200); lap("metric_v1, 200 docs per validation shard")
tot = sum(out.values())
print(json.dumps({"shards": len(M), "train_tokens": int(sum(m["token_count"] for m in M if m["split"] == "train")), "seconds": out, "total": round(tot, 2)}, indent=1))
L2 = V5Loader(tr, built["weights"], B, T, X, seed=99, max_epochs=3.0)
pr = cProfile.Profile(); pr.enable()
for n in range(nb): L2.get_batch(n)
pr.disable(); s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(12); print(s.getvalue()[:4000])
