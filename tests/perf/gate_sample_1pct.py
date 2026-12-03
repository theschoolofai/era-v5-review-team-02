"""The lead's gate (tests/gates/test_corpus_v1.py), parts (a), (c) and (d), on TSAI's sample-1pct shards (p1536, 3 Dec: 80 real shards of 36 packs, 10.2M
train tokens). The sample ships no docs.parquet, so (b) (doc_ids) and (e) (metric_v1 needs n_raw_bytes) cannot run on it. It also holds ind-hi-hplt,
which corpus v1 does not stage: its shards are left out, as in corpus v1. Data B's split must be made on these shards, with Data B's own script:
    python -I <lab>/teams/02-data-b/mix/share_split_v2.py --shards-dir <sample>/shards --staged <lab>/teams/02-data-b/mix/staged_corpus_v1_indic.txt \
        --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --total 8 --floor 0.3 --out <split.csv>
    PYTHONPATH=. python tests/perf/gate_sample_1pct.py <sample>/shards <split.csv>
Never commit the sample: it stays outside the repository."""
import hashlib, json, os, sys, time
import numpy as np
from v5.data import corpus_v1 as C
from v5.data.loader import V5Loader, W

D, SPLIT = sys.argv[1], sys.argv[2]
res, t0 = {}, time.time()
M = [m for m in C.read_manifests(D) if m["pack_id"] != "ind-hi-hplt"]                # one tokenizer (p1536) and EOS
# (a)
eos_ok, sha_ok, hashed = True, True, set()
sha_ids = [m["shard_id"] for m in M if m["split"] == "validation"] + ["ind-hi-fw2-train-000000", "code-rust-train-000000"]
for m in M:
    sh = C.load_shard(m)                                                                # header, size, int64 index
    if len(sh.doc_starts):
        eos_ok &= bool((np.asarray(sh.tokens[np.concatenate([sh.doc_starts[1:], [len(sh.tokens)]]) - 1]) == C.EOS).all())
    eos_ok &= int((np.asarray(sh.tokens) == C.EOS).sum()) == len(sh.doc_starts)          # every shard here: EOS only at document ends
    if m["shard_id"] in sha_ids:
        with open(os.path.join(m["_root"], m["payload_uri"]), "rb") as f: sha_ok &= hashlib.sha256(f.read()).hexdigest() == m["payload_sha256"]
        hashed.add(m["shard_id"])
res.update(a_shards=len(M), a_packs=len({m["pack_id"] for m in M}), a_every_doc_ends_with_eos_and_nowhere_else=eos_ok, a_sha256_checked=len(hashed),
           a_sha256_ok=sha_ok, a_sha256_not_found=sorted(set(sha_ids) - hashed))
try:
    C.build_weights(M); res["pinned_corpus_v1_split"] = "accepted"
except ValueError as e:
    res["pinned_corpus_v1_split"] = "refused (made on other shards): " + str(e).split(": ", 1)[1][:160]
built = C.build_weights(M, indic_split=SPLIT); wts = built["weights"]
res["indic_units"] = sum(round(v * W) for g, v in wts.items() if g.startswith("indic:"))
# (c)
SH = [s for s in C.load_shards(D, split="train") if s.manifest["pack_id"] != "ind-hi-hplt"]
L1, L2 = (V5Loader(SH, wts, 64, 2048, 3, seed=1234, max_epochs=3.0) for _ in range(2))
h1, h2, share_ok, grp_ok, ind_rows = [], [], True, True, []
for n in range(200):
    b1, b2 = L1.get_batch(n), L2.get_batch(n); h1.append(b1.hash); h2.append(b2.hash)
    cnt = {g: b1.group.count(g) for g in L1.groups}; ir = sum(v for g, v in cnt.items() if g.startswith("indic:")); ind_rows.append(ir)
    share_ok &= abs(ir - 64 * 0.08) <= 1.0; grp_ok &= all(abs(cnt[g] - 64 * wts[g]) <= 1.0 for g in L1.groups)
res.update(c_two_loaders_identical=h1 == h2, c_indic_rows_per_batch_min_max=[min(ind_rows), max(ind_rows)], c_indic_share_every_batch_within_1_row=share_ok,
           c_every_group_within_1_row=grp_ok)
# (d) in loader rows; and the token_count budget, which counts every shard's partial last chunk
tpb = 64 * 2048; mb = C.max_budget(built, 3.0, seq_len=2048, extra=3); L1.check_repeats(int(mb * 0.999 // tpb))
try:
    L1.check_repeats(int(mb * 1.01 // tpb)); res["d_raises_above_cap"] = False
except ValueError:
    res["d_raises_above_cap"] = True
mt = C.max_budget(built, 3.0)
try:
    L1.check_repeats(int(mt // tpb)); res["d_token_count_budget"] = f"{int(mt):,} tokens ({int(mt // tpb)} batches): check_repeats passes"
except ValueError:
    res["d_token_count_budget"] = f"{int(mt):,} tokens ({int(mt // tpb)} batches): check_repeats refuses it"
res["d_max_budget_in_loader_rows"] = f"{int(mb):,} tokens ({int(mb // tpb)} batches)"
res["seconds"] = round(time.time() - t0, 1)
print(json.dumps(res, indent=1))
ok = (eos_ok and sha_ok and not res["a_sha256_not_found"] and res["indic_units"] == 800 and h1 == h2 and share_ok and grp_ok and res["d_raises_above_cap"])
print("SAMPLE_1PCT_GATE_PARTS_PASS" if ok else "SAMPLE_1PCT_GATE_PARTS_FAIL")
sys.exit(0 if ok else 1)
