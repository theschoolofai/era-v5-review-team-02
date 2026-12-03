"""Gate (the lead 30 Nov): the v5prod loader on the REAL corpus-v1 shards (read only, memmap; nothing copied or written next to them).
(a) shard-v1 reads: every manifest of the frozen p1536 tokenizer and EOS (read_manifests); every header (magic, version, token count), payload size and index; sha256 of every validation payload and of one Indic and one code train payload;
    every document of every shard ends with EOS; the validation shards hold exactly one EOS per document.
(b) splits: shard ids by split are disjoint; doc_ids of train and validation are disjoint in every pack and across packs; the train loader holds only train shards.
(c) 200 batches (B 64, T 2048, extra 3, seed 1234, weights from corpus_v1.build_weights): two fresh loaders give identical batch hashes; the digest of the 200 hashes equals the
    golden file (written on the first run); Indic rows are within 1 of 8% of B in EVERY batch, every group within 1 row of its share, translated sangraha-s only inside Indic.
(d) repeat caps: check_repeats at the largest budget with no pack over 3 repeats (counted in the loader's rows of T, seq_len=2048 extra=3) passes; 1% above it raises before step 0.
(e) metric_v1: a uniform model over V gives exactly n_targets x log2(V) / n_raw_bytes per lane (the plumbing: bytes, targets, pooling); every lane has validation documents."""
import os, sys, json, hashlib, time
import numpy as np
sys.path.insert(0, os.path.expandvars("$V5_ROOT"))
from v5.data import corpus_v1 as C
from v5.data.loader import V5Loader
from v5.eval.metric_v1 import metric_v1
GOLD = os.path.expandvars("$V5_ROOT/tests/gates/golden_corpus_v1_200.json")
res, ok = {}, True; t0 = time.time()
M = C.read_manifests(); EOS = 130822
# (a)
hdr_ok, eos_ok, sha_ok, n_docs, hashed = True, True, True, 0, set()
sha_ids = [m["shard_id"] for m in M if m["split"] == "validation"] + ["ind-hi-fw2-train-000000", "code-rust-train-000000"]
for m in M:
    sh = C.load_shard(m)                                               # raises on header / size / index mismatch
    if len(sh.doc_starts):                                             # an empty shard has no document end (was: index -1 of an empty array)
        ends = np.asarray(sh.tokens[np.concatenate([sh.doc_starts[1:], [len(sh.tokens)]]) - 1])
        eos_ok &= bool((ends == EOS).all())
    n_docs += len(sh.doc_starts)
    if m["split"] == "validation":
        eos_ok &= int((np.asarray(sh.tokens) == EOS).sum()) == len(sh.doc_starts)
    if m["shard_id"] in sha_ids:
        h = hashlib.sha256(); p = os.path.join(m["_root"], m["payload_uri"])
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
        sha_ok &= h.hexdigest() == m["payload_sha256"]; hashed.add(m["shard_id"])
res["a_manifests"] = len(M); res["a_documents"] = n_docs; res["a_headers_sizes_index_ok"] = hdr_ok; res["a_every_doc_ends_with_eos"] = eos_ok
res["a_sha256_checked"] = len(hashed); res["a_sha256_not_found"] = sorted(set(sha_ids) - hashed); res["a_sha256_ok"] = sha_ok   # was len(sha_ids): named, not hashed
# (b)
import pyarrow.parquet as pq
tr_ids = {m["shard_id"] for m in M if m["split"] == "train"}; va_ids = {m["shard_id"] for m in M if m["split"] == "validation"}
docs = {}
for m in M:
    d = pq.read_table(os.path.join(m["_root"], m["sample_metadata_uri"]), columns=["doc_id"]).column("doc_id").to_pylist()
    docs.setdefault((m["pack_id"], m["split"]), set()).update(d)
overlap = {p: len(docs[(p, "train")] & docs.get((p, "validation"), set())) for p, s in docs if s == "train"}
res["b_shard_ids_disjoint"] = not (tr_ids & va_ids); res["b_doc_id_overlap_per_pack"] = sum(overlap.values()); res["b_packs_with_validation"] = sum(1 for p in overlap if (p, "validation") in docs)
va_all = set().union(*[v for (p, s), v in docs.items() if s == "validation"])     # Data A's dedup rule 0 removes train copies of held-out docs ACROSS packs
res["b_doc_id_overlap_across_packs"] = sum(len(v & va_all) for (p, s), v in docs.items() if s == "train")
built = C.build_weights(M); wts = built["weights"]; res["weights_assumptions"] = built["assumptions"]
SH = C.load_shards(split="train")
mk = lambda: V5Loader(SH, wts, 64, 2048, 3, seed=1234, max_epochs=3.0)
L1, L2 = mk(), mk()
res["b_train_loader_only_train"] = all(s.split == "train" for g in L1.groups for s in L1.shards[g])
# (c)
h1, h2, share_ok, grp_ok, trans_ok, ind_rows = [], [], True, True, True, []
for n in range(200):
    b1 = L1.get_batch(n); b2 = L2.get_batch(n); h1.append(b1.hash); h2.append(b2.hash)
    cnt = {g: b1.group.count(g) for g in L1.groups}
    ir = sum(v for g, v in cnt.items() if g.startswith("indic:")); ind_rows.append(ir)
    share_ok &= abs(ir - 64 * 0.08) <= 1.0
    grp_ok &= all(abs(cnt[g] - 64 * wts[g]) <= 1.0 for g in L1.groups)
    trans_ok &= all(g.startswith("indic:") for g in cnt if "sangraha-s" in g)
    if n == 0: res["c_batch0_shape"] = list(b1.tokens.shape)
dig = hashlib.sha256("".join(h1).encode()).hexdigest()
res["c_two_loaders_identical"] = h1 == h2; res["c_digest_200"] = dig
res["c_indic_rows_per_batch_min_max"] = [min(ind_rows), max(ind_rows)]; res["c_indic_share_every_batch_within_1_row"] = share_ok
res["c_every_group_within_1_row"] = grp_ok; res["c_translated_only_inside_indic"] = trans_ok
if not os.path.exists(GOLD): json.dump({"digest_200": dig, "B": 64, "T": 2048, "extra": 3, "seed": 1234}, open(GOLD, "w")); res["c_golden"] = "written"
else: res["c_golden"] = "match" if json.load(open(GOLD))["digest_200"] == dig else "MISMATCH"
# (d)
mb = C.max_budget(built, 3.0, seq_len=2048, extra=3); toks_per_batch = 64 * 2048      # the loader's rows: partial last chunks are not data
L1.check_repeats(int(mb * 0.999 // toks_per_batch)); res["d_ok_at_max_budget_B"] = round(mb / 1e9, 3); res["d_max_budget_by_token_count_B"] = round(C.max_budget(built, 3.0) / 1e9, 3)
try:
    L1.check_repeats(int(mb * 1.01 // toks_per_batch)); res["d_raises_above_cap"] = False
except ValueError:
    res["d_raises_above_cap"] = True
res["d_epochs_per_lane_at_5B"] = {k: round(v, 3) for k, v in C.epochs_at(5e9, built, seq_len=2048, extra=3)["per_lane"].items()}
res["d_epochs_per_lane_at_max_budget"] = {k: round(v, 3) for k, v in C.epochs_at(mb, built, seq_len=2048, extra=3)["per_lane"].items()}
# (e)
V = 131072
uni = lambda inp, tgt, val: np.where(val, np.log(V), 0.0)
R = metric_v1(uni, M, window=2048, batch=64, max_docs_per_shard=200)
exact = {l: R["tokens"][l] * np.log2(V) / R["bytes"][l] for l in R["per_lane"]}
res["e_lanes"] = sorted(R["per_lane"]); res["e_uniform_max_abs_err"] = max(abs(R["per_lane"][l] - exact[l]) for l in exact)
res["e_docs_per_lane"] = R["docs"]; res["e_uniform_bpb_per_lane"] = {l: round(v, 4) for l, v in R["per_lane"].items()}
res["seconds"] = round(time.time() - t0, 1)
print(json.dumps(res, indent=1))
ok = (res["a_every_doc_ends_with_eos"] and res["a_sha256_ok"] and not res["a_sha256_not_found"] and res["b_shard_ids_disjoint"] and res["b_doc_id_overlap_per_pack"] == 0
      and res["b_doc_id_overlap_across_packs"] == 0 and res["b_train_loader_only_train"]
      and res["c_two_loaders_identical"] and res["c_golden"] in ("written", "match") and share_ok and grp_ok and trans_ok and res["d_raises_above_cap"]
      and res["e_uniform_max_abs_err"] < 1e-9 and len(res["e_lanes"]) == 6)
print("CORPUS_V1_GATES_PASS" if ok else "CORPUS_V1_GATES_FAIL")


def test_corpus_v1_gates():          # under pytest the gate runs at collection (module level); this turns a FAIL into a failed test (was: "no tests ran")
    assert ok, "CORPUS_V1_GATES_FAIL"


if __name__ == "__main__":
    sys.exit(0 if ok else 1)         # was: exit code 0 on CORPUS_V1_GATES_FAIL
