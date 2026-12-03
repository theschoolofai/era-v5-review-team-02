"""Write a corpus-v1-shaped SYNTHETIC corpus (random token ids in shard-v1 files) so that tests/gates/test_corpus_v1.py runs without the real shards and
the reader and loader can be profiled. The Indic packs get their real corpus-v1 docs and tokens per split (tests/gates/corpus_v1_packs.csv), so Data B's
split (v5/data/indic_share_v2@3d506002.csv) matches them; the other lanes are scaled by --other-scale (default 0.01; 1 = the real 3.6B train tokens, 14.5 GB).
Shards roll over at 2^26 tokens as shard_writer.py does (a document is never split): 70 train + 33 validation shards at --other-scale 1. Default size 2.9 GB.
numpy + pyarrow only. Example (bash):
    python -I tests/perf/synth_corpus_v1.py --out <dir>
    mkdir -p <root>/tests/gates && V5_CORPUS_V1=<dir> V5_ROOT=<root> PYTHONPATH=. python tests/gates/test_corpus_v1.py     # <root> gets the golden file
--leak N: the first N validation doc_ids of ind-ta-sangraha-v also name train docs of ind-ta-fw2 (a cross-pack train/validation leak at the doc_id level)."""
import argparse, csv, hashlib, json, os
import numpy as np

EOS, MAGIC, VERSION, SHARD_TOKENS, SPECIAL_FROM = 130822, 20261025, 2, 1 << 26, 130725      # ids 130,725 and up are special; only EOS is in a shard
P1536 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"   # the frozen tokenizer's sha256, which read_manifests pins: the ids are random, the
                                                                             # manifests say "dataset_version": "synthetic"
PACKS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gates", "corpus_v1_packs.csv")


def doc_id(pack, split, i):
    return hashlib.blake2b(f"{pack}:{split}:{i}".encode(), digest_size=8).hexdigest()


def doc_lengths(rng, docs, tokens):
    """`docs` lengths of at least 2 (a token and its EOS) that sum to `tokens`, exponential-like spread."""
    x = rng.exponential(size=docs); x *= (tokens - 2 * docs) / x.sum()
    n = np.floor(x).astype(np.int64); n[np.argsort(n - x)[: int(tokens - 2 * docs - n.sum())]] += 1
    return n + 2


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def write_pack(out, rng, pack, lane, lang, split, docs, tokens, leak_ids=()):
    import pyarrow as pa, pyarrow.parquet as pq
    if docs == 0: return []
    lens = doc_lengths(rng, docs, tokens); cut, acc = [0], 0
    for i, n in enumerate(lens.tolist()):                          # roll over at 2^26 tokens with the doc that does not fit
        if acc and acc + n > SHARD_TOKENS: cut.append(i); acc = 0
        acc += n
    cut.append(len(lens)); made = []
    for k in range(len(cut) - 1):
        sid = f"{pack}-{split}-{k:06d}"; L = lens[cut[k]:cut[k + 1]]; n = int(L.sum()); ends = np.cumsum(L)
        tok = rng.integers(0, SPECIAL_FROM, size=n, dtype=np.uint32); tok[ends - 1] = EOS
        hdr = np.zeros(256, dtype="<i4"); hdr[:3] = (MAGIC, VERSION, n)
        with open(os.path.join(out, sid + ".bin"), "wb") as f: f.write(hdr.tobytes()); f.write(tok.astype("<u4", copy=False).tobytes())
        np.save(os.path.join(out, sid + ".idx.npy"), np.concatenate([[0], ends]).astype(np.int64))
        ids = [doc_id(pack, split, i) for i in range(cut[k], cut[k + 1])]
        for j, x in enumerate(leak_ids if k == 0 else ()): ids[j] = x
        nb = (L * 3).astype(np.int64)
        pq.write_table(pa.table({"doc_id": pa.array(ids, type=pa.string()), "input_part": pa.array([0] * len(L), type=pa.int64()),
                                 "input_row": pa.array(np.arange(cut[k], cut[k + 1]), type=pa.int64()), "n_tokens": pa.array(L, type=pa.int64()),
                                 "n_chars": pa.array(L * 2, type=pa.int64()), "n_bytes": pa.array(nb, type=pa.int64()), "n_raw_bytes": pa.array(nb, type=pa.int64()),
                                 "lang_label": pa.array([lang] * len(L), type=pa.string())}), os.path.join(out, sid + ".docs.parquet"))
        m = {"schema_version": "shard-v1", "dataset_version": "synthetic", "shard_id": sid, "format": "shard-v1-bin", "token_dtype": "uint32",
             "payload_uri": sid + ".bin", "payload_sha256": sha256_file(os.path.join(out, sid + ".bin")), "payload_bytes": 1024 + 4 * n,
             "index_uri": sid + ".idx.npy", "index_sha256": sha256_file(os.path.join(out, sid + ".idx.npy")), "doc_count": int(len(L)), "token_count": n,
             "eos_token_id": EOS, "tokenizer_sha256": P1536, "pack_id": pack, "language": lang, "domain": lane, "capability_lane": lane, "split": split,
             "sample_metadata_uri": sid + ".docs.parquet", "sample_metadata_sha256": sha256_file(os.path.join(out, sid + ".docs.parquet"))}
        with open(os.path.join(out, sid + ".json"), "w", encoding="utf-8") as f: json.dump(m, f, indent=1)
        made.append((sid, n))
    return made


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--other-scale", type=float, default=0.01)
    ap.add_argument("--indic-scale", type=float, default=1.0, help="below 1 the Indic packs no longer match Data B's split: build_weights then refuses it")
    ap.add_argument("--leak", type=int, default=0); ap.add_argument("--seed", type=int, default=20261203)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if any(f.endswith(".json") for f in os.listdir(a.out)): raise SystemExit(f"{a.out} already holds manifests: give an empty folder")
    rng = np.random.default_rng(a.seed); tot = {"train": 0, "validation": 0}; shards = 0
    with open(PACKS, newline="", encoding="utf-8") as f: rows = list(csv.DictReader(f))
    for r in rows:
        s = a.indic_scale if r["capability_lane"] == "indic" else a.other_scale
        for split in ("train", "validation"):
            docs = max(1, round(int(r[f"{split}_docs"]) * s)); tokens = max(2 * docs, round(int(r[f"{split}_tokens"]) * s))
            leak = [doc_id("ind-ta-sangraha-v", "validation", i) for i in range(a.leak)] if (r["pack_id"], split) == ("ind-ta-fw2", "train") else ()
            made = write_pack(a.out, rng, r["pack_id"], r["capability_lane"], r["language"], split, docs, tokens, leak)
            tot[split] += sum(n for _, n in made); shards += len(made)
    print(json.dumps({"out": a.out, "shards": shards, "train_tokens": tot["train"], "validation_tokens": tot["validation"], "leak": a.leak}))


if __name__ == "__main__":
    main()
