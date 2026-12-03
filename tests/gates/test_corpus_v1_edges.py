"""Edge cases of v5/data/corpus_v1.py (Team 2 review) on tiny shard-v1 files written here, and on the corpus-v1 train token counts (manifest metadata only).
CPU, numpy + pyarrow, no real shard, no torch. Run: PYTHONPATH=. python -m pytest -q tests/gates/test_corpus_v1_edges.py   (or: PYTHONPATH=. python tests/gates/test_corpus_v1_edges.py)
Covers: empty shard, one-document shard, the largest token id, a truncated or wrong payload or index, shards of another tokenizer, nulls in n_raw_bytes, a pack with no train token,
the Indic share after rounding (exactly 800 of 10,000), a split made on other shards, lane_weights, the partial last chunk of every shard (max_budget against
the loader's check_repeats), and a second process (same weights and batches under another PYTHONHASHSEED; a pickled shard does not carry its payload)."""
import contextlib, csv, gc, hashlib, json, math, os, pickle, random, shutil, subprocess, sys, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from v5.data import corpus_v1 as C
from v5.data.loader import V5Loader, W

EOS = 130822
P1536 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"     # tokenizer.json sha256, frozen at Gate 3 (shard_format_v1.md)
C3 = "15468e66457b43af79f695cbe585c0d03e3cfe7a4a5d04d189dd3c6b9f02ddc3"        # the tokenizer of the sample-v0 shards (teams/01-data-a/shards/sample/)

# corpus_v1_packs.csv: corpus-v1 docs and tokens per pack and split (lab main, teams/01-data-a/supply/corpus_v1_tokens.csv) with each pack's lane and
# language (the D3 freeze's pack table, jobs/logs/2026-11-30-d3-corpus-v1/freeze_corpus_v1.json). Counts only, public.
PACKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus_v1_packs.csv")


def corpus_v1_manifests():
    """One train manifest per corpus-v1 pack (build_weights reads only split, pack_id, capability_lane, language and token_count)."""
    with open(PACKS, newline="", encoding="utf-8") as f:
        return [{"split": "train", "pack_id": r["pack_id"], "capability_lane": r["capability_lane"], "language": r["language"],
                 "token_count": int(r["train_tokens"])} for r in csv.DictReader(f)]


@contextlib.contextmanager
def raises(exc, *needles):
    try:
        yield
    except exc as e:
        for s in needles: assert s in str(e), f"{s!r} not in {str(e)!r}"
    else:
        raise AssertionError(f"{exc.__name__} not raised")


def units(built):
    return {g: round(v * W) for g, v in built["weights"].items()}


def write_split(path, manifests, total_pct=8.0, floor_pct=0.3, langs_without_shard=()):
    """Data B's v2 rule (share_split_v2.py): every language floor_pct points, the rest by train tokens (translated included). Same columns as v2."""
    tok, packs = {}, {}
    for m in manifests:
        if m["split"] == "train" and m["capability_lane"] == "indic":
            tok[m["language"]] = tok.get(m["language"], 0) + int(m["token_count"]); packs.setdefault(m["language"], set()).add(m["pack_id"])
    langs = sorted(set(tok) | set(langs_without_shard)); s = sum(tok.values()); rest = total_pct - floor_pct * len(langs)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["lang", "packs", "native_tokens", "share_of_batch_pct_unrounded", "staged_without_shard"])
        for l in langs:
            wr.writerow([l, " ".join(sorted(packs.get(l, []))) or "no shard", tok.get(l, 0), f"{floor_pct + rest * tok.get(l, 0) / s:.6f}",
                         f"ind-{l}-fw2" if l in langs_without_shard else ""])
    return path


def write_shard(root, pack, split="train", docs=((5, 6),), num=0, lane=None, lang=None, raw=None, idx=None, idx_dtype=np.int64, header=None, token_count=None,
                tokenizer=P1536, eos=EOS):
    """One shard-v1 shard (5 files, as shard_writer.py lays them out) in `root`: every doc gets its EOS. Returns its manifest as read_manifests gives it."""
    import pyarrow as pa, pyarrow.parquet as pq
    lane = lane or ("indic" if pack.startswith("ind-") else pack.split("-")[0]); lang = lang or (pack.split("-")[1] if pack.startswith("ind-") else "en")
    sid = f"{pack}-{split}-{num:06d}"; root = os.fspath(root)
    toks = [t for d in docs for t in list(d) + [EOS]]; n = len(toks)
    starts = np.cumsum([0] + [len(d) + 1 for d in docs]) if idx is None else np.asarray(idx)
    hdr = np.zeros(256, dtype="<i4"); hdr[:3] = header or (C.MAGIC, C.VERSION, n)
    with open(os.path.join(root, sid + ".bin"), "wb") as f:
        f.write(hdr.tobytes()); f.write(np.asarray(toks, dtype=np.uint64).astype("<u4").tobytes())
    np.save(os.path.join(root, sid + ".idx.npy"), starts.astype(idx_dtype))
    ids = [hashlib.sha256(f"{sid}:{i}".encode()).hexdigest()[:16] for i in range(len(docs))]
    nraw = raw if raw is not None else pa.array([3 * (len(d) + 1) for d in docs], type=pa.int64())
    pq.write_table(pa.table({"doc_id": pa.array(ids, type=pa.string()), "n_tokens": pa.array([len(d) + 1 for d in docs], type=pa.int64()), "n_raw_bytes": nraw}),
                   os.path.join(root, sid + ".docs.parquet"))
    m = {"schema_version": "shard-v1", "shard_id": sid, "pack_id": pack, "language": lang, "capability_lane": lane, "split": split,
         "token_count": n if token_count is None else token_count, "doc_count": len(docs), "eos_token_id": eos, "tokenizer_sha256": tokenizer,
         "payload_uri": sid + ".bin", "index_uri": sid + ".idx.npy", "sample_metadata_uri": sid + ".docs.parquet"}
    with open(os.path.join(root, sid + ".json"), "w", encoding="utf-8") as f: json.dump(m, f)
    return dict(m, _root=root)


# ---- weights on the corpus-v1 numbers ------------------------------------------------------------------------------------------------------------------

def test_indic_is_exactly_800_units_on_corpus_v1_with_the_final_split():
    b = C.build_weights(corpus_v1_manifests())                       # default: Data B v2 final (3d506002); main raised here: Indic 799 units
    u = units(b); ls = C.read_indic_split()
    assert sum(u.values()) == W and sum(v for g, v in u.items() if g.startswith("indic:")) == 800
    lang_units = {}
    for m in corpus_v1_manifests():
        if m["capability_lane"] == "indic": lang_units[m["language"]] = lang_units.get(m["language"], 0) + u["indic:" + m["pack_id"]]
    assert all(abs(lang_units[l] - ls[l] * W) < 1 for l in ls), lang_units          # every language within 1 unit of Data B's share
    assert lang_units == {"hi": 124, "gu": 83, "bn": 77, "ml": 76, "mr": 76, "or": 76, "kn": 74, "ta": 73, "te": 73, "sa": 68}


def test_rounding_is_exact_level_by_level_on_random_corpora(tmp_path):
    rng = random.Random(1234)
    for t in range(150):
        M = [dict(m, token_count=max(1000, int(m["token_count"] * rng.uniform(0.5, 1.5)))) for m in corpus_v1_manifests()]
        b = C.build_weights(M, indic_split=write_split(os.path.join(os.fspath(tmp_path), "split.csv"), M))
        u = units(b); exact_lane = {}; got_lane = {}
        for m in M:
            g = f"{m['capability_lane']}:{m['pack_id']}"; key = m["language"] if m["capability_lane"] == "indic" else m["capability_lane"]
            got_lane[key] = got_lane.get(key, 0) + u[g]
        for l, s in b["lane_share"].items(): exact_lane[l] = s * W
        for l, s in b["lang_share"].items(): exact_lane[l] = s / sum(b["lang_share"].values()) * 800
        assert sum(u.values()) == W and sum(v for g, v in u.items() if g.startswith("indic:")) == 800, t
        assert all(abs(got_lane[k] - exact_lane[k]) < 1 for k in exact_lane), (t, {k: (got_lane[k], exact_lane[k]) for k in exact_lane})


def test_a_split_made_on_other_shards_is_refused(tmp_path):
    M = corpus_v1_manifests(); tmp = os.fspath(tmp_path)
    old = [m for m in M if m["pack_id"] not in ("ind-ta-fw2", "ind-ta-sangraha-s", "ind-ml-fw2", "ind-or-fw2")]   # the interim file: 17 of 21 packs
    stale = write_split(os.path.join(tmp, "stale.csv"), old, langs_without_shard=("ml", "or"))
    with raises(ValueError, "was not made on these train shards", "ta: split counted ind-ta-sangraha-v", "corpus has ind-ta-fw2"):
        C.build_weights(M, indic_split=stale)
    b = C.build_weights(M, indic_split=stale, strict_split=False)                 # runs, and says so
    assert any(a.startswith("STALE INDIC SPLIT") for a in b["assumptions"])
    assert C.split_mismatch(C.read_indic_split_rows(C.INDIC_SPLIT_V2), {}, {}) != []


def test_the_pinned_split_follows_its_rule_and_the_corpus():
    rows = C.read_indic_split_rows()
    tok = {}
    for m in corpus_v1_manifests():
        if m["capability_lane"] == "indic": tok[m["language"]] = tok.get(m["language"], 0) + m["token_count"]
    s = sum(int(r["native_tokens"]) for r in rows)
    assert len(rows) == 10 and s == 713181479 and sum(len(r["packs"].split()) for r in rows) == 21
    for r in rows:
        assert int(r["native_tokens"]) == tok[r["lang"]] and not r["staged_without_shard"]
        assert abs(float(r["share_of_batch_pct_unrounded"]) - (0.3 + 5.0 * int(r["native_tokens"]) / s)) <= 6e-7      # 0.3 points + 5.0 by tokens
        assert r["share_of_native_tokens"] == f"{100 * int(r['native_tokens']) / s:.2f}%"
        trans = sum(t for p, t in ((m["pack_id"], m["token_count"]) for m in corpus_v1_manifests()) if p in r["packs"].split() and p.endswith("-sangraha-s"))
        assert int(r["translated_tokens"]) == trans
    assert abs(math.fsum(float(r["share_of_batch_pct"]) for r in rows) - 8.0) < 1e-9          # the 2-decimal column: largest remainder, sums to 8.00


def test_read_indic_split_refuses_nan_a_language_twice_and_another_total(tmp_path):
    tmp = os.fspath(tmp_path)
    def split(lines):
        p = os.path.join(tmp, "s.csv")
        with open(p, "w", encoding="utf-8") as f: f.write("lang,share_of_batch_pct_unrounded\n" + "\n".join(lines) + "\n")
        return p
    with raises(ValueError, "share 'nan'"): C.read_indic_split(split(["hi,nan", "ta,8.0"]))     # main: NaN passed (abs(nan - 0.08) > 1e-6 is False)
    with raises(ValueError, "twice"): C.read_indic_split(split(["ta,4.0", "ta,4.0"]))
    with raises(ValueError, "sum to"): C.read_indic_split(split(["ta,8.0"]), total=0.10)
    assert C.read_indic_split(split(["ta,10.0"]), total=0.10) == {"ta": 0.10}


def test_lane_weights_must_name_exactly_the_other_lanes():
    M = corpus_v1_manifests(); lanes = {"code": 0.5, "code-adjacent": 0.1, "english": 0.25, "math": 0.1, "science": 0.05}
    b = C.build_weights(M, lane_weights=lanes)
    assert abs(b["lane_share"]["code"] - 0.46) < 1e-12 and not any(a.startswith("PLACEHOLDER") for a in b["assumptions"])
    with raises(ValueError, "exactly the non-Indic lanes"): C.build_weights(M, lane_weights=dict(lanes, indic=0.08))   # main: "Indic share after rounding 0.0859"
    with raises(ValueError, "exactly the non-Indic lanes"): C.build_weights(M, lane_weights={"code": 1.0})            # main: KeyError 'code-adjacent'
    with raises(ValueError, "finite"): C.build_weights(M, lane_weights=dict(lanes, math=float("nan")))


def test_a_pack_with_no_train_token_or_in_two_lanes_is_refused():
    M = corpus_v1_manifests()
    zero = [dict(m, token_count=0) if m["pack_id"] == "ind-ml-fw2" else m for m in M]
    with raises(ValueError, "no train token", "ind-ml-fw2"): C.build_weights(zero, strict_split=False)   # main: ZeroDivisionError
    two = M + [dict(M[0], capability_lane="code")]
    with raises(ValueError, "two lanes"): C.build_weights(two)


# ---- shard files ---------------------------------------------------------------------------------------------------------------------------------------

def test_read_manifests_missing_empty_and_duplicate(tmp_path):
    tmp = os.fspath(tmp_path)
    with raises(FileNotFoundError, "V5_CORPUS_V1"): C.read_manifests(os.path.join(tmp, "$V5_LAB", "shards"))   # main: [] and no error
    with raises(ValueError, "no shard-v1 manifest"): C.read_manifests(tmp)
    m = write_shard(tmp, "ind-ta-fw2")
    with open(os.path.join(tmp, "shards_summary.json"), "w") as f: f.write("{}")
    with open(os.path.join(tmp, m["shard_id"] + ".quality_report.json"), "w") as f: f.write("{}")
    assert [x["shard_id"] for x in C.read_manifests(tmp)] == [m["shard_id"]]
    with open(os.path.join(tmp, "copy.json"), "w") as f: json.dump({k: v for k, v in m.items() if k != "_root"}, f)
    with raises(ValueError, "twice"): C.read_manifests(tmp)


def test_shards_of_another_tokenizer_are_refused(tmp_path):
    a, b, c = (os.path.join(os.fspath(tmp_path), x) for x in "abc")
    for x in (a, b, c): os.mkdir(x)
    write_shard(a, "ind-ta-fw2"); write_shard(a, "code-go", tokenizer=C3)        # one C3 shard among p1536 ones, same EOS id: main reads, weights and loads both
    with raises(ValueError, "e.g. code-go-train-000000", "e.g. ind-ta-fw2-train-000000"): C.read_manifests(a)
    with raises(ValueError, "e.g. code-go-train-000000"): C.read_manifests(a, tokenizer_sha256=None)          # two tokenizers: refused even with no pin
    write_shard(b, "code-go", tokenizer=C3)                                       # only C3: refused by the pin, read with tokenizer_sha256=None
    with raises(ValueError, "expected only tokenizer " + P1536): C.read_manifests(b)
    assert [m["tokenizer_sha256"] for m in C.read_manifests(b, tokenizer_sha256=None)] == [C3]
    write_shard(c, "code-go", eos=0)                                              # the frozen tokenizer with another EOS id in the manifest
    with raises(ValueError, "EOS 0"): C.read_manifests(c)
    assert (C.TOKENIZER_SHA256, C.EOS) == (P1536, EOS)


def test_load_shard_refuses_a_short_or_wrong_payload_and_index(tmp_path):
    tmp = os.fspath(tmp_path)
    good = write_shard(tmp, "ind-ta-fw2", docs=[(1, 2, 3), (4,)])
    sh = C.load_shard(good)
    assert sh.tokens.dtype == np.dtype("<u4") and isinstance(sh.tokens, np.memmap) and sh.tokens.tolist() == [1, 2, 3, EOS, 4, EOS]
    assert sh.doc_starts.dtype == np.int64 and sh.doc_starts.tolist() == [0, 4] and sh.group == "indic:ind-ta-fw2"
    with open(os.path.join(tmp, "cut.bin"), "wb") as f: f.write(np.array([C.MAGIC, C.VERSION], dtype="<i4").tobytes())   # cut inside the header
    with raises(ValueError, "payload size 8"): C.load_shard(dict(good, payload_uri="cut.bin"))     # main: IndexError on hdr[2]
    with raises(ValueError, "payload size"): C.load_shard(dict(good, token_count=7))
    with raises(ValueError, "header"): C.load_shard(write_shard(tmp, "ind-ta-fw2", num=1, header=(1, C.VERSION, 2)))
    with raises(ValueError, "index"): C.load_shard(write_shard(tmp, "ind-ta-fw2", num=2, idx_dtype=np.int32))      # main: silent copy to int64
    with raises(ValueError, "index"): C.load_shard(write_shard(tmp, "ind-ta-fw2", num=3, idx=[0, 2]))
    with raises(ValueError, "index"): C.load_shard(write_shard(tmp, "ind-ta-fw2", num=4, docs=[(1, 2)], idx=[0, 3, 3]) | {"doc_count": 2})   # empty last doc


def test_empty_shard_one_document_and_a_pack_of_empty_shards(tmp_path):
    tmp = os.fspath(tmp_path)
    e = C.load_shard(write_shard(tmp, "ind-ta-fw2", docs=()))                     # 0 docs, 0 tokens: Data A never writes one, the reader still takes it
    assert len(e.tokens) == 0 and len(e.doc_starts) == 0
    one = C.load_shard(write_shard(tmp, "ind-ta-fw2", num=1, docs=[tuple(range(1, 40))]))
    assert one.doc_starts.tolist() == [0] and len(one.tokens) == 40 and int(one.tokens[-1]) == EOS
    write_shard(tmp, "code-go", docs=[tuple(range(1, 200))] * 2)
    M = C.read_manifests(tmp); split = write_split(os.path.join(tmp, "split.csv"), M)
    b = C.build_weights(M, indic_split=split)
    assert b["train_tokens"]["ind-ta-fw2"] == 40 and b["train_shard_tokens"]["ind-ta-fw2"] == [0, 40]
    bt = V5Loader(C.load_shards(tmp, split="train"), b["weights"], 25, 8, 1, seed=1).get_batch(0)   # the empty shard has 0 rows; Indic rows come from the other
    assert bt.tokens.shape == (25, 9) and sum(g.startswith("indic:") for g in bt.group) == 2
    only_empty = [m for m in M if m["shard_id"] != "ind-ta-fw2-train-000001"]
    with raises(ValueError, "no train token", "ind-ta-fw2"): C.build_weights(only_empty, indic_split=split, strict_split=False)   # main: ZeroDivisionError


def test_the_largest_token_ids_come_back_exactly(tmp_path):
    tmp = os.fspath(tmp_path)
    m = write_shard(tmp, "ind-ta-fw2", docs=[(131071, 2 ** 32 - 1, 0, 130821, 7)])  # top of the vocab, top of uint32 (as stored), 0, last id below EOS
    sh = C.load_shard(m)
    assert sh.tokens.tolist() == [131071, 4294967295, 0, 130821, 7, EOS]
    row = V5Loader([sh], {sh.group: 1.0}, 1, 4, 1).get_batch(0).tokens            # the loader casts to int64: no wrap
    assert row.dtype == np.int64 and row.tolist() == [[131071, 4294967295, 0, 130821, 7]]


def test_raw_bytes_refuses_nulls_and_floats(tmp_path):
    import pyarrow as pa
    tmp = os.fspath(tmp_path)
    ok = write_shard(tmp, "ind-ta-fw2", docs=[(1,), (2, 3)])
    assert C.raw_bytes(ok).dtype == np.int64 and C.raw_bytes(ok).tolist() == [6, 9]
    with raises(ValueError, "1 nulls"):                                            # main: [10, -9223372036854775808]
        C.raw_bytes(write_shard(tmp, "ind-ta-fw2", num=1, docs=[(1,), (2,)], raw=pa.array([10, None], type=pa.int64())))
    with raises(ValueError, "double"):
        C.raw_bytes(write_shard(tmp, "ind-ta-fw2", num=2, docs=[(1,), (2,)], raw=pa.array([10.0, 11.5], type=pa.float64())))


def test_max_budget_with_seq_len_is_the_loaders_repeat_cap(tmp_path):
    tmp = os.fspath(tmp_path); T, extra, B = 16, 1, 8
    rng = np.random.default_rng(7)
    for pack, n in (("ind-ta-fw2", 20), ("ind-ta-sangraha-v", 12), ("code-go", 40), ("en-fineweb-edu", 30)):
        for k in range(n):                                                         # 60-token shards: 3 rows of 16 and a partial last chunk of 12 never read
            write_shard(tmp, pack, num=k, docs=[tuple(rng.integers(1, 1000, 30)), tuple(rng.integers(1, 1000, 28))])
    M = C.read_manifests(tmp); b = C.build_weights(M, indic_split=write_split(os.path.join(tmp, "split.csv"), M))
    L = V5Loader(C.load_shards(tmp, split="train"), b["weights"], B, T, extra, max_epochs=3.0)
    assert all(C.unique_tokens(b, T, extra)[g.split(":", 1)[1]] == L.rows_g[g] * T for g in L.groups)   # exactly the loader's rows
    n = 50; e_new, e_old, e_ld = C.epochs_at(n * B * T, b, T, extra)["per_pack"], C.epochs_at(n * B * T, b)["per_pack"], L.epochs(n)
    for g in L.groups:
        p = g.split(":", 1)[1]
        assert abs(e_new[p] - e_ld[g]) <= 1 / L.rows_g[g] + 1e-12                 # within one row of what the loader counts
        assert abs(e_old[p] / e_new[p] - 48 / 60) < 1e-12                          # main: a fifth too low
    mb_old, mb = C.max_budget(b, 3.0), C.max_budget(b, 3.0, seq_len=T, extra=extra)
    assert abs(mb / mb_old - 48 / 60) < 1e-12
    L.check_repeats(int(mb * 0.98 // (B * T)))                                     # passes below the corrected budget
    with raises(ValueError, "repeats data too often"): L.check_repeats(int(mb * 1.05 // (B * T)) + 1)
    with raises(ValueError, "repeats data too often"): L.check_repeats(int(mb_old * 0.98 // (B * T)))    # main's budget is refused by the loader
    with raises(ValueError, "no full row"): C.max_budget(b, 3.0, seq_len=64, extra=extra)


def test_a_second_process_gets_the_same_weights_and_batches(tmp_path):
    tmp = os.fspath(tmp_path)
    for pack in ("ind-ta-fw2", "ind-hi-fw2", "code-go", "code-rust", "en-fineweb-edu"):
        write_shard(tmp, pack, docs=[tuple(range(1, 200)), tuple(range(5, 90))])
    write_split(os.path.join(tmp, "split.csv"), C.read_manifests(tmp))
    code = ("import sys, json; from v5.data import corpus_v1 as C; from v5.data.loader import V5Loader; r = sys.argv[1]; "
            "b = C.build_weights(C.read_manifests(r), indic_split=r + '/split.csv'); L = V5Loader(C.load_shards(r, split='train'), b['weights'], 25, 16, 1, seed=3); "
            "print(json.dumps([sorted(b['weights'].items()), [L.get_batch(n).hash for n in range(4)]]))")
    out = []
    for seed in ("0", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=ROOT)
        out.append(subprocess.run([sys.executable, "-c", code, tmp], env=env, capture_output=True, text=True, check=True).stdout)
    assert out[0] == out[1]
    b = C.build_weights(C.read_manifests(tmp), indic_split=os.path.join(tmp, "split.csv"))
    L = V5Loader(C.load_shards(tmp, split="train"), b["weights"], 25, 16, 1, seed=3)
    assert json.loads(out[0]) == [[list(x) for x in sorted(b["weights"].items())], [L.get_batch(n).hash for n in range(4)]]


def test_a_pickled_shard_carries_its_manifest_not_its_payload(tmp_path):
    tmp = os.fspath(tmp_path)
    sh = C.load_shard(write_shard(tmp, "ind-ta-fw2", docs=[tuple(range(1, 250_000))] * 4))     # 4 MB payload
    s = pickle.dumps(sh, protocol=pickle.HIGHEST_PROTOCOL)
    assert len(s) < 4096, len(s)                                                   # main: ~4 MB (np.memmap pickles its bytes)
    back = pickle.loads(s)
    assert isinstance(back.tokens, np.memmap) and back.tokens.filename == sh.tokens.filename and np.array_equal(back.tokens, sh.tokens)
    assert np.array_equal(back.doc_starts, sh.doc_starts) and (back.id, back.group, back.split) == (sh.id, sh.group, sh.split)


if __name__ == "__main__":                       # no pytest needed: each test gets a fresh temporary folder
    tests = sorted((k, v) for k, v in globals().items() if k.startswith("test_") and callable(v))
    failed = 0
    for name, fn in tests:
        tmp = tempfile.mkdtemp(prefix="corpus_v1_edges_")
        try:
            fn(tmp) if fn.__code__.co_argcount else fn(); print("PASS", name)
        except Exception as e:
            failed += 1; print("FAIL", name, type(e).__name__, e)
        finally:
            gc.collect(); shutil.rmtree(tmp, ignore_errors=True)
    print(f"{len(tests) - failed} passed, {failed} failed"); sys.exit(1 if failed else 0)
