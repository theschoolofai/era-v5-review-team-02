"""Edge cases of v5/data/corpus_v1.py on small synthetic shard-v1 shards (CPU, no corpus needed; numpy + pyarrow).
Run: PYTHONPATH=. python -m pytest -q tests/gates/test_corpus_v1_edges.py"""
import hashlib, json, os, subprocess, sys
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
import pytest
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from v5.data import corpus_v1 as C
from v5.data.loader import V5Loader

EOS = 130822


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def write_shard(root, sid, pack, lane, lang, split, docs, raw=None):
    """One shard-v1 shard as shard_format_v1.md describes it: header + uint32 tokens, int64 index, docs.parquet, manifest."""
    os.makedirs(root, exist_ok=True)
    toks = np.concatenate([np.asarray(d, dtype="<u4") for d in docs]) if docs else np.zeros(0, "<u4")
    hdr = np.zeros(256, "<i4"); hdr[:3] = [C.MAGIC, C.VERSION, len(toks)]
    with open(os.path.join(root, sid + ".bin"), "wb") as f:
        f.write(hdr.tobytes() + toks.tobytes())
    np.save(os.path.join(root, sid + ".idx.npy"), np.concatenate([[0], np.cumsum([len(d) for d in docs])]).astype(np.int64))
    n = [len(d) for d in docs]
    pq.write_table(pa.table({"doc_id": [f"{sid}-{k}" for k in range(len(docs))], "n_tokens": pa.array(n, pa.int64()),
                             "n_raw_bytes": pa.array(raw if raw is not None else [3 * x for x in n], pa.int64())}),
                   os.path.join(root, sid + ".docs.parquet"))
    m = {"schema_version": "shard-v1", "shard_id": sid, "pack_id": pack, "language": lang, "capability_lane": lane, "split": split,
         "token_count": int(len(toks)), "doc_count": len(docs), "eos_token_id": EOS, "token_dtype": "uint32",
         "payload_uri": sid + ".bin", "payload_sha256": sha(os.path.join(root, sid + ".bin")),
         "index_uri": sid + ".idx.npy", "index_sha256": sha(os.path.join(root, sid + ".idx.npy")),
         "sample_metadata_uri": sid + ".docs.parquet", "sample_metadata_sha256": sha(os.path.join(root, sid + ".docs.parquet"))}
    with open(os.path.join(root, sid + ".json"), "w") as f:
        json.dump(m, f)
    return dict(m, _root=root)


def manifest(pack, lane, lang, tokens):
    return {"split": "train", "pack_id": pack, "capability_lane": lane, "language": lang, "token_count": tokens}


def hi_only_split(tmp_path):
    p = tmp_path / "split.csv"
    p.write_text("lang,share_of_batch_pct_unrounded\nhi,8.0\n")
    return str(p)


# ---- shard reading ----------------------------------------------------------------------------------------------------------------------------------
def test_missing_root_raises(tmp_path):
    with pytest.raises(FileNotFoundError):               # was: [] (an unset V5_CORPUS_V1 read as an empty corpus)
        C.read_manifests(str(tmp_path / "no-such-dir"))


def test_short_payload_names_the_shard(tmp_path):
    m = write_shard(str(tmp_path), "s", "p", "indic", "hi", "train", [[1, 2, EOS]])
    for size in (0, 8):                                   # was: IndexError from the header read
        with open(os.path.join(m["_root"], "s.bin"), "r+b") as f:
            f.truncate(size)
        with pytest.raises(ValueError, match="s: payload size"):
            C.load_shard(m)


def test_index_must_match_its_manifest_sha256(tmp_path):
    m = write_shard(str(tmp_path), "s", "p", "indic", "hi", "train", [[1, 2, EOS], [3, EOS]])
    np.save(os.path.join(m["_root"], "s.idx.npy"), np.array([0, 1, 5], dtype=np.int64))   # same length and end, other cut
    with pytest.raises(ValueError, match="index sha256"):  # was: loaded, documents [0:1] and [1:5]
        C.load_shard(m)


def test_every_document_has_a_token(tmp_path):
    m = write_shard(str(tmp_path), "s", "p", "indic", "hi", "train", [[1, 2, EOS], []])   # index [0, 3, 3]
    with pytest.raises(ValueError, match="increasing"):    # was: loaded with an empty last document
        C.load_shard(m)


def test_raw_bytes_rejects_a_null(tmp_path):
    m = write_shard(str(tmp_path), "s", "p", "indic", "hi", "validation", [[1, EOS], [2, EOS]], raw=[10, None])
    with pytest.raises(ValueError, match="null"):          # was: [10, 0] on arm64 (NaN cast to int64: platform-dependent)
        C.raw_bytes(m)


def test_empty_shard_and_one_token_document(tmp_path):
    e = write_shard(str(tmp_path), "e", "p", "indic", "hi", "train", [])
    s = C.load_shard(e)
    assert len(s.tokens) == 0 and len(s.doc_starts) == 0 and len(C.raw_bytes(e)) == 0
    o = write_shard(str(tmp_path), "o", "p", "indic", "hi", "train", [[EOS]])
    s = C.load_shard(o)
    assert s.tokens.tolist() == [EOS] and s.doc_starts.tolist() == [0] and C.raw_bytes(o).tolist() == [3]


def test_largest_uint32_id_reaches_the_batch_unchanged(tmp_path):
    m = write_shard(str(tmp_path), "s", "p", "indic", "hi", "train", [[2**32 - 1, EOS]])
    s = C.load_shard(m)
    assert s.tokens.dtype == np.dtype("<u4") and s.doc_starts.dtype == np.int64
    b = V5Loader([s], {"indic:p": 1.0}, batch_rows=1, seq_len=1, extra=1).get_batch(0)
    assert b.tokens.dtype == np.int64 and b.tokens.tolist() == [[2**32 - 1, EOS]]   # no int32 wrap to -1


# ---- weights ----------------------------------------------------------------------------------------------------------------------------------------
def test_indic_total_is_exact_after_rounding(tmp_path):
    # 3 equal hi packs: 266.67 units each (remainder .67); 4 code packs: 2299.75, 2299.75, 2299.75, 2300.75 (remainder .75).
    # Joint largest remainder gave the 4 code remainders first and Indic 799 units: "Indic share after rounding 0.0799 != 0.08".
    ms = [manifest(f"ind-hi-p{k}", "indic", "hi", 1000) for k in range(3)]
    ms += [manifest(f"code-c{k}", "code", "code", t) for k, t in enumerate([229975, 229975, 229975, 230075])]
    w = C.build_weights(ms, indic_split=hi_only_split(tmp_path))["weights"]
    units = {k: round(v * C.W) for k, v in w.items()}
    assert sum(v for k, v in units.items() if k.startswith("indic:")) == 800 and sum(units.values()) == C.W


def test_lane_weights_must_name_the_non_indic_lanes(tmp_path):
    ms = [manifest("ind-hi-a", "indic", "hi", 100), manifest("code-a", "code", "code", 500), manifest("web-a", "web", "en", 500)]
    for lw in ({"code": 1.0}, {"code": 0.5, "web": 0.4, "math": 0.1}, {"indic": 0.08, "code": 0.46, "web": 0.46},
               {"code": 0.5, "web": 0.5, "math": 0.0001}):  # was: KeyError, "Indic share after rounding ...", or (last) silently accepted
        with pytest.raises(ValueError, match="lane_weights"):
            C.build_weights(ms, indic_split=hi_only_split(tmp_path), lane_weights=lw)
    w = C.build_weights(ms, indic_split=hi_only_split(tmp_path), lane_weights={"code": 3.0, "web": 1.0})["weights"]
    assert (w["code:code-a"], w["web:web-a"], w["indic:ind-hi-a"]) == (0.69, 0.23, 0.08)


def test_weights_are_the_same_in_a_second_process(tmp_path):
    ms = [manifest(f"ind-{l}-fw2", "indic", l, 1000) for l in ["hi", "bn", "te", "kn", "ta", "mr", "gu", "sa", "ml", "or"]]
    ms += [manifest(f"{l}-p{k}", l, "x", 10**6 + 1000 * k) for k, l in enumerate(["code", "en", "math", "sci", "code", "en"])]
    path = tmp_path / "m.json"; path.write_text(json.dumps(ms))
    prog = ("import json, sys; from v5.data import corpus_v1 as C; "
            "print(json.dumps(C.build_weights(json.load(open(sys.argv[1])))['weights'], sort_keys=True))")
    out = [subprocess.run([sys.executable, "-c", prog, str(path)], env=dict(os.environ, PYTHONPATH=REPO, PYTHONHASHSEED=s),
                          capture_output=True, text=True, check=True).stdout for s in ("1", "2")]
    assert out[0] == out[1] and abs(sum(json.loads(out[0]).values()) - 1) < 1e-12
