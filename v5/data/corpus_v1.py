"""corpus-v1 (shard-v1) reader and batch weights for the v5prod loader (the lead 30 Nov).  [v5prod/v5/data/corpus_v1.py]
New file. Format: teams/01-data-a/shards/shard_format_v1.md (shard_writer.py). The shards are READ ONLY (memmap); nothing is copied or written next to them.

SHARD-V1: <shard_id>.json (schema_version "shard-v1", pack_id, language, capability_lane, split "train" | "validation", token_count, eos_token_id, hashes), <id>.bin (header of
1,024 bytes = 256 little-endian int32: magic 20261025, version 2, token count; then token_count little-endian uint32 ids, every document ends with EOS 130822, no BOS),
<id>.idx.npy (int64, doc starts then token_count), <id>.docs.parquet (doc_id, n_tokens, n_chars, n_bytes, n_raw_bytes, lang_label: one row per document, shard order).
GROUPS: one loader group per pack (repeat caps are per source): "indic:<pack>" for the Indic lane (the loader's bucket "indic" is apportioned first, so Indic is a fixed share of
EVERY batch, within 1 row), "<lane>:<pack>" for every other lane.
WEIGHTS (build_weights), decided rules (the lead 30 Nov):
  * Indic = 8% of every batch (the lead G2, 16 Nov);
  * per language: Data B's indic_share_v2.csv, final on the corpus-v1 train shards (#1094, merged 30 Nov as 3d506002; copy in v5/data/indic_share_v2@3d506002.csv),
    column share_of_batch_pct_unrounded (10 languages, sum 8.00; the four translated sangraha-s packs inside their language; 0.3-point floor for every language, the
    other 5.0 points by train tokens). It replaces the interim file of #1038 (3a1749eb, built on sample-v0 shards, kept for comparison); the file is an INPUT;
  * inside a language: every corpus-v1 pack of that language (translated included) in proportion to its train tokens;
  * the other 92%: lane_weights from the lead when Data A D6 (#1046) lands; until then lane_weights=None = natural train-token proportions (PLACEHOLDER, STAGES.md).
Integer weights over the loader's W = 10,000 by largest remainder, Indic and the rest apart, so Indic is exactly 8% and they sum exactly to 1."""
from __future__ import annotations
import glob, hashlib, json, os
from typing import Dict, List, Optional
import numpy as np
from v5.data.loader import Shard, W

MAGIC, VERSION, HEADER_BYTES = 20261025, 2, 1024
CORPUS_V1 = os.environ.get("V5_CORPUS_V1") or os.path.expandvars("$V5_LAB/repo_clean2/out/pipeline/first-training-v1/shards")   # the container mounts the shards at $V5_CORPUS_V1


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
    return h.hexdigest()


def read_manifests(root: str = CORPUS_V1) -> List[dict]:
    out = []
    for f in sorted(glob.glob(os.path.join(root, "*.json"))):
        if f.endswith(".quality_report.json") or os.path.basename(f) in ("shards_summary.json", "cleaning_pipeline.json"): continue
        m = json.load(open(f))
        if m.get("schema_version") != "shard-v1": raise ValueError(f"{f}: not shard-v1 ({m.get('schema_version')})")
        m["_root"] = root; out.append(m)
    if not out: raise FileNotFoundError(f"no shard-v1 manifest in {root} (is V5_CORPUS_V1 set?)")
    return out


def group_of(m: dict) -> str:
    return f"indic:{m['pack_id']}" if m["capability_lane"] == "indic" else f"{m['capability_lane']}:{m['pack_id']}"


def is_translated(pack_id: str) -> bool:
    return "-sangraha-s" in pack_id                      # machine-translated (#212)


def load_shard(m: dict) -> Shard:
    p = os.path.join(m["_root"], m["payload_uri"])
    if os.path.getsize(p) != HEADER_BYTES + 4 * int(m["token_count"]):     # size first: a short file has no header to read
        raise ValueError(f"{m['shard_id']}: payload size {os.path.getsize(p)} != {HEADER_BYTES} + 4 x {m['token_count']}")
    hdr = np.fromfile(p, dtype="<i4", count=256)
    if int(hdr[0]) != MAGIC or int(hdr[1]) != VERSION or int(hdr[2]) != int(m["token_count"]):
        raise ValueError(f"{m['shard_id']}: header {hdr[:3].tolist()} != magic {MAGIC}, version {VERSION}, tokens {m['token_count']}")
    tok = np.memmap(p, dtype="<u4", mode="r", offset=HEADER_BYTES, shape=(int(m["token_count"]),))
    ip = os.path.join(m["_root"], m["index_uri"])
    if _sha256(ip) != m["index_sha256"]: raise ValueError(f"{m['shard_id']}: index sha256 differs from the manifest")   # small file: cheap
    idx = np.load(ip, mmap_mode="r")
    if idx.dtype != np.int64 or len(idx) != int(m["doc_count"]) + 1 or int(idx[-1]) != int(m["token_count"]) or bool(np.any(np.diff(idx) <= 0)):
        raise ValueError(f"{m['shard_id']}: index ({idx.dtype}, {len(idx)} entries, ends at {int(idx[-1]) if len(idx) else None}) is not int64 doc starts, "
                         f"increasing, then token_count; manifest {m['token_count']} tokens, {m['doc_count']} docs")
    return Shard(m["shard_id"], group_of(m), tok, np.asarray(idx[:-1], dtype=np.int64), m["split"])


def load_shards(root: str = CORPUS_V1, split: Optional[str] = None) -> List[Shard]:
    return [load_shard(m) for m in read_manifests(root) if split is None or m["split"] == split]


def raw_bytes(m: dict) -> np.ndarray:
    """n_raw_bytes per document (metric_v1 denominator: stored text, NFC, before the tokenizer normalizer; #971)."""
    import pyarrow.parquet as pq
    p = os.path.join(m["_root"], m["sample_metadata_uri"])
    if _sha256(p) != m["sample_metadata_sha256"]: raise ValueError(f"{m['shard_id']}: docs.parquet sha256 differs from the manifest")
    c = pq.read_table(p, columns=["n_raw_bytes"]).column("n_raw_bytes")
    if len(c) != int(m["doc_count"]): raise ValueError(f"{m['shard_id']}: docs.parquet has {len(c)} rows, manifest {m['doc_count']} docs")
    if c.null_count: raise ValueError(f"{m['shard_id']}: n_raw_bytes has {c.null_count} null(s)")   # to_numpy() makes them NaN, then int64 garbage
    return c.to_numpy().astype(np.int64)


def _to_int_weights(w: Dict[str, float], units: int = W) -> Dict[str, float]:
    """Largest remainder: integer weights in 1/W that sum to exactly `units`/W, in proportion to w."""
    tot = sum(w.values()); x = {k: v / tot * units for k, v in w.items()}
    base = {k: int(np.floor(v)) for k, v in x.items()}; rem = units - sum(base.values())
    for k in sorted(x, key=lambda k: (-(x[k] - base[k]), k))[:rem]: base[k] += 1
    if any(v == 0 for v in base.values()): raise ValueError(f"a group rounds to weight 0 at resolution 1/{W}: {[k for k, v in base.items() if v == 0]}")
    return {k: v / W for k, v in base.items()}


INDIC_SPLIT_V2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "indic_share_v2@3d506002.csv")


def read_indic_split(path: str = INDIC_SPLIT_V2) -> Dict[str, float]:
    import csv
    rows = list(csv.DictReader(open(path)))
    out = {r["lang"]: float(r["share_of_batch_pct_unrounded"]) / 100.0 for r in rows}
    if abs(sum(out.values()) - 0.08) > 1e-6: raise ValueError(f"{path}: language shares sum to {sum(out.values())}, not 0.08")
    return out


def build_weights(manifests: List[dict], indic_share: float = 0.08, floor: float = 0.003, translated_cap: float = 0.09,
                  lane_weights: Optional[Dict[str, float]] = None, indic_split: Optional[str] = INDIC_SPLIT_V2) -> dict:
    """indic_split: Data B's per-language CSV (default v2, the lead 30 Nov); None = the earlier own rule (floor + native proportion, translated capped), kept for comparison only.
    Returns {"weights": {group: share}, "lang_share": {...}, "lane_share": {...}, "assumptions": [...]} from the TRAIN manifests."""
    tr = [m for m in manifests if m["split"] == "train"]
    tok: Dict[str, int] = {}
    for m in tr: tok[m["pack_id"]] = tok.get(m["pack_id"], 0) + int(m["token_count"])
    lane_of = {m["pack_id"]: m["capability_lane"] for m in tr}; lang_of = {m["pack_id"]: m["language"] for m in tr}
    w: Dict[str, float] = {}
    # Indic: floor + native proportion per language, translated inside (capped), packs by tokens
    ind = [p for p in tok if lane_of[p] == "indic"]; langs = sorted({lang_of[p] for p in ind})
    if indic_split is not None:
        lang_share = read_indic_split(indic_split)
        if abs(sum(lang_share.values()) - indic_share) > 1e-6: raise ValueError("indic split does not sum to the Indic share")
        missing = [l for l in lang_share if lang_share[l] > 0 and l not in langs]
        if missing: raise ValueError(f"indic split names languages with no corpus pack: {missing}")
        if set(langs) - set(lang_share): raise ValueError(f"corpus languages missing from the indic split: {sorted(set(langs) - set(lang_share))}")
        for l in langs:
            pk = [p for p in ind if lang_of[p] == l]
            for p in pk: w[f"indic:{p}"] = lang_share[l] * tok[p] / sum(tok[q] for q in pk)
    else:
        native = {l: sum(tok[p] for p in ind if lang_of[p] == l and not is_translated(p)) for l in langs}
        rest = indic_share - floor * len(langs)
        if rest < 0: raise ValueError("Indic floors exceed the Indic share")
        lang_share = {l: floor + rest * native[l] / sum(native.values()) for l in langs}
    for l in (langs if indic_split is None else []):
        tp = [p for p in ind if lang_of[p] == l and is_translated(p)]; npk = [p for p in ind if lang_of[p] == l and not is_translated(p)]
        alltok = sum(tok[p] for p in tp + npk)
        t_share = min(sum(tok[p] for p in tp) / alltok, translated_cap) if tp else 0.0
        for p in tp: w[f"indic:{p}"] = lang_share[l] * t_share * tok[p] / sum(tok[q] for q in tp)
        for p in npk: w[f"indic:{p}"] = lang_share[l] * (1 - t_share) * tok[p] / sum(tok[q] for q in npk)
    # other lanes
    lanes = sorted({lane_of[p] for p in tok if lane_of[p] != "indic"})
    if not lanes: raise ValueError("no non-Indic train pack: nothing to fill the other 92%")
    if lane_weights and set(lane_weights) != set(lanes):
        raise ValueError(f"lane_weights must name exactly the non-Indic train lanes {lanes}, got {sorted(lane_weights)}")
    lt = {l: sum(tok[p] for p in tok if lane_of[p] == l) for l in lanes}
    lw = lane_weights or {l: lt[l] / sum(lt.values()) for l in lanes}
    lane_share = {l: (1 - indic_share) * lw[l] / sum(lw.values()) for l in lanes}
    for l in lanes:
        for p in [p for p in tok if lane_of[p] == l]: w[f"{l}:{p}"] = lane_share[l] * tok[p] / lt[l]
    # Indic and the rest are rounded apart: one joint largest remainder does not keep the Indic total (799 to 802 units of 800 on random corpora)
    ni = int(round(indic_share * W))
    wi = {**_to_int_weights({k: v for k, v in w.items() if k.startswith("indic:")}, ni),
          **_to_int_weights({k: v for k, v in w.items() if not k.startswith("indic:")}, W - ni)}
    ind_sum = sum(v for k, v in wi.items() if k.startswith("indic:"))
    if abs(ind_sum - indic_share) > 0.5 / W: raise ValueError(f"Indic share after rounding {ind_sum} != {indic_share}")
    return {"weights": wi, "lang_share": lang_share, "lane_share": lane_share, "train_tokens": tok,
            "assumptions": ([] if lane_weights else ["PLACEHOLDER: non-Indic lane weights = natural train-token proportions of the other 92% (until the lead sends D6 lane_weights)"])
                           + ([f"Indic per-language split from {os.path.basename(indic_split)} (Data B v2; @3d506002 = #1094 final on corpus-v1, @3a1749eb = #1038 interim on sample-v0); packs by train tokens inside a language"]
                              if indic_split else [f"own Indic rule (floor + native proportion, translated capped at {translated_cap:.0%}): comparison only"])}


def epochs_at(budget_tokens: float, built: dict) -> dict:
    """Planned epochs per pack and per lane at a token budget (the loader's rows are T tokens; epochs = share x budget / unique train tokens)."""
    tok, wi = built["train_tokens"], built["weights"]
    per_pack = {g.split(":", 1)[1]: wi[g] * budget_tokens / tok[g.split(":", 1)[1]] for g in wi}
    lanes: Dict[str, list] = {}
    for g, v in wi.items():
        lane = g.split(":")[0]; p = g.split(":", 1)[1]; lanes.setdefault(lane, [0.0, 0])
        lanes[lane][0] += v * budget_tokens; lanes[lane][1] += tok[p]
    return {"per_pack": per_pack, "per_lane": {l: a / b for l, (a, b) in lanes.items()}, "max_pack": max(per_pack.items(), key=lambda kv: kv[1])}


def max_budget(built: dict, cap: float) -> float:
    """Largest token budget at which no pack exceeds `cap` epochs. Counts tokens; the loader counts whole rows and never shows a shard's partial last
    chunk, so its epochs are higher by that part (at most 0.007% for a corpus-v1 Indic pack; up to 0.5% for a 200-row shard): loader.check_repeats decides."""
    tok, wi = built["train_tokens"], built["weights"]
    return min(cap * tok[g.split(":", 1)[1]] / wi[g] for g in wi)
