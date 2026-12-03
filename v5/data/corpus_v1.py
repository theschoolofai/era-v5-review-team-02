"""corpus-v1 (shard-v1) reader and batch weights for the v5prod loader (the lead 30 Nov).  [v5prod/v5/data/corpus_v1.py]
New file. Format: teams/01-data-a/shards/shard_format_v1.md (shard_writer.py). The shards are READ ONLY (memmap); nothing is copied or written next to them.

SHARD-V1: <shard_id>.json (schema_version "shard-v1", pack_id, language, capability_lane, split "train" | "validation", token_count, eos_token_id, tokenizer_sha256,
hashes), <id>.bin (header of 1,024 bytes = 256 little-endian int32: magic 20261025, version 2, token count; then token_count little-endian uint32 ids, every document
ends with EOS 130822, no BOS), <id>.idx.npy (int64, doc starts then token_count), <id>.docs.parquet (doc_id, n_tokens, n_chars, n_bytes, n_raw_bytes, lang_label: one
row per document, shard order). TOKENIZER: p1536, frozen at Gate 3 (tokenizer.json sha256 e6b93a93...; the D3 freeze found it in all 103 corpus-v1 manifests).
GROUPS: one loader group per pack (repeat caps are per source): "indic:<pack>" for the Indic lane (the loader's bucket "indic" is apportioned first, so Indic is a fixed share of
EVERY batch, within 1 row), "<lane>:<pack>" for every other lane.
WEIGHTS (build_weights), decided rules (the lead 30 Nov):
  * Indic = 8% of every batch (the lead G2, 16 Nov);
  * per language: Data B's indic_share_v2.csv, FINAL on the corpus-v1 shards (#1094, main 3d506002, 30 Nov; copy in v5/data/indic_share_v2@3d506002.csv),
    column share_of_batch_pct_unrounded (10 languages, sum 8.00; the four translated sangraha-s packs inside their language; 0.3 points for every language and
    the other 5.0 points by train tokens). It replaces the interim file pinned before (#1038 at PR head 3a1749eb, built on sample-v0 shards, 17 of 21 packs:
    hi 1.62, ta 0.48, ml and or 0.30 against 1.24, 0.73, 0.76 and 0.76 on corpus v1). The file is an INPUT: build_weights checks that its packs and train tokens
    per language are this corpus's and refuses a split made on other shards (rerun Data B's share_split_v2.py on them);
  * inside a language: every corpus-v1 pack of that language (translated included) in proportion to its train tokens;
  * the other 92%: lane_weights from the lead when Data A D6 (#1046) lands; until then lane_weights=None = natural train-token proportions (PLACEHOLDER, STAGES.md).
Integer weights over the loader's W = 10,000 by largest remainder LEVEL BY LEVEL: Indic gets exactly indic_share x W (800), the other lanes share the rest, then the
languages inside Indic, then the packs. So they sum exactly to 1 and Indic is exactly 8% (one largest remainder over all groups at once can leave Indic at 799 or 801:
it does on corpus v1 with the final v2 split, and build_weights then raised)."""
from __future__ import annotations
import csv, glob, json, math, os
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
from v5.data.loader import Shard, W

MAGIC, VERSION, HEADER_BYTES = 20261025, 2, 1024
TOKENIZER_SHA256, EOS = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b", 130822     # p1536 (shard_format_v1.md); the writer refuses any other
CORPUS_V1 = os.environ.get("V5_CORPUS_V1") or os.path.expandvars("$V5_LAB/repo_clean2/out/pipeline/first-training-v1/shards")   # the container mounts the shards at $V5_CORPUS_V1


def read_manifests(root: str = CORPUS_V1, tokenizer_sha256: Optional[str] = TOKENIZER_SHA256) -> List[dict]:
    """Every shard-v1 manifest in `root`, in file-name order. Raises on a missing folder or one with no manifest (an unset $V5_LAB used to give [] here and a
    misleading error later, in build_weights), on a shard_id seen twice (the loader looks shards up by id), and on shards of more than one tokenizer, or of
    another than `tokenizer_sha256` with EOS 130822 (default the frozen p1536; None = any one tokenizer). The sample-v0 shards (C3 tokenizer 15468e66...) also end
    every document with EOS 130822: a folder holding them and corpus-v1 shards was read, weighted, loaded and passed the gate's EOS check with no error."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"corpus-v1 shard folder not found: {root!r} (set V5_CORPUS_V1, or V5_LAB for the default path)")
    out, seen = [], {}
    for f in sorted(glob.glob(os.path.join(glob.escape(root), "*.json"))):
        if f.endswith(".quality_report.json") or os.path.basename(f) in ("shards_summary.json", "cleaning_pipeline.json"): continue
        with open(f, encoding="utf-8") as fh: m = json.load(fh)
        if m.get("schema_version") != "shard-v1": raise ValueError(f"{f}: not shard-v1 ({m.get('schema_version')})")
        if m["shard_id"] in seen: raise ValueError(f"shard_id {m['shard_id']} twice: {seen[m['shard_id']]} and {f}")
        seen[m["shard_id"]] = f; m["_root"] = root; out.append(m)
    if not out: raise ValueError(f"{root}: no shard-v1 manifest")
    tk: Dict[tuple, List[str]] = {}
    for m in out: tk.setdefault((m.get("tokenizer_sha256"), m.get("eos_token_id")), []).append(m["shard_id"])
    if len(tk) > 1 or (tokenizer_sha256 is not None and (tokenizer_sha256, EOS) not in tk):
        raise ValueError(f"{root}: shards of " + "; ".join(f"tokenizer {t} EOS {e} ({len(s)}, e.g. {s[0]})" for (t, e), s in sorted(tk.items(), key=str))
                         + ("" if tokenizer_sha256 is None else f"; expected only tokenizer {tokenizer_sha256} EOS {EOS} (tokenizer_sha256=None: any one tokenizer)"))
    return out


def group_of(m: dict) -> str:
    return f"indic:{m['pack_id']}" if m["capability_lane"] == "indic" else f"{m['capability_lane']}:{m['pack_id']}"


def is_translated(pack_id: str) -> bool:
    return "-sangraha-s" in pack_id                      # machine-translated (#212)


@dataclass
class CorpusShard(Shard):
    """A Shard read by load_shard. It pickles as its manifest: the other process re-opens (and re-checks) the memmap. A np.memmap pickles its whole payload
    (a 32 MB memmap gives a 32 MB pickle), so a spawned worker (Windows, macOS, multiprocessing "spawn") got a full in-RAM copy of every shard it was sent."""
    manifest: Optional[dict] = field(default=None, repr=False, compare=False)

    def __reduce__(self):
        return (load_shard, (self.manifest,))


def load_shard(m: dict) -> CorpusShard:
    p = os.path.join(m["_root"], m["payload_uri"]); n = int(m["token_count"]); d = int(m["doc_count"])
    size = os.path.getsize(p)
    if size != HEADER_BYTES + 4 * n:                                     # checked first: a file cut inside the header used to stop on hdr[2] (IndexError)
        raise ValueError(f"{m['shard_id']}: payload size {size} != {HEADER_BYTES} + 4 x {n}")
    hdr = np.fromfile(p, dtype="<i4", count=3)
    if int(hdr[0]) != MAGIC or int(hdr[1]) != VERSION or int(hdr[2]) != n:
        raise ValueError(f"{m['shard_id']}: header {hdr.tolist()} != magic {MAGIC}, version {VERSION}, tokens {n}")
    tok = np.memmap(p, dtype="<u4", mode="r", offset=HEADER_BYTES, shape=(n,))
    idx = np.load(os.path.join(m["_root"], m["index_uri"]), mmap_mode="r")
    # int64 (another dtype was converted to a full copy in RAM), doc_count + 1 entries ending at token_count, and a last document that is not empty
    # (Shard checks that the starts increase, but not against the final entry)
    if idx.dtype != np.int64 or idx.shape != (d + 1,) or int(idx[-1]) != n or (d > 0 and int(idx[-2]) >= n):
        raise ValueError(f"{m['shard_id']}: index {idx.dtype} {idx.shape} ends at {int(idx[-1]) if len(idx) else None}; manifest {n} tokens, {d} docs "
                         f"(want int64, doc_count + 1 entries, last = token_count, no empty last document)")
    return CorpusShard(m["shard_id"], group_of(m), tok, np.asarray(idx[:-1], dtype=np.int64), m["split"], manifest=m)


def load_shards(root: str = CORPUS_V1, split: Optional[str] = None) -> List[CorpusShard]:
    return [load_shard(m) for m in read_manifests(root) if split is None or m["split"] == split]


def raw_bytes(m: dict) -> np.ndarray:
    """n_raw_bytes per document (metric_v1 denominator: stored text, NFC, before the tokenizer normalizer; #971). The column must be integers with no null:
    Arrow gives a null as NaN in a float64 array, and astype(int64) turns that NaN into -9,223,372,036,854,775,808 with no error."""
    import pyarrow.parquet as pq, pyarrow.types as pat
    c = pq.read_table(os.path.join(m["_root"], m["sample_metadata_uri"]), columns=["n_raw_bytes"]).column("n_raw_bytes")
    if not pat.is_integer(c.type) or c.null_count:
        raise ValueError(f"{m['shard_id']}: n_raw_bytes is {c.type} with {c.null_count} nulls; integers with no null expected")
    a = c.to_numpy().astype(np.int64)
    if len(a) != int(m["doc_count"]): raise ValueError(f"{m['shard_id']}: docs.parquet has {len(a)} rows, manifest {m['doc_count']} docs")
    if len(a) and int(a.min()) < 0: raise ValueError(f"{m['shard_id']}: negative n_raw_bytes {int(a.min())}")
    return a


def _largest_remainder(exact: Dict[str, float], total: int) -> Dict[str, int]:
    """Integers that sum exactly to `total`, each within 1 of total x exact[k] / sum(exact); ties broken by key, so every process gets the same."""
    s = math.fsum(exact.values())
    if total < 0 or (total > 0 and not s > 0): raise ValueError(f"cannot share {total} units over parts that sum to {s}: {sorted(exact)}")
    x = {k: (v / s * total if total else 0.0) for k, v in exact.items()}
    base = {k: math.floor(v) for k, v in x.items()}
    for k in sorted(x, key=lambda k: (-(x[k] - base[k]), k))[:total - sum(base.values())]: base[k] += 1
    return base


def _to_int_weights(w: Dict[str, float], lang_of_group: Dict[str, str], indic_units: int) -> Dict[str, float]:
    """Largest remainder level by level over W (the loader also apportions the bucket first): the "indic" bucket gets exactly `indic_units`, the other lanes share
    W - indic_units by their exact totals, the languages share the Indic units by theirs, then the groups share their language's or lane's units.
    The earlier code rounded all groups at once: the sum was W, but Indic could come out at 799 or 801 and build_weights raised."""
    lane = {g: g.split(":", 1)[0] for g in w}
    other = sorted({l for l in lane.values() if l != "indic"})
    lane_units = _largest_remainder({l: math.fsum(v for g, v in w.items() if lane[g] == l) for l in other}, W - indic_units)
    ind = [g for g in w if lane[g] == "indic"]; langs = sorted({lang_of_group[g] for g in ind})
    lang_units = _largest_remainder({l: math.fsum(w[g] for g in ind if lang_of_group[g] == l) for l in langs}, indic_units)
    out: Dict[str, int] = {}
    for l in langs: out.update(_largest_remainder({g: w[g] for g in ind if lang_of_group[g] == l}, lang_units[l]))
    for l in other: out.update(_largest_remainder({g: w[g] for g in w if lane[g] == l}, lane_units[l]))
    if any(v == 0 for v in out.values()): raise ValueError(f"a group rounds to weight 0 at resolution 1/{W}: {sorted(k for k, v in out.items() if v == 0)}")
    assert sum(out.values()) == W and sum(out[g] for g in ind) == indic_units
    return {k: v / W for k, v in out.items()}


INDIC_SPLIT_V2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "indic_share_v2@3d506002.csv")


def read_indic_split_rows(path: str = INDIC_SPLIT_V2, total: float = 0.08) -> List[dict]:
    """Rows of Data B's split, each with "share" = share_of_batch_pct_unrounded / 100. Refuses a language twice, a share that is not a finite number >= 0 (a NaN
    used to pass the sum check: abs(nan - 0.08) > 1e-6 is False) and shares that do not sum to `total` (indic_share; was fixed at 0.08)."""
    with open(path, newline="", encoding="utf-8") as f: rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        r["share"] = float(r["share_of_batch_pct_unrounded"]) / 100.0
        if not (math.isfinite(r["share"]) and r["share"] >= 0): raise ValueError(f"{path}: {r['lang']}: share {r['share_of_batch_pct_unrounded']!r}")
        if r["lang"] in (q["lang"] for q in rows[:i]): raise ValueError(f"{path}: language {r['lang']} twice")
    s = math.fsum(r["share"] for r in rows)
    if not abs(s - total) <= 1e-6: raise ValueError(f"{path}: language shares sum to {s}, not {total}")
    return rows


def read_indic_split(path: str = INDIC_SPLIT_V2, total: float = 0.08) -> Dict[str, float]:
    return {r["lang"]: r["share"] for r in read_indic_split_rows(path, total)}


def split_mismatch(rows: List[dict], packs_of_lang: Dict[str, List[str]], tok: Dict[str, int]) -> List[str]:
    """Where Data B's split was not made on these train shards. Its share_split_v2.py writes per language the packs it counted (`packs`), their train tokens
    (`native_tokens`, translated included) and the staged packs it found no shard for (`staged_without_shard`): all three must be this corpus's."""
    bad = []
    for r in rows:
        if "packs" not in r or "native_tokens" not in r: return ["the split has no packs / native_tokens columns to check"]
        l = r["lang"]; mine = sorted(packs_of_lang.get(l, [])); theirs = sorted(p for p in r["packs"].split() if p.startswith("ind-"))   # "no shard" -> []
        t_mine, t_theirs, without = sum(tok[p] for p in mine), int(r["native_tokens"] or 0), (r.get("staged_without_shard") or "").strip()
        if theirs != mine or t_theirs != t_mine or without:
            bad.append(f"{l}: split counted {' '.join(theirs) or 'no pack'} = {t_theirs:,} tokens" + (f" (no shard: {without})" if without else "")
                       + f", corpus has {' '.join(mine) or 'no pack'} = {t_mine:,}")
    return bad


def build_weights(manifests: List[dict], indic_share: float = 0.08, floor: float = 0.003, translated_cap: float = 0.09,
                  lane_weights: Optional[Dict[str, float]] = None, indic_split: Optional[str] = INDIC_SPLIT_V2, strict_split: bool = True) -> dict:
    """Returns {"weights": {group: share}, "lang_share", "lane_share", "train_tokens" {pack: tokens}, "train_shard_tokens" {pack: [tokens per shard]},
    "assumptions": [...]} from the TRAIN manifests.
    indic_split: Data B's per-language CSV (default v2 final on corpus v1, the lead 30 Nov rule); None = the earlier own rule (floor + native proportion,
    translated capped), kept for comparison only. strict_split=False runs on a split made on other shards and says so in "assumptions" instead of raising.
    lane_weights: shares of the non-Indic lanes (exactly those lanes; Indic is fixed by indic_share)."""
    tr = [m for m in manifests if m["split"] == "train"]
    tok: Dict[str, int] = {}; shard_tok: Dict[str, List[int]] = {}; lane_of: Dict[str, str] = {}; lang_of: Dict[str, str] = {}
    for m in tr:
        p = m["pack_id"]; tok[p] = tok.get(p, 0) + int(m["token_count"]); shard_tok.setdefault(p, []).append(int(m["token_count"]))
        if lane_of.setdefault(p, m["capability_lane"]) != m["capability_lane"] or lang_of.setdefault(p, m["language"]) != m["language"]:
            raise ValueError(f"pack {p} has train shards in two lanes or languages: {lane_of[p]}/{lang_of[p]} and {m['capability_lane']}/{m['language']}")
    if any(t <= 0 for t in tok.values()): raise ValueError(f"packs with no train token (empty train shards only): {sorted(p for p, t in tok.items() if t <= 0)}")
    indic_units = round(indic_share * W)
    if abs(indic_share * W - indic_units) > 1e-6 or not 0 < indic_units < W: raise ValueError(f"indic_share {indic_share} is not a multiple of 1/{W} in (0, 1)")
    w: Dict[str, float] = {}; notes: List[str] = []
    ind = [p for p in tok if lane_of[p] == "indic"]; langs = sorted({lang_of[p] for p in ind})
    if indic_split is not None:          # Data B's split: shares per language, packs by train tokens inside a language
        rows = read_indic_split_rows(indic_split, indic_share); lang_share = {r["lang"]: r["share"] for r in rows}
        missing = [l for l in lang_share if lang_share[l] > 0 and l not in langs]
        if missing: raise ValueError(f"indic split names languages with no corpus pack: {missing}")
        if set(langs) - set(lang_share): raise ValueError(f"corpus languages missing from the indic split: {sorted(set(langs) - set(lang_share))}")
        stale = split_mismatch(rows, {l: [p for p in ind if lang_of[p] == l] for l in langs}, tok)
        if stale:
            msg = f"{os.path.basename(indic_split)} was not made on these train shards (rerun Data B's share_split_v2.py on them): " + "; ".join(stale)
            if strict_split: raise ValueError(msg)
            notes.append("STALE INDIC SPLIT: " + msg)
        for l in langs:
            pk = [p for p in ind if lang_of[p] == l]
            for p in pk: w[f"indic:{p}"] = lang_share[l] * tok[p] / sum(tok[q] for q in pk)
    else:                                # own rule (comparison only): floor + native proportion per language, translated inside (capped), packs by tokens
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
    if lane_weights:
        if set(lane_weights) != set(lanes):
            raise ValueError(f"lane_weights share the other {1 - indic_share:.0%} over exactly the non-Indic lanes {lanes}; got {sorted(lane_weights)}")
        if not all(math.isfinite(v) and v > 0 for v in lane_weights.values()): raise ValueError(f"lane_weights must be finite and > 0: {lane_weights}")
    lt = {l: sum(tok[p] for p in tok if lane_of[p] == l) for l in lanes}
    lw = lane_weights or {l: lt[l] / sum(lt.values()) for l in lanes}
    lane_share = {l: (1 - indic_share) * lw[l] / sum(lw.values()) for l in lanes}
    for l in lanes:
        for p in [p for p in tok if lane_of[p] == l]: w[f"{l}:{p}"] = lane_share[l] * tok[p] / lt[l]
    wi = _to_int_weights(w, {f"indic:{p}": lang_of[p] for p in ind}, indic_units)
    ind_sum = sum(v for k, v in wi.items() if k.startswith("indic:"))
    if abs(ind_sum - indic_share) > 0.5 / W: raise ValueError(f"Indic share after rounding {ind_sum} != {indic_share}")
    return {"weights": wi, "lang_share": lang_share, "lane_share": lane_share, "train_tokens": tok, "train_shard_tokens": shard_tok,
            "assumptions": ([] if lane_weights else ["PLACEHOLDER: non-Indic lane weights = natural train-token proportions of the other 92% (until the lead sends D6 lane_weights)"])
                           + ([f"Indic per-language split from {os.path.basename(indic_split)} (Data B; its packs and train tokens per language checked against these shards); packs by train tokens inside a language"]
                              if indic_split else [f"own Indic rule (floor + native proportion, translated capped at {translated_cap:.0%}): comparison only"]) + notes}


def unique_tokens(built: dict, seq_len: Optional[int] = None, extra: int = 0) -> Dict[str, int]:
    """Train tokens per pack. With the loader's seq_len (T) and extra: only the rows the loader can serve, floor((token_count - extra) / T) rows of T per shard
    (rows never cross a shard, so the partial last chunk of every shard is never read). Without them: token_count, which counts that chunk as data."""
    if seq_len is None: return built["train_tokens"]
    out = {p: sum(max(0, (t - extra) // seq_len) * seq_len for t in ts) for p, ts in built["train_shard_tokens"].items()}
    if any(v == 0 for v in out.values()): raise ValueError(f"packs with no full row of {seq_len} + {extra} tokens: {sorted(p for p, v in out.items() if v == 0)}")
    return out


def epochs_at(budget_tokens: float, built: dict, seq_len: Optional[int] = None, extra: int = 0) -> dict:
    """Planned epochs per pack and per lane at a token budget (the loader's rows are T tokens; epochs = share x budget / unique train tokens).
    Give seq_len and extra (the loader's T and extra) to count unique tokens as the loader does (see unique_tokens)."""
    tok, wi = unique_tokens(built, seq_len, extra), built["weights"]
    per_pack = {g.split(":", 1)[1]: wi[g] * budget_tokens / tok[g.split(":", 1)[1]] for g in wi}
    lanes: Dict[str, list] = {}
    for g, v in wi.items():
        lane = g.split(":")[0]; p = g.split(":", 1)[1]; lanes.setdefault(lane, [0.0, 0])
        lanes[lane][0] += v * budget_tokens; lanes[lane][1] += tok[p]
    return {"per_pack": per_pack, "per_lane": {l: a / b for l, (a, b) in lanes.items()}, "max_pack": max(per_pack.items(), key=lambda kv: kv[1])}


def max_budget(built: dict, cap: float, seq_len: Optional[int] = None, extra: int = 0) -> float:
    """Largest token budget at which no pack exceeds `cap` epochs. Without seq_len it counts token_count, and the loader's check_repeats can already
    refuse that budget (by the share of each pack that sits in partial last chunks)."""
    tok, wi = unique_tokens(built, seq_len, extra), built["weights"]
    return min(cap * tok[g.split(":", 1)[1]] / wi[g] for g in wi)
