#!/usr/bin/env python3
"""Self-contained sequence, null-model, and portable path utilities.

Eliminates all hardcoded sandbox paths and external repository dependencies so
every script in `scripts/` runs cleanly from any clone of the repository.
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
ASSET_DIR: Path = PROJECT_ROOT / "assets"
CACHE_DIR: Path = Path(os.environ.get("DNA_GRAMMAR_CACHE_DIR", str(PROJECT_ROOT / ".cache")))

_COMP_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA sequence."""
    return seq.translate(_COMP_TABLE)[::-1]


def canonical_kmer(kmer: str) -> str:
    """Return lexicographically smaller of k-mer and its reverse complement."""
    k = kmer.upper()
    rc = reverse_complement(k)
    return k if k <= rc else rc


def dinucleotide_counts(seq: str) -> Dict[str, int]:
    """Count all overlapping dinucleotides in a DNA string."""
    s = str(seq).upper()
    counts: Dict[str, int] = {}
    for i in range(len(s) - 1):
        di = s[i : i + 2]
        counts[di] = counts.get(di, 0) + 1
    return counts


def preserves_dinucleotides(seq_a: str, seq_b: str) -> bool:
    """Return True iff seq_a and seq_b have identical dinucleotide counts."""
    return dinucleotide_counts(seq_a) == dinucleotide_counts(seq_b)


def ushuffle_k2(seq: Sequence[str], rng: np.random.Generator) -> List[str]:
    """Exact Altschul-Erickson (1985) / uShuffle (k=2) dinucleotide-preserving shuffle.

    Preserves exact 1-mer and 2-mer frequencies as well as the first and last
    symbol by sampling uniformly over all valid Eulerian trails via Wilson's
    loop-erased random walk spanning arborescence on the directed doublet graph.
    """
    n = len(seq)
    if n <= 2:
        return list(seq)

    adj: Dict[str, List[str]] = defaultdict(list)
    vertices = set(seq)
    for i in range(n - 1):
        adj[seq[i]].append(seq[i + 1])

    start_v = seq[0]
    end_v = seq[-1]

    in_tree = {end_v}
    last_edge: Dict[str, str] = {}
    verts_sorted = sorted(vertices)

    for v in verts_sorted:
        if v in in_tree:
            continue
        path: List[str] = [v]
        pos_in_path: Dict[str, int] = {v: 0}
        cur = v
        while cur not in in_tree:
            nbrs = adj[cur]
            nxt = nbrs[int(rng.integers(0, len(nbrs)))]
            if nxt in pos_in_path:
                loop_start = pos_in_path[nxt]
                for rem in path[loop_start + 1 :]:
                    del pos_in_path[rem]
                path = path[: loop_start + 1]
                cur = nxt
            else:
                path.append(nxt)
                pos_in_path[nxt] = len(path) - 1
                cur = nxt
        for i in range(len(path) - 1):
            u, w = path[i], path[i + 1]
            last_edge[u] = w
            in_tree.add(u)

    edge_lists: Dict[str, List[str]] = {}
    for u in verts_sorted:
        edges = list(adj[u])
        if u != end_v and u in last_edge:
            le = last_edge[u]
            idx = edges.index(le)
            edges.pop(idx)
            perm = rng.permutation(len(edges))
            shuffled = [edges[int(k)] for k in perm]
            shuffled.append(le)
            edge_lists[u] = shuffled
        else:
            perm = rng.permutation(len(edges))
            edge_lists[u] = [edges[int(k)] for k in perm]

    ptrs = {u: 0 for u in verts_sorted}
    out = [start_v]
    cur = start_v
    for _ in range(n - 1):
        el = edge_lists[cur]
        nxt = el[ptrs[cur]]
        ptrs[cur] += 1
        out.append(nxt)
        cur = nxt
    return out
