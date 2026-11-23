"""Divisão treino/validação/teste por GRUPO (sequência, local, data): quadros do mesmo grupo não se separam."""
from __future__ import annotations

import random
from collections import defaultdict


def group_split(items, group_of, fractions=(0.7, 0.15, 0.15), names=("train", "val", "test"), seed=0):
    """Distribui grupos inteiros entre as divisões, aproximando as frações em nº de itens."""
    groups = defaultdict(list)
    for it in items:
        groups[group_of(it)].append(it)
    if len(groups) < len(names):
        raise ValueError(f"{len(groups)} grupo(s) para {len(names)} divisões: grave/coletar mais sequências, locais ou dias.")
    order = sorted(groups, key=lambda g: (-len(groups[g]), random.Random(f"{seed}{g}").random()))
    total = len(items)
    out = {n: [] for n in names}
    for n, g in zip(names, order):  # cada divisão recebe ao menos um grupo
        out[n] += groups[g]
    for g in order[len(names):]:
        deficit = {n: fr * total - len(out[n]) for n, fr in zip(names, fractions)}
        out[max(deficit, key=deficit.get)] += groups[g]
    assert_no_leakage(out, group_of)
    return out


def assert_no_leakage(splits, group_of):
    seen = {}
    for name, its in splits.items():
        for g in {group_of(i) for i in its}:
            if g in seen and seen[g] != name:
                raise AssertionError(f"grupo {g!r} aparece em '{seen[g]}' e '{name}'")
            seen[g] = name
    return True
