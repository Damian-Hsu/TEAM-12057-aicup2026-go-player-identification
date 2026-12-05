"""Select source supplements by coverage phase and seeded per-player capacity."""
from collections import defaultdict
import hashlib
import heapq
import json


def classification(extracted, target, valid=True):
    if extracted is None:
        return 'confirmed_not_extracted'
    if not valid or target is None or target == 0:
        return 'unknown'
    present = extracted & target
    if present == target:
        return 'complete'
    return 'partial' if present else 'unknown'


def seeded_hash(namespace, key, seed):
    return hashlib.sha256(json.dumps([namespace, seed, *key], separators=(',', ':')).encode()).hexdigest()


def capacity_order(keys, totals, seed):
    groups = defaultdict(list)
    for key in keys:
        groups[key[1]].append(key)
    groups = {p: sorted(v, key=lambda k: (seeded_hash('game', k, seed), k), reverse=True)
              for p, v in groups.items()}
    heap = [(totals[p], seeded_hash('player', (p,), seed), p) for p in groups]
    heapq.heapify(heap)
    while heap:
        _, _, player = heapq.heappop(heap)
        yield groups[player].pop()
        if groups[player]:
            heapq.heappush(heap, (totals[player], seeded_hash('player', (player,), seed), player))


def select_additions(states, initial, evaluate, *, goal=33000, seed=10887):
    """Select one rank; evaluate returns independently replayed metadata or None."""
    if (type(seed) is not int or type(goal) is not int or goal < 0
            or any(type(n) is not int or n < 0 for n in initial.values())
            or any(not isinstance(k, tuple) or len(k) != 4 or not all(isinstance(x, str) for x in k)
                   or k[1] not in initial
                   or k[3] not in ('B', 'W') for k in states)
            or len({k[0] for k in states}) > 1
            or not set(states.values()) <= {'complete', 'partial', 'unknown', 'confirmed_not_extracted'}):
        raise ValueError('Invalid source coverage selection contract')
    current = dict(initial)
    need = max(0, goal-sum(initial.values()))
    if not need:
        return [], current
    resolved, selected = {}, []

    def resolve(key):
        if key not in resolved:
            result = evaluate(key)
            if result is not None and (tuple(result['key']) != key
                    or not result['eligible_turns'] or not isinstance(result['missing_turns'], (list, tuple))):
                raise ValueError('Replayed source identity or target set differs')
            resolved[key] = result
        return resolved[key]

    def accept(key, phase):
        nonlocal need
        result = resolve(key)
        if result is not None:
            selected.append(dict(result, selection_phase=phase))
            current[key[1]] += 1
            need -= 1

    for key in capacity_order((k for k, v in states.items() if v == 'partial'), current, seed):
        if not need:
            break
        accept(key, 'known_partial')
    if need:
        unknown = [k for k, v in states.items() if v == 'unknown']
        for key in sorted(unknown, key=lambda k: (seeded_hash('unknown-check', k, seed), k)):
            resolve(key)
        for phase, missing in [('unknown_free_reuse', False), ('unknown_partial_reuse', True)]:
            keys = (k for k in unknown if resolved[k] is not None
                    and bool(resolved[k]['missing_turns']) == missing)
            for key in capacity_order(keys, current, seed):
                if not need:
                    break
                accept(key, phase)
    if need:
        keys = (k for k, v in states.items() if v == 'confirmed_not_extracted')
        for key in capacity_order(keys, current, seed):
            if not need:
                break
            accept(key, 'never_mapped')
    if need:
        raise ValueError(f'Insufficient independently replayed eligible games: need {need}')
    return selected, current
