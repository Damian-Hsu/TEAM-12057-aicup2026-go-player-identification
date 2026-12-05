"""Select the original residual source extensions in account and source order."""
from collections import defaultdict


def candidates(source_order, known, depth, protected, locator):
    selected = depth['selected_old_classes']
    owners = {known[10*label]['key'][1]:label for label in selected}
    if len(owners) != len(selected):
        raise ValueError('Expected unique residual training accounts')
    blocked = {tuple(key) for key in protected}
    blocked.update(tuple(row['key']) for row in depth['additional_games'])
    occupied = {key[2] for key in blocked}
    proposals = defaultdict(list)
    for row in source_order:
        key = tuple(row)
        if key[1] in owners and key[2] not in occupied and key in locator:
            proposals[owners[key[1]]].append(key)
    return blocked, proposals


def select(selected, blocked, proposals, signatures, *, per_account=25):
    if blocked - signatures.keys():
        raise ValueError('Some protected games lack raw D4 signatures')
    matches = {signatures[key] for key in blocked}
    ids = {key[2] for key in blocked}
    additions = []
    for label in selected:
        count = 0
        for key in proposals[label]:
            signature = signatures.get(key)
            if signature is None or signature in matches or key[2] in ids:
                continue
            matches.add(signature)
            ids.add(key[2])
            additions.append({'key':list(key), 'old_class':label})
            count += 1
            if count == per_account:
                break
    return additions
