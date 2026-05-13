from collections import Counter


def pairwise_prf(gold, pred):
    assert len(gold) == len(pred)
    n = len(gold)
    if n < 2:
        return 0.0, 0.0, 0.0

    tp = fp = fn = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_g = gold[i] == gold[j]
            same_p = pred[i] == pred[j]
            if same_p and same_g:
                tp += 1
            elif same_p and not same_g:
                fp += 1
            elif not same_p and same_g:
                fn += 1
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def b_cubed(gold, pred):
    n = len(gold)
    g_count = Counter(gold)
    p_count = Counter(pred)
    intersect = {}
    for g, p in zip(gold, pred):
        intersect[(g, p)] = intersect.get((g, p), 0) + 1

    pre = rec = 0.0
    for g, p in zip(gold, pred):
        common = intersect[(g, p)]
        pre += common / p_count[p]
        rec += common / g_count[g]
    pre /= n
    rec /= n
    f1 = 2 * pre * rec / (pre + rec) if (pre + rec) else 0.0
    return pre, rec, f1
