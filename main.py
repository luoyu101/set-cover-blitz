import os
import sys

sys.setrecursionlimit(10000)


def solve_one(U, masks_in):
    """Exact minimum set cover for one instance.

    Decision search: compute a lower bound, then test k = lb, lb+1, ...
    with a depth-first search for a cover of k subsets.  Branching picks
    the uncovered element with the fewest covering subsets (elements are
    renumbered so that this is simply the lowest uncovered bit).
    Pruning: a static size-prefix bound and a greedy packing bound
    (elements no two of which share a subset each need their own subset).
    """
    full = (1 << U) - 1
    if U == 0:
        return 0
    # Dedupe, drop empty subsets, check feasibility.
    uniq = list({m & full for m in masks_in if m & full})
    union = 0
    for m in uniq:
        union |= m
    if union != full:
        return -1
    # Drop dominated subsets (a subset of another subset is never better).
    uniq.sort(key=lambda m: -m.bit_count())
    masks = []
    for m in uniq:
        for k in masks:
            if m | k == k:
                break
        else:
            masks.append(m)

    # Renumber elements by increasing degree (then conflict size), so the
    # lowest uncovered bit is a minimum-degree uncovered element.
    deg = [0] * U
    conf0 = [0] * U
    for m in masks:
        mm = m
        while mm:
            lsb = mm & -mm
            e = lsb.bit_length() - 1
            deg[e] += 1
            conf0[e] |= m
            mm ^= lsb
    order = sorted(range(U), key=lambda e: (deg[e], conf0[e].bit_count()))
    pos = [0] * U
    for new, old in enumerate(order):
        pos[old] = new
    remapped = []
    for m in masks:
        nm = 0
        mm = m
        while mm:
            lsb = mm & -mm
            nm |= 1 << pos[lsb.bit_length() - 1]
            mm ^= lsb
        remapped.append(nm)
    masks = remapped

    cov = [[] for _ in range(U)]       # element -> subsets covering it
    conflict = [0] * U                  # element -> elements sharing a subset
    for m in masks:
        mm = m
        while mm:
            lsb = mm & -mm
            e = lsb.bit_length() - 1
            cov[e].append(m)
            conflict[e] |= m
            mm ^= lsb
    conflict = tuple(conflict)

    # Order branch options: subsets of one greedy cover first, then by
    # rarity score (sum of 1/degree over elements).  Finding a cover at
    # k = optimum quickly matters as much as pruning the k-1 proof.
    unc = full
    greedy_set = set()
    while unc:
        bm = 0
        bg = -1
        for m in masks:
            g = (m & unc).bit_count()
            if g > bg:
                bg = g
                bm = m
        greedy_set.add(bm)
        unc &= ~bm
    rarity = [1.0 / deg[order[e]] for e in range(U)]
    score = {}
    for m in masks:
        s = 0.0
        mm = m
        while mm:
            lsb = mm & -mm
            s += rarity[lsb.bit_length() - 1]
            mm ^= lsb
        score[m] = s
    cov = [tuple(sorted(c, key=lambda m: (m not in greedy_set, -score[m])))
           for c in cov]

    # Static size bound: r subsets cover at most pref[r] elements.
    sizes = sorted((m.bit_count() for m in masks), reverse=True)
    pref = [0]
    for s in sizes:
        pref.append(pref[-1] + s)

    def packing(unc, need):
        # Greedy maximal set of elements pairwise sharing no subset.
        # Returns early once the count exceeds `need`.
        rest = unc
        cnt = 0
        while rest:
            e = (rest & -rest).bit_length() - 1
            cnt += 1
            if cnt > need:
                return cnt
            rest &= ~conflict[e]
        return cnt

    lb = packing(full, U)
    k = 0
    while pref[k] < U:
        k += 1
    if k > lb:
        lb = k
    if len(greedy_set) <= lb:
        return lb

    def can(k):
        fail = {}

        def dfs(unc, r):
            if not unc:
                return True
            if r == 0:
                return False
            if unc.bit_count() > pref[r]:
                return False
            prev = fail.get(unc)
            if prev is not None and prev >= r:
                return False
            if packing(unc, r) > r:
                fail[unc] = r
                return False
            for m in cov[(unc & -unc).bit_length() - 1]:
                if dfs(unc & ~m, r - 1):
                    return True
            fail[unc] = r
            return False

        return dfs(full, k)

    k = lb
    while not can(k):
        k += 1
    return k


def solve_bytes(raw):
    data = list(map(int, raw.split()))
    if not data:
        return ""
    t = data[0]
    out = []
    idx = 1
    n = len(data)
    for _ in range(t):
        if idx + 1 >= n:
            break
        U = data[idx]
        M = data[idx + 1]
        idx += 2
        masks = []
        for _ in range(M):
            if idx >= n:
                break
            k = data[idx]
            idx += 1
            mask = 0
            for e in data[idx:idx + k]:
                if 0 <= e < U:
                    mask |= 1 << e
            idx += k
            masks.append(mask)
        out.append(str(solve_one(U, masks)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    if in_dir:
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        name = files[0]
        with open(os.path.join(in_dir, name), "rb") as f:
            raw = f.read()
        result = solve_bytes(raw)
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
        if out_dir:
            out_name = os.path.splitext(name)[0] + ".out"
            with open(os.path.join(out_dir, out_name), "w") as f:
                f.write(result)
        else:
            sys.stdout.write(result)
    else:
        sys.stdout.write(solve_bytes(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
