import os
import sys

sys.setrecursionlimit(10000)


def solve_one(U, masks_in):
    """Exact minimum set cover for one instance.

    Decision search: compute a lower bound (greedy packing and a static
    size-prefix bound), then test k = lb, lb+1, ...  For each k a small
    beam search first tries to find a cover of k subsets (finding one is
    often the expensive part for plain DFS); if the beam misses, an exact
    depth-first search decides k.  Elements are renumbered by increasing
    degree so the lowest uncovered bit is a minimum-degree element to
    branch on.  The greedy cover size is an upper bound, so the search
    never tests k beyond it.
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
            if m & k == m:
                break
        else:
            masks.append(m)

    # Renumber elements by increasing degree (then average covering-set
    # size), so the lowest uncovered bit is a minimum-degree uncovered
    # element.
    deg = [0] * U
    sz = [0] * U
    for m in masks:
        s = m.bit_count()
        mm = m
        while mm:
            e = (mm & -mm).bit_length() - 1
            deg[e] += 1
            sz[e] += s
            mm &= mm - 1
    order = sorted(range(U), key=lambda e: (deg[e], sz[e]))
    pos = [0] * U
    for new, old in enumerate(order):
        pos[old] = new
    remapped = []
    for m in masks:
        nm = 0
        mm = m
        while mm:
            nm |= 1 << pos[(mm & -mm).bit_length() - 1]
            mm &= mm - 1
        remapped.append(nm)
    masks = remapped

    # Greedy cover: an upper bound, and its subsets are tried first when
    # branching.
    unc = full
    greedy = set()
    ub = 0
    while unc:
        bm = 0
        bg = -1
        for m in masks:
            g = (m & unc).bit_count()
            if g > bg:
                bg = g
                bm = m
        greedy.add(bm)
        unc &= ~bm
        ub += 1

    # Build cov/conflict iterating masks in branch-preference order, so
    # each cov list comes out sorted for free.
    ordered = sorted(masks, key=lambda m: (m not in greedy, -m.bit_count()))
    cov = [[] for _ in range(U)]       # element -> subsets covering it
    conflict = [0] * U                  # element -> elements sharing a subset
    for m in ordered:
        mm = m
        while mm:
            e = (mm & -mm).bit_length() - 1
            cov[e].append(m)
            conflict[e] |= m
            mm &= mm - 1
    cov = [tuple(c) for c in cov]
    conflict = tuple(conflict)

    # Static size bound: r subsets cover at most pref[r] elements.
    sizes = sorted((m.bit_count() for m in masks), reverse=True)
    pref = [0]
    for s in sizes:
        pref.append(pref[-1] + s)

    # Greedy packing bound: elements no two of which share a subset each
    # need their own subset.
    rest = full
    lb = 0
    while rest:
        e = (rest & -rest).bit_length() - 1
        lb += 1
        rest &= ~conflict[e]
    k = 0
    while pref[k] < U:
        k += 1
    if k > lb:
        lb = k
    if ub <= lb:
        return lb

    fail = {}

    def dfs(unc, r, cov=cov, conflict=conflict, pref=pref, fail=fail):
        if not unc:
            return True
        if r == 0 or unc.bit_count() > pref[r]:
            return False
        prev = fail.get(unc)
        if prev is not None and prev >= r:
            return False
        # Packing bound, early exit once it exceeds the budget.
        rest = unc
        cnt = 0
        while rest:
            e = (rest & -rest).bit_length() - 1
            cnt += 1
            if cnt > r:
                fail[unc] = r
                return False
            rest &= ~conflict[e]
        for m in cov[(unc & -unc).bit_length() - 1]:
            if dfs(unc & ~m, r - 1):
                return True
        fail[unc] = r
        return False

    def beam(k, cov=cov, pref=pref):
        # Bounded-width breadth search for a cover of k subsets, keeping
        # the states with the fewest uncovered elements.  Heuristic only:
        # a miss proves nothing, the exact DFS still decides k.
        states = {full}
        for d in range(k):
            r = k - d
            new = set()
            for unc in states:
                if unc.bit_count() > pref[r]:
                    continue
                for m in cov[(unc & -unc).bit_length() - 1]:
                    child = unc & ~m
                    if not child:
                        return True
                    new.add(child)
            if not new:
                return False
            if len(new) > 32:
                new = set(sorted(new, key=lambda x: x.bit_count())[:32])
            states = new
        return False

    k = lb
    while k < ub:
        if beam(k):
            return k
        fail.clear()
        if dfs(full, k):
            return k
        k += 1
    return ub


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
