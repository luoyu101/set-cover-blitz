import sys
import random
sys.setrecursionlimit(10000)

def solve_one(U, masks):
    full = (1 << U) - 1
    if U == 0:
        return 0
    union = 0
    uniq = []
    seen = set()
    for m in masks:
        m &= full
        if m and m not in seen:
            seen.add(m)
            uniq.append(m)
            union |= m
    if union != full:
        return -1
    # Remove dominated subsets: keep maximal masks only.
    uniq.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in uniq:
        for k in kept:
            if m | k == k:  # m subset of k
                break
        else:
            kept.append(m)
    masks = kept
    if masks and masks[0] == full:
        return 1
    # Element dominance reduction: if every set covering e also covers f,
    # f is redundant (covering e covers f automatically). Keep only
    # elements minimal by covering-set signature; equal signatures keep one.
    sig = [0] * U
    for i, m in enumerate(masks):
        mm = m
        while mm:
            lsb = mm & -mm
            sig[lsb.bit_length() - 1] |= 1 << i
            mm ^= lsb
    keep_elems = 0
    for f in range(U):
        redundant = False
        for e in range(U):
            if e == f:
                continue
            if sig[e] | sig[f] == sig[f]:  # sig[e] subset of sig[f]
                if sig[e] != sig[f] or e < f:
                    redundant = True
                    break
        if not redundant:
            keep_elems |= 1 << f
    if keep_elems != full:
        full = keep_elems
        masks = [m & full for m in masks]
        # re-remove dominated after reduction
        masks.sort(key=lambda m: -m.bit_count())
        kept2 = []
        for m in masks:
            if m:
                for k in kept2:
                    if m | k == k:
                        break
                else:
                    kept2.append(m)
        masks = kept2
        if masks and masks[0] == full:
            return 1

    # --- Upper bounds: several genuinely different greedy variants ---
    def greedy_pick(uncovered, tie):
        # tie: 0 = first max, 1 = last max, 2 = max cover then smallest mask,
        #      3 = max cover weighted by rarity of covered elements
        best_m = 0
        best_key = None
        for m in masks:
            c = (m & uncovered).bit_count()
            if not c:
                continue
            if tie == 0:
                key = (c,)
                better = best_key is None or key > best_key
            elif tie == 1:
                key = (c,)
                better = best_key is None or key >= best_key
            elif tie == 2:
                key = (c, -m.bit_count())
                better = best_key is None or key > best_key
            else:
                # rarity: sum of 1/(#sets covering e) over newly covered e
                s = 0.0
                mm = m & uncovered
                while mm:
                    lsb = mm & -mm
                    s += rarity[lsb.bit_length() - 1]
                    mm ^= lsb
                key = (s, c)
                better = best_key is None or key > best_key
            if better:
                best_key = key
                best_m = m
        return best_m

    # rarity needs covering counts; compute before greedy variant 3
    cover_count = [0] * U
    for m in masks:
        mm = m
        while mm:
            lsb = mm & -mm
            cover_count[lsb.bit_length() - 1] += 1
            mm ^= lsb
    rarity = [1.0 / c if c else 0.0 for c in cover_count]

    def greedy(tie):
        uncovered = full
        chosen = []
        while uncovered:
            m = greedy_pick(uncovered, tie)
            chosen.append(m)
            uncovered &= ~m
        # redundant-set removal, last to first
        for i in range(len(chosen) - 1, -1, -1):
            rest = 0
            for j, m in enumerate(chosen):
                if j != i:
                    rest |= m
            if rest == full:
                chosen.pop(i)
        return len(chosen)

    def randomized_greedy(trials=60):
        rng = random.Random(12345)
        best_r = None
        for _ in range(trials):
            uncovered = full
            chosen = []
            while uncovered:
                cand = []
                for m in masks:
                    c = (m & uncovered).bit_count()
                    if c:
                        cand.append((c, m))
                cand.sort(key=lambda x: -x[0])
                top = cand[:3]
                # weighted pick among top-3 by cover size
                total = sum(c for c, _ in top)
                r = rng.uniform(0, total)
                pick = top[-1][1]
                acc = 0
                for c, m in top:
                    acc += c
                    if r <= acc:
                        pick = m
                        break
                chosen.append(pick)
                uncovered &= ~pick
            for i in range(len(chosen) - 1, -1, -1):
                rest = 0
                for j, m in enumerate(chosen):
                    if j != i:
                        rest |= m
                if rest == full:
                    chosen.pop(i)
            if best_r is None or len(chosen) < best_r:
                best_r = len(chosen)
        return best_r

    best = min(greedy(0), greedy(1), greedy(2), greedy(3))
    simple_lb = (full.bit_count() + masks[0].bit_count() - 1) // masks[0].bit_count()
    if best == simple_lb:
        return best
    # Only spend randomized trials when instance is non-trivial
    if U >= 15 and best > simple_lb:
        best = min(best, randomized_greedy(trials=25 if best - simple_lb <= 2 else 10))
        if best == simple_lb:
            return best

    # Element -> masks covering it, pre-sorted by size descending
    covering = [[] for _ in range(U)]
    for m in masks:  # masks already size-descending
        mm = m
        while mm:
            lsb = mm & -mm
            covering[lsb.bit_length() - 1].append(m)
            mm ^= lsb

    max_size = masks[0].bit_count()

    conflict = [0] * U
    for m in masks:
        mm = m
        elems = []
        while mm:
            lsb = mm & -mm
            elems.append(lsb.bit_length() - 1)
            mm ^= lsb
        for e in elems:
            conflict[e] |= m

    packing_cache = {}

    def packing_lb(uncovered):
        cached = packing_cache.get(uncovered)
        if cached is not None:
            return cached
        cnt = 0
        rest = uncovered
        while rest:
            mm = rest
            chosen = -1
            chosen_deg = 10 ** 9
            while mm:
                lsb = mm & -mm
                e = lsb.bit_length() - 1
                deg = (conflict[e] & rest).bit_count()
                if deg < chosen_deg:
                    chosen_deg = deg
                    chosen = e
                    if deg == 1:
                        break
                mm ^= lsb
            cnt += 1
            rest &= ~conflict[chosen]
        packing_cache[uncovered] = cnt
        return cnt

    visited = {}

    def dfs(uncovered, depth):
        nonlocal best
        if not uncovered:
            if depth < best:
                best = depth
            return
        lb = (uncovered.bit_count() + max_size - 1) // max_size
        if depth + lb >= best:
            return
        prev = visited.get(uncovered)
        if prev is not None and prev <= depth:
            return
        visited[uncovered] = depth
        # packing bound only when simple bound is close to best
        if depth + lb >= best - 2:
            if depth + packing_lb(uncovered) >= best:
                return
        # choose uncovered element with fewest covering masks
        mm = uncovered
        chosen_opts = None
        while mm:
            lsb = mm & -mm
            opts = covering[lsb.bit_length() - 1]
            if chosen_opts is None or len(opts) < len(chosen_opts):
                chosen_opts = opts
                if len(opts) == 1:
                    break
            mm ^= lsb
        if len(chosen_opts) > 4:
            ordered = sorted(chosen_opts, key=lambda m: -(m & uncovered).bit_count())
        else:
            ordered = chosen_opts  # already size-descending
        for m in ordered:
            dfs(uncovered & ~m, depth + 1)
            if depth + lb >= best:
                return

    dfs(full, 0)
    return best

def read_input():
    # Compatible input: file path argument, else .in file in
    # MAKEFUN_INPUT_DIR (or /input), else stdin.
    import os
    if len(sys.argv) > 1:
        with open(sys.argv[1], "rb") as f:
            return f.read(), os.path.basename(sys.argv[1])
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    try:
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not files:
            files = sorted(os.listdir(in_dir))
        if files:
            with open(os.path.join(in_dir, files[0]), "rb") as f:
                return f.read(), files[0]
    except OSError:
        pass
    return sys.stdin.buffer.read(), "input.in"


def main():
    raw, in_name = read_input()
    data = list(map(int, raw.split()))
    if not data:
        return
    t = data[0]
    out = []
    idx = 1
    n = len(data)
    for _ in range(t):
        if idx >= n:
            break
        U = data[idx]; M = data[idx + 1]; idx += 2
        masks = []
        for _ in range(M):
            if idx >= n:
                break
            k = data[idx]; idx += 1
            mask = 0
            for _ in range(k):
                if idx < n:
                    e = data[idx]; idx += 1
                    if 0 <= e < U:
                        mask |= 1 << e
            masks.append(mask)
        out.append(str(solve_one(U, masks)))
    result = "\n".join(out)
    if result:
        result += "\n"
    sys.stdout.write(result)
    import os
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if out_dir and os.path.isdir(out_dir):
        out_name = os.path.splitext(in_name)[0] + ".out"
        try:
            with open(os.path.join(out_dir, out_name), "w") as f:
                f.write(result)
        except OSError:
            pass

if __name__ == "__main__":
    main()
