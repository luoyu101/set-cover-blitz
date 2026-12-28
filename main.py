"""Exact set cover: grader mode uses the first sorted input file; otherwise stdin."""

import os
import sys

sys.setrecursionlimit(10_000)


def solve_one(universe_size, input_sets):
    """Return the minimum number of subsets covering the universe, or -1."""
    full = (1 << universe_size) - 1
    if universe_size == 0:
        return 0

    # Remove duplicate and empty subsets, then reject an uncovered universe.
    subsets = list({subset & full for subset in input_sets if subset & full})
    union = 0
    for subset in subsets:
        union |= subset
    if union != full:
        return -1

    # A subset contained in another can never improve a minimum cover.
    subsets.sort(key=int.bit_count, reverse=True)
    maximal = []
    for subset in subsets:
        if not any(subset & kept == subset for kept in maximal):
            maximal.append(subset)
    subsets = maximal

    # Put low-degree elements at low bit positions. Branching on the first
    # uncovered bit then chooses a least-flexible element.
    degree = [0] * universe_size
    covering_size_sum = [0] * universe_size
    for subset in subsets:
        size = subset.bit_count()
        bits = subset
        while bits:
            bit = bits & -bits
            element = bit.bit_length() - 1
            degree[element] += 1
            covering_size_sum[element] += size
            bits ^= bit

    element_order = sorted(
        range(universe_size), key=lambda e: (degree[e], covering_size_sum[e])
    )
    new_position = [0] * universe_size
    for position, old_element in enumerate(element_order):
        new_position[old_element] = position

    remapped = []
    for subset in subsets:
        mapped = 0
        bits = subset
        while bits:
            bit = bits & -bits
            mapped |= 1 << new_position[bit.bit_length() - 1]
            bits ^= bit
        remapped.append(mapped)
    subsets = remapped

    # Greedy cover gives an upper bound and preferred branching candidates.
    uncovered = full
    greedy_choices = set()
    upper_bound = 0
    while uncovered:
        best_subset = 0
        best_gain = -1
        for subset in subsets:
            gain = (subset & uncovered).bit_count()
            if gain > best_gain:
                best_gain = gain
                best_subset = subset
        greedy_choices.add(best_subset)
        uncovered &= ~best_subset
        upper_bound += 1

    ordered = sorted(
        subsets, key=lambda subset: (subset not in greedy_choices, -subset.bit_count())
    )
    covering = [[] for _ in range(universe_size)]
    conflicts = [0] * universe_size
    for subset in ordered:
        bits = subset
        while bits:
            bit = bits & -bits
            element = bit.bit_length() - 1
            covering[element].append(subset)
            conflicts[element] |= subset
            bits ^= bit
    covering = tuple(tuple(options) for options in covering)
    conflicts = tuple(conflicts)

    # If r sets remain, their total size bounds how many elements they cover.
    sizes = sorted((subset.bit_count() for subset in subsets), reverse=True)
    size_prefix = [0]
    for size in sizes:
        size_prefix.append(size_prefix[-1] + size)

    # Greedily pack elements that share no candidate set; each packed element
    # needs a distinct set, giving a valid (though not always tight) lower bound.
    remaining = full
    lower_bound = 0
    while remaining:
        bit = remaining & -remaining
        element = bit.bit_length() - 1
        lower_bound += 1
        remaining &= ~conflicts[element]
    size_bound = 0
    while size_prefix[size_bound] < universe_size:
        size_bound += 1
    lower_bound = max(lower_bound, size_bound)
    if upper_bound <= lower_bound:
        return lower_bound

    failed = {}

    def decision_dfs(uncovered_mask, slots_left):
        if not uncovered_mask:
            return True
        if slots_left == 0 or uncovered_mask.bit_count() > size_prefix[slots_left]:
            return False
        previously_failed = failed.get(uncovered_mask)
        if previously_failed is not None and previously_failed >= slots_left:
            return False

        # Recompute the packing bound for this residual universe.
        remaining_mask = uncovered_mask
        packing_count = 0
        while remaining_mask:
            bit = remaining_mask & -remaining_mask
            element = bit.bit_length() - 1
            packing_count += 1
            if packing_count > slots_left:
                failed[uncovered_mask] = slots_left
                return False
            remaining_mask &= ~conflicts[element]

        first_element = (uncovered_mask & -uncovered_mask).bit_length() - 1
        for subset in covering[first_element]:
            if decision_dfs(uncovered_mask & ~subset, slots_left - 1):
                return True
        failed[uncovered_mask] = slots_left
        return False

    def beam_search(target):
        """Heuristic cover search; a miss is followed by exact DFS."""
        states = {full}
        for depth in range(target):
            slots_left = target - depth
            next_states = set()
            for uncovered_mask in states:
                if uncovered_mask.bit_count() > size_prefix[slots_left]:
                    continue
                first_element = (uncovered_mask & -uncovered_mask).bit_length() - 1
                for subset in covering[first_element]:
                    child = uncovered_mask & ~subset
                    if not child:
                        return True
                    next_states.add(child)
            if not next_states:
                return False
            if len(next_states) > 32:
                next_states = set(
                    sorted(next_states, key=int.bit_count)[:32]
                )
            states = next_states
        return False

    target = lower_bound
    while target < upper_bound:
        if beam_search(target):
            return target
        failed.clear()
        if decision_dfs(full, target):
            return target
        target += 1
    return upper_bound


def solve_bytes(raw_input):
    """Parse cases; truncated case headers end parsing, truncated set data is partial.

    Out-of-range element IDs are ignored. Empty universes need zero sets,
    while a nonempty universe with no complete union returns -1.
    """
    values = list(map(int, raw_input.split()))
    if not values:
        return ""

    case_count = values[0]
    answers = []
    index = 1
    value_count = len(values)
    for _ in range(case_count):
        if index + 1 >= value_count:
            break
        universe_size, subset_count = values[index : index + 2]
        index += 2
        subsets = []
        for _ in range(subset_count):
            if index >= value_count:
                break
            element_count = values[index]
            index += 1
            subset = 0
            for element in values[index : index + element_count]:
                if 0 <= element < universe_size:
                    subset |= 1 << element
            index += element_count
            subsets.append(subset)
        answers.append(str(solve_one(universe_size, subsets)))
    return "\n".join(answers) + ("\n" if answers else "")


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    input_files = (
        sorted(name for name in os.listdir(input_dir) if name.endswith(".in"))
        if os.path.isdir(input_dir)
        else []
    )

    if input_files:
        input_name = input_files[0]
        with open(os.path.join(input_dir, input_name), "rb") as source:
            result = solve_bytes(source.read())
        if os.path.isdir(output_dir):
            output_name = os.path.splitext(input_name)[0] + ".out"
            with open(os.path.join(output_dir, output_name), "w") as destination:
                destination.write(result)
        else:
            sys.stdout.write(result)
    else:
        sys.stdout.write(solve_bytes(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
