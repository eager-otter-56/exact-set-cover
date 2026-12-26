import sys, os, math

def solve(data: str):
    it = iter(map(int, data.split()))
    try:
        T = next(it)
    except StopIteration:
        return []
    results = []
    for _ in range(T):
        U = next(it)
        M = next(it)
        masks = []
        for _ in range(M):
            k = next(it)
            mask = 0
            for _ in range(k):
                e = next(it)
                if 0 <= e < U:
                    mask |= 1 << e
            if mask:
                masks.append(mask)
        full = (1 << U) - 1
        # deduplicate
        masks = list(set(masks))
        # remove subsets
        masks.sort(key=lambda x: (x.bit_count(), x), reverse=True)
        filtered = []
        for m in masks:
            if not any((m | f) == f for f in filtered):
                filtered.append(m)
        masks = filtered
        if not masks or (masks[0] | 0) != full and all((m | 0) != full for m in masks) and (full != 0 and not any((m | 0) == full for m in masks)):
            # quick union check
            union = 0
            for m in masks:
                union |= m
            if union != full:
                results.append(-1)
                continue
        # build element to subsets map
        elem_subsets = [[] for _ in range(U)]
        max_sz = 0
        for m in masks:
            sz = m.bit_count()
            max_sz = max(max_sz, sz)
            bits = m
            while bits:
                e = (bits & -bits).bit_length() - 1
                elem_subsets[e].append(m)
                bits &= bits - 1
        # neighbor cover per element
        neigh = [0] * U
        for e in range(U):
            for m in elem_subsets[e]:
                neigh[e] |= m
        # packing lower bound function
        def packing(rem, cap):
            c = 0
            while rem:
                if c >= cap:
                    return c + 1
                # pick element with minimal covering set size
                # use lowest set bit for speed
                e = (rem & -rem).bit_length() - 1
                c += 1
                rem &= ~neigh[e]
            return c
        # greedy upper bound
        def greedy():
            rem = full
            used = 0
            while rem:
                # choose subset covering most of rem
                best = None
                best_cov = -1
                for m in masks:
                    cov = (m & rem).bit_count()
                    if cov > best_cov:
                        best_cov = cov
                        best = m
                if best_cov == 0:
                    return None
                used += 1
                rem &= ~best
            return used
        ub = greedy()
        if ub is None:
            results.append(-1)
            continue
        # try forced starts with top few large masks
        masks_by_size = sorted(masks, key=lambda x: x.bit_count(), reverse=True)
        for start_mask in masks_by_size[:3]:
            rem = full & ~start_mask
            used = 1
            while rem:
                best = None
                best_cov = -1
                for m in masks:
                    cov = (m & rem).bit_count()
                    if cov > best_cov:
                        best_cov = cov
                        best = m
                if best_cov == 0:
                    used = None
                    break
                used += 1
                rem &= ~best
            if used is not None:
                ub = min(ub, used)
        # lower bound
        lb = max(math.ceil(U / max_sz), packing(full, 99))
        if lb >= ub:
            results.append(lb)
            continue
        # prepare for dfs
        from functools import lru_cache
        # precompute order of elements by fewest subsets
        elem_order = sorted(range(U), key=lambda e: len(elem_subsets[e]))
        @lru_cache(maxsize=None)
        def dfs(rem, slots):
            if rem == 0:
                return True
            if slots == 0:
                return False
            pc = rem.bit_count()
            if pc > slots * max_sz:
                return False
            if packing(rem, slots) > slots:
                return False
            # choose element with minimal candidates among remaining
            # scan elem_order
            for e in elem_order:
                if rem >> e & 1:
                    chosen = e
                    break
            cand = elem_subsets[chosen]
            # sort candidates by coverage descending
            cand = sorted(cand, key=lambda m: (m & rem).bit_count(), reverse=True)
            for m in cand:
                new_rem = rem & ~m
                if dfs(new_rem, slots - 1):
                    return True
            return False
        ans = None
        for limit in range(lb, ub):
            if dfs(full, limit):
                ans = limit
                break
        results.append(ans if ans is not None else ub)
    return results

def main():
    if os.path.isdir('/input'):
        files = [f for f in os.listdir('/input') if f.endswith('.in')]
        if files:
            in_path = os.path.join('/input', files[0])
            with open(in_path) as f:
                data = f.read()
            out = solve(data)
            os.makedirs('/output', exist_ok=True)
            out_path = os.path.join('/output', files[0][:-3] + '.out')
            with open(out_path, 'w') as f:
                f.write('\n'.join(map(str, out)) + '\n')
            return
    data = sys.stdin.read()
    out = solve(data)
    sys.stdout.write('\n'.join(map(str, out)) + '\n')

if __name__ == '__main__':
    main()
