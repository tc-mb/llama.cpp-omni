"""CPU-only check for the per-lane sorting rule against argsort.cu."""
from random import Random


def compare(a):
    n = len(a)
    old = list(range(256))
    lane = old.copy()
    for i in range(1, 9):
        k = 1 << i
        j = k >> 1
        while j:
            before = lane.copy()
            for t in range(256):
                other = t ^ j
                # Original GGML: one thread issues both writes.
                if other > t:
                    x, y = old[t], old[other]
                    if t & k:
                        swap = y >= n or (x < n and a[x] > a[y])
                    else:
                        swap = x >= n or (y < n and a[x] < a[y])
                    if swap:
                        old[t], old[other] = y, x
                # Candidate: both lanes independently choose their output.
                x, y = before[t], before[other]
                want_max = (t & k == 0) == (t & j == 0)
                if want_max:
                    swap = x >= n or (y < n and a[x] < a[y])
                else:
                    swap = y >= n or (x < n and a[x] > a[y])
                if swap:
                    lane[t] = y
            if old != lane:
                raise ValueError((n, k, j, old[:8], lane[:8]))
            j >>= 1
    return lane[:8]


if __name__ == "__main__":
    rng = Random(1824)
    count = 0
    for n in range(129, 256):
        for a in ([0] * n, [0] * (n-1) + [1], [1] * 7 + [0] * (n-7),
                  [rng.randrange(5) for _ in range(n)], [rng.random() for _ in range(n)]):
            ids = compare(a)
            if [a[t] for t in ids] != sorted(a, reverse=True)[:8]:
                raise ValueError((n,ids))
            count += 1
    print(f"Identical ID permutations at all 36 bitonic stages for {count} input rows")
