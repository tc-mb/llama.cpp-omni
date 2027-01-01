"""CPU-only check of Q4_K and Q6_K block ownership and accumulation order.

Run without GGUF, CUDA or any live service. This does not evaluate arithmetic.
"""
from itertools import product

def stock_lane(q4, k, n, lane):
    # ggml's stock SM89 single-token launch uses four warps and a shared
    # reduction. The batch kernel maps a complete warp to each token.
    w = 4 if n == 1 else 1
    qi, vdr = 32, 2 if q4 else 1
    groups = []
    for warp in range(w):
        tid = warp*32 + lane
        group = []
        for bx in range(tid // (qi//vdr), k//256, w*32*vdr//qi):
            group.append((bx, vdr * (tid % (qi//vdr))))
        if group:
            groups.append(group)
    return groups


def fused_lane(q4, k, n, lane):
    cols = 16 if q4 else 32
    step = 32//cols
    parts = (1 if q4 else 2) if k == 512 else 4
    if n != 1:
        parts = 1
    groups = [[] for _ in range(parts)]
    for j in range(k//256//step):
        bx = j*step + lane//cols
        qs = (lane % cols) * (2 if q4 else 1)
        groups[j % parts].append((bx, qs))
    return groups


def verify():
    cases = 0
    for q4, k, n in product([True, False], [2048,512], range(1,9)):
        seen = []
        for lane in range(32):
            stock = stock_lane(q4,k,n,lane)
            candidate = fused_lane(q4,k,n,lane)
            assert stock == candidate, (q4,k,n,lane,stock,candidate)
            seen.extend(pair for group in candidate for pair in group)
            cases += 1
        assert sorted(seen) == list(product(range(k//256),range(0,32,2 if q4 else 1)))
    print("Matching lane ownership and non-empty reduction groups:",cases)


if __name__ == "__main__":
    verify()
