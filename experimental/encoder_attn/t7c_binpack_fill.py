"""T7c (host only, no torch): body fill and requests/step, today's rectangle vs bin-packing.

FIFO admission (stop at the first request that does not fit), 2048-row body:
  rect     today's default: max_num_seqs=4, one request per 512-row lane
  binpack  4 bins of 512, first-fit decreasing, up to 64 requests per step
  +adapt   binpack, plus how often the step's longest request allows bins <= 256
"""

import random

BODY, E = 2048, 512


def fits(step):
    free = [E] * (BODY // E)
    for n in sorted(step, reverse=True):
        b = next((b for b in range(len(free)) if free[b] >= n), None)
        if b is None:
            return False
        free[b] -= n
    return True


def simulate(lens, admit, cap):
    steps, cur = [], []
    for n in lens:
        if len(cur) < cap and admit(cur + [n]):
            cur.append(n)
        else:
            steps.append(cur)
            cur = [n]
    steps.append(cur)
    return steps


TRAFFIC = {
    "all long 257-512": lambda r: r.randint(257, 512),
    "long-ish 200-512": lambda r: r.randint(200, 512),
    "uniform 16-512": lambda r: r.randint(16, 512),
    "70% 32-128 / 30% 256-512": lambda r: r.randint(32, 128) if r.random() < 0.7 else r.randint(256, 512),
    "short 16-200": lambda r: r.randint(16, 200),
}

print(f"{'traffic':28s} {'rect: fill, req/step':>22s} {'binpack: fill, req/step':>25s} "
      f"{'gain':>6s} {'steps with max<=256':>20s}")
for name, gen in TRAFFIC.items():
    r = random.Random(0)
    lens = [gen(r) for _ in range(4000)]
    rect = simulate(lens, lambda s: len(s) <= 4, 4)
    bp = simulate(lens, fits, 64)
    fill = lambda st: sum(map(sum, st)) / (len(st) * BODY)  # noqa: E731
    small = sum(max(s) <= 256 for s in bp) / len(bp)
    print(f"{name:28s} {fill(rect):>12.0%}, {len(lens) / len(rect):>5.1f}   "
          f"{fill(bp):>14.0%}, {len(lens) / len(bp):>5.1f}   {len(rect) / len(bp):>5.2f}x {small:>19.0%}")
