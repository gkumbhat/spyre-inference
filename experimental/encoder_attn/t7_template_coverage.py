"""T7 (host only, no torch): how many segment templates cover scheduler-packed steps.

Steps are packed FIFO under a 2048-token budget and max_num_seqs (vLLM's pooling admission,
no chunking: stop at the first request that does not fit). A template is a slot count per
extent class (64, 128, 256, 512) with sum(extent * slots) == 2048. A step fits a template
if requests, longest first, can each take a free slot of extent >= their length.

Templates are chosen greedily: the one covering the most uncovered steps, then the next.
Reports coverage and padded/real attention work for 1..8 templates.
"""

import itertools
import random

BODY, EXTENTS = 2048, (512, 256, 128, 64)


def ext(n):
    e = 64
    while e < n:
        e *= 2
    return e


def all_templates():
    out = []
    for w512 in range(BODY // 512 + 1):
        for w256 in range((BODY - 512 * w512) // 256 + 1):
            for w128 in range((BODY - 512 * w512 - 256 * w256) // 128 + 1):
                rest = BODY - 512 * w512 - 256 * w256 - 128 * w128
                out.append((w512, w256, w128, rest // 64))
    return out


def fits(step, tpl):
    free = dict(zip(EXTENTS, tpl))
    for n in sorted(step, reverse=True):
        for e in sorted(EXTENTS):
            if e >= n and free[e] > 0:
                free[e] -= 1
                break
        else:
            return False
    return True


def steps_from(lens, mns):
    steps, cur, tok = [], [], 0
    for n in lens:
        if len(cur) == mns or tok + n > BODY:
            steps.append(cur)
            cur, tok = [], 0
        cur.append(n)
        tok += n
    if cur:
        steps.append(cur)
    return steps


def traffic(name, rng, k=4000):
    if name == "70% 32-128 / 30% 256-512":
        return [rng.randint(32, 128) if rng.random() < 0.7 else rng.randint(256, 512) for _ in range(k)]
    if name == "uniform 16-512":
        return [rng.randint(16, 512) for _ in range(k)]
    if name == "short 16-200":
        return [rng.randint(16, 200) for _ in range(k)]
    raise KeyError(name)


def main():
    tpls = all_templates()
    print(f"{len(tpls)} possible templates for body {BODY}")
    for tname in ("70% 32-128 / 30% 256-512", "uniform 16-512", "short 16-200"):
        rng = random.Random(0)
        for mns in (4, 32):
            steps = steps_from(traffic(tname, rng), mns)
            uncovered, chosen = set(range(len(steps))), []
            fit = {t: {i for i, s in enumerate(steps) if fits(s, t)} for t in tpls}
            for _ in range(8):
                best = max(tpls, key=lambda t: len(fit[t] & uncovered))
                if not fit[best] & uncovered:
                    break
                chosen.append(best)
                uncovered -= fit[best]
            cov = []
            covered = set()
            for i, t in enumerate(chosen, 1):
                covered |= fit[t]
                cov.append(f"{i}:{100 * len(covered) / len(steps):.0f}%")
            real = sum(n for s in steps for n in s)
            print(f"[{tname}] mns={mns:2d} steps={len(steps)} real tokens/step="
                  f"{real / len(steps):.0f} coverage by #templates {' '.join(cov)}")
            print(f"    templates (w512,w256,w128,w64): {chosen}")


if __name__ == "__main__":
    main()
