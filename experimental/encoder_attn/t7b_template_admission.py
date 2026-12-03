"""T7b (host only, no torch): template-aware admission. Real tokens per step vs #templates.

Admission: FIFO, add the next request while the step still fits some template in the set
and len < max_num_seqs; otherwise close the step (vLLM stops at the first misfit too).
Templates are added greedily, each time the one that most raises real tokens per step.
Baselines: today's rectangle at mns=4 (one template) and raw-token packing (no padding,
the unreachable ideal for a 2048 body).

Extent classes: pow2 (64,128,256,512) or fine (64,128,192,256,384,512).
"""

import random
import sys

BODY = 2048
CLASSES = {"pow2": (64, 128, 256, 512), "fine": (64, 128, 192, 256, 384, 512)}


def templates(exts):
    out = []

    def rec(i, rest, acc):
        if i == len(exts) - 1:
            if rest % exts[i] == 0:
                out.append((*acc, rest // exts[i]))
            return
        for w in range(rest // exts[i] + 1):
            rec(i + 1, rest - w * exts[i], (*acc, w))

    rec(0, BODY, ())
    return out


def fits(step, tpl, exts):
    free = list(tpl)
    for n in sorted(step, reverse=True):
        for j, e in enumerate(exts):
            if e >= n and free[j] > 0:
                free[j] -= 1
                break
        else:
            return False
    return True


def tokens_per_step(lens, tset, exts, mns):
    steps, cur = 0, []
    for n in lens:
        trial = cur + [n]
        if len(trial) <= mns and any(fits(trial, t, exts) for t in tset):
            cur = trial
        else:
            steps += 1
            cur = [n]
    steps += bool(cur)
    return sum(lens) / steps


def traffic(name, rng, k):
    if name == "mix70/30":
        return [rng.randint(32, 128) if rng.random() < 0.7 else rng.randint(256, 512) for _ in range(k)]
    if name == "uniform16-512":
        return [rng.randint(16, 512) for _ in range(k)]
    return [rng.randint(16, 200) for _ in range(k)]


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    for tname in ("mix70/30", "uniform16-512", "short16-200"):
        lens = traffic(tname, random.Random(0), k)
        rect4 = tokens_per_step(lens, [(0, 0, 0, 4)], (64, 128, 256, 512), 4)
        raw, steps, tok = 0, 0, 0
        for n in lens:
            if tok + n > BODY:
                steps, tok = steps + 1, 0
            tok += n
        raw = sum(lens) / (steps + 1)
        print(f"[{tname}] body fill: rect mns=4 {rect4 / BODY:.0%}, raw-token ideal {raw / BODY:.0%}")
        for cname, exts in CLASSES.items():
            cands, tset, row = templates(exts), [], []
            for _ in range(6):
                best = max(cands, key=lambda t: tokens_per_step(lens, tset + [t], exts, 32))
                tset.append(best)
                row.append(f"{len(tset)}:{tokens_per_step(lens, tset, exts, 32) / BODY:.0%}")
            print(f"    {cname:4s} extents {exts}: fill by #templates {' '.join(row)}")
            print(f"         templates {tset}")


if __name__ == "__main__":
    main()
