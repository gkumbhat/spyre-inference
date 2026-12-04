"""T18 (Spyre, profiler build): where a bin-packed step's block-mask cost goes.

Same batch, rect (key-pad mask [W,1,1,E]) vs forced packed (block mask [W,1,E,E]), plus
packed mixed8. Device time per kernel group per step, as T13. BINPACK=1 so both are warmed.
"""

import collections
import json
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("SPYRE_ENCODER_BINPACK", "1")

RUNS = [("4x300", [300] * 4, "rect"), ("4x300", [300] * 4, "packed"),
        ("mixed8", [480, 350, 200, 120, 90, 60, 40, 30], "packed")]
STEPS = 5


def main():
    from torch.profiler import ProfilerActivity, profile
    from vllm import LLM
    from vllm.inputs import TokensPrompt

    import spyre_inference.v1.attention.backends.spyre_encoder_attn as enc

    llm = LLM(model="ibm-granite/granite-embedding-278m-multilingual", max_model_len=512,
              max_num_seqs=32, runner="pooling")
    rect_fn = enc.encoder_rectangle_for_batch
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/t18"
    os.makedirs(out_dir, exist_ok=True)
    for name, lens, mode in RUNS:
        p = [TokensPrompt(prompt_token_ids=[5 + ((7 * j + i) % 1000) for i in range(n)])
             for j, n in enumerate(lens)]
        enc.encoder_rectangle_for_batch = rect_fn if mode == "rect" else (lambda *a, **k: None)
        for _ in range(3):
            llm.embed(p, use_tqdm=False)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
            for _ in range(STEPS):
                llm.embed(p, use_tqdm=False)
        enc.encoder_rectangle_for_batch = rect_fn
        path = f"{out_dir}/{name}_{mode}.json"
        prof.export_chrome_trace(path)
        ev = json.load(open(path))["traceEvents"]
        dev = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
        per, cnt = collections.defaultdict(float), collections.Counter()
        for e in dev:
            key = e["name"].split("#")[0].replace("spyre_kernel_v1_", "")
            key = key[:-17] if e["cat"] == "kernel" and len(key) > 17 else e["cat"] + ":" + e["name"][:30]
            per[key] += e["dur"] / STEPS
            cnt[key] += 1
        ts = sorted(dev, key=lambda e: e["ts"])
        span = (ts[-1]["ts"] + ts[-1]["dur"] - ts[0]["ts"]) / STEPS
        print(f"=== {name} {mode}: device {sum(per.values()) / 1e3:.3f} ms/step, span {span / 1e3:.3f} ms/step, "
              f"{sum(1 for e in dev if e['cat'] == 'kernel') / STEPS:.0f} kernels/step", flush=True)
        for k, v in sorted(per.items(), key=lambda kv: -kv[1])[:10]:
            print(f"    {v / 1e3:7.3f} ms  x{cnt[k] / STEPS:5.1f}  {k[:120]}", flush=True)


if __name__ == "__main__":
    main()
