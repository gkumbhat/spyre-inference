"""T13 (Spyre, profiler build): device time per kernel for one granite-278m step, rect vs ragged.

In-process engine (as T0) so the ragged monkeypatch reaches the worker. For each mix and mode,
5 steps run under torch.profiler (CPU + PrivateUse1); kernels are grouped by name with their
device time per step. Shows whether the ragged path's out-projection pays a layout conversion
(T12 item 1) and where the rest of ragged's cost sits.
"""

import collections
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

MIXES = {"4x300": [300] * 4, "mixed8": [480, 350, 200, 120, 90, 60, 40, 30]}
STEPS = 5


def main():
    import torch
    from torch.profiler import ProfilerActivity, profile
    from vllm import LLM
    from vllm.inputs import TokensPrompt

    import spyre_inference.v1.attention.backends.spyre_encoder_attn as enc

    llm = LLM(model="ibm-granite/granite-embedding-278m-multilingual", max_model_len=512,
              max_num_seqs=8, runner="pooling")
    orig = enc.encoder_rectangle_for_batch
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/t13"
    os.makedirs(out_dir, exist_ok=True)

    for name, lens in MIXES.items():
        p = [TokensPrompt(prompt_token_ids=[5 + (i % 1000) for i in range(n)]) for n in lens]
        for mode in ("rect", "ragged"):
            enc.encoder_rectangle_for_batch = orig if mode == "rect" else (lambda *a, **k: None)
            for _ in range(3):
                llm.embed(p, use_tqdm=False)
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
                for _ in range(STEPS):
                    llm.embed(p, use_tqdm=False)
            path = f"{out_dir}/{name}_{mode}.json"
            prof.export_chrome_trace(path)
            enc.encoder_rectangle_for_batch = orig
            import json

            ev = json.load(open(path))["traceEvents"]
            dev = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
            per, cnt = collections.defaultdict(float), collections.Counter()
            for e in dev:
                key = e["name"].split("#")[0].replace("spyre_kernel_v1_", "")
                key = key[:-17] if e["cat"] == "kernel" and len(key) > 17 else e["cat"] + ":" + e["name"][:30]
                per[key] += e["dur"] / STEPS
                cnt[key] += 1
            total = sum(per.values())
            print(f"=== {name} {mode}: device {total / 1e3:.3f} ms/step, "
                  f"{sum(1 for e in dev if e['cat'] == 'kernel') / STEPS:.0f} kernels/step", flush=True)
            for k, v in sorted(per.items(), key=lambda kv: -kv[1])[:14]:
                print(f"    {v / 1e3:7.3f} ms  x{cnt[k] / STEPS:5.1f}  {k[:110]}", flush=True)


if __name__ == "__main__":
    main()
