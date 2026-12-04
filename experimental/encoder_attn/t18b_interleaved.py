"""T18b (Spyre): rect vs forced-packed per-step wall time, modes interleaved (A B A B ...).

T17 ran each mode once in a fixed order; T18's profile disagreed with it, so this
alternates modes over 6 rounds of 10 steps and reports the median per mode, plus the
host cost of building and uploading the block mask alone.
"""

import os
import statistics
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("SPYRE_ENCODER_BINPACK", "1")

MIXES = {"4x512": [512] * 4, "4x300": [300] * 4, "8x200": [200] * 8, "16x100": [100] * 16}


def main():
    import torch
    from vllm import LLM
    from vllm.inputs import TokensPrompt

    import spyre_inference.v1.attention.backends.spyre_encoder_attn as enc

    llm = LLM(model="ibm-granite/granite-embedding-278m-multilingual", max_model_len=512,
              max_num_seqs=32, runner="pooling")
    rect_fn = enc.encoder_rectangle_for_batch
    for E, W in ((512, 4), (256, 8), (128, 16)):
        lens, starts = [E - 12] * W, [i * E for i in range(W)]
        ts = []
        for _ in range(20):
            t = time.perf_counter()
            m = enc.encoder_block_mask(E, W, lens, starts, torch.float16)
            t1 = time.perf_counter()
            m.to("spyre")
            torch.spyre.synchronize() if hasattr(torch, "spyre") else None
            ts.append(((t1 - t) * 1e3, (time.perf_counter() - t1) * 1e3))
        print(f"mask ({W},1,{E},{E}): build {statistics.median(a for a, _ in ts):.3f} ms, "
              f"upload {statistics.median(b for _, b in ts):.3f} ms", flush=True)
    for name, lens in MIXES.items():
        p = [TokensPrompt(prompt_token_ids=[5 + ((7 * j + i) % 1000) for i in range(n)])
             for j, n in enumerate(lens)]
        res = {"rect": [], "packed": []}
        for rnd in range(6):
            for mode in (("rect", "packed") if rnd % 2 == 0 else ("packed", "rect")):
                enc.encoder_rectangle_for_batch = rect_fn if mode == "rect" else (lambda *a, **k: None)
                llm.embed(p, use_tqdm=False)
                for _ in range(10):
                    t = time.perf_counter()
                    llm.embed(p, use_tqdm=False)
                    res[mode].append((time.perf_counter() - t) * 1e3)
        enc.encoder_rectangle_for_batch = rect_fn
        r, k = statistics.median(res["rect"]), statistics.median(res["packed"])
        print(f"{name:8s} rect {r:.2f} ms  packed {k:.2f} ms  ({k / r:.3f}x)", flush=True)


if __name__ == "__main__":
    main()
