"""T17 (Spyre): per-step latency of one engine step, three plans for the same batch.

  rect    today's rectangle (one request per lane, key-pad mask) where the batch fits one
  packed  pack-only: every step bin-packed under the block-diagonal mask, even one per lane
  ragged  today's ragged groups (gather -> SDPA -> scatter per extent group)

One engine with SPYRE_ENCODER_BINPACK=1 (so the block-mask graphs are warmed), in-process
so the monkeypatches reach the worker. Median of 15 steps per batch; embeddings compared.
"""

import os
import statistics
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("SPYRE_ENCODER_BINPACK", "1")

MIXES = {
    "4x512": [512] * 4,
    "4x300": [300] * 4,
    "4x100": [100] * 4,
    "mixed8": [480, 350, 200, 120, 90, 60, 40, 30],
    "1x500+20x60": [500] + [60] * 20,
    "20x100": [100] * 20,
    "32x60": [60] * 32,
}


def main():
    import torch
    from vllm import LLM
    from vllm.inputs import TokensPrompt

    import spyre_inference.v1.attention.backends.spyre_encoder_attn as enc

    llm = LLM(model="ibm-granite/granite-embedding-278m-multilingual", max_model_len=512,
              max_num_seqs=32, runner="pooling")
    rect_fn, pack_fn = enc.encoder_rectangle_for_batch, enc.encoder_pack
    modes = {
        "rect": (rect_fn, lambda *a, **k: None),
        "packed": (lambda *a, **k: None, pack_fn),
        "ragged": (lambda *a, **k: None, lambda *a, **k: None),
    }
    for name, lens in MIXES.items():
        prompts = [TokensPrompt(prompt_token_ids=[5 + ((7 * j + i) % 1000) for i in range(n)])
                   for j, n in enumerate(lens)]
        res, vecs = {}, {}
        for mode, (rect, pack) in modes.items():
            enc.encoder_rectangle_for_batch, enc.encoder_pack = rect, pack
            if mode == "rect" and rect_fn(len(lens), max(lens), [(64, 32), (128, 16), (256, 8), (512, 4)]) is None:
                continue
            llm.embed(prompts, use_tqdm=False)
            ts = []
            for _ in range(15):
                t = time.perf_counter()
                out = llm.embed(prompts, use_tqdm=False)
                ts.append((time.perf_counter() - t) * 1e3)
            res[mode] = statistics.median(ts)
            vecs[mode] = torch.stack([torch.tensor(o.outputs.embedding) for o in out])
        enc.encoder_rectangle_for_batch, enc.encoder_pack = rect_fn, pack_fn
        base = res.get("rect", res["packed"])
        cos = min(torch.nn.functional.cosine_similarity(vecs["packed"], v, dim=1).min().item()
                  for v in vecs.values())
        print(f"{name:12s} " + "  ".join(f"{m}={t:.2f}ms ({t / base:.2f}x)" for m, t in res.items())
              + f"  min cos vs packed {cos:.5f}", flush=True)


if __name__ == "__main__":
    main()
