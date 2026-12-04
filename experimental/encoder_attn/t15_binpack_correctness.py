"""T15 (Spyre): bin-packed encoder steps give the same embeddings as one request at a time.

One engine, SPYRE_ENCODER_BINPACK=1, max_num_seqs=32. Each mix is one step wider than a
rectangle's lanes, so it is bin-packed; the reference embeds each prompt alone (one per
lane, the plain rectangle). Checks cosine similarity and that the step really packed.
"""

import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("SPYRE_ENCODER_BINPACK", "1")
os.environ.setdefault("SPYRE_COMPILE_GUARD", "error")

MIXES = {
    "1x500+20x60": [500] + [60] * 20,
    "mixed8": [480, 350, 200, 120, 90, 60, 40, 30],
    "20x100": [100] * 20,
    "12x150": [150] * 12,
    "32x64": [64] * 32,
}


def main():
    import torch
    from vllm import LLM
    from vllm.inputs import TokensPrompt

    import spyre_inference.v1.attention.backends.spyre_encoder_attn as enc

    llm = LLM(model="ibm-granite/granite-embedding-278m-multilingual", max_model_len=512,
              max_num_seqs=32, runner="pooling")
    seen = []
    orig = enc.build_encoder_plan

    def spy(*a, **k):
        plan = orig(*a, **k)
        seen.append(getattr(plan, "row_starts", "ragged") is not None if not isinstance(plan, list) else "ragged")
        return plan

    enc.build_encoder_plan = spy
    worst = 1.0
    for name, lens in MIXES.items():
        prompts = [TokensPrompt(prompt_token_ids=[5 + ((7 * j + i) % 1000) for i in range(n)])
                   for j, n in enumerate(lens)]
        seen.clear()
        batch = [torch.tensor(o.outputs.embedding) for o in llm.embed(prompts, use_tqdm=False)]
        packed = list(seen)
        seen.clear()
        alone = [torch.tensor(llm.embed([p], use_tqdm=False)[0].outputs.embedding) for p in prompts]
        cos = min(torch.nn.functional.cosine_similarity(a, b, dim=0).item() for a, b in zip(batch, alone))
        worst = min(worst, cos)
        print(f"{name:12s} steps packed={packed} singles={sorted(set(map(str, seen)))} min cos {cos:.6f}",
              flush=True)
    print(f"WORST min cos {worst:.6f}", flush=True)


if __name__ == "__main__":
    main()
