"""T0b (Spyre): throughput on mixed-length traffic, one engine config per process.

256 requests, fixed seed: 70% short (32..128 tokens), 30% long (256..512). All submitted at
once to llm.embed, so the scheduler packs steps as it would under load.

  python t0b_throughput_mix.py --mns 4                  # today's default: rectangle
  python t0b_throughput_mix.py --mns 32                 # ragged reachable (natural dispatch)
  python t0b_throughput_mix.py --mns 32 --force-ragged  # every step ragged
"""

import argparse
import os
import random
import statistics
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ibm-granite/granite-embedding-278m-multilingual")
    ap.add_argument("--mns", type=int, required=True)
    ap.add_argument("--force-ragged", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    from vllm import LLM
    from vllm.inputs import TokensPrompt

    import spyre_inference.v1.attention.backends.spyre_encoder_attn as enc

    rng = random.Random(0)
    lens = [rng.randint(32, 128) if rng.random() < 0.7 else rng.randint(256, 512) for _ in range(256)]
    prompts = [TokensPrompt(prompt_token_ids=[5 + (i % 1000) for i in range(n)]) for n in lens]

    llm = LLM(model=args.model, max_model_len=512, max_num_seqs=args.mns, runner="pooling")
    if args.force_ragged:
        enc.encoder_rectangle_for_batch = lambda *a, **k: None
    llm.embed(prompts[:32], use_tqdm=False)
    ts = []
    for _ in range(args.reps):
        t = time.perf_counter()
        llm.embed(prompts, use_tqdm=False)
        ts.append(time.perf_counter() - t)
    med = statistics.median(ts)
    print(
        f"T0b mns={args.mns} force_ragged={args.force_ragged}: {len(lens) / med:.2f} req/s "
        f"({sum(lens) / med:.0f} tok/s), runs={[round(t, 3) for t in ts]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
