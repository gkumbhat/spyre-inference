"""T0 (Spyre): end-to-end embed latency per batch, rectangle vs forced-ragged, same engine.

One engine (max_num_seqs=8 so ragged groups are declared and warmed), in-process so the
monkeypatch reaches the worker. Each mix is one scheduler step (fits the 2048 body).

  python t0_e2e_rect_vs_ragged.py [--model ibm-granite/granite-embedding-278m-multilingual]
"""

import argparse
import os
import statistics
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

MIXES = {
    "4x512": [512] * 4,
    "4x300": [300] * 4,
    "8x200": [200] * 8,
    "6x300": [300] * 6,
    "mixed8": [480, 350, 200, 120, 90, 60, 40, 30],
    "1x64": [64],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ibm-granite/granite-embedding-278m-multilingual")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--mns", type=int, default=8)
    args = ap.parse_args()

    from vllm import LLM
    from vllm.inputs import TokensPrompt

    import spyre_inference.v1.attention.backends.spyre_encoder_attn as enc

    llm = LLM(model=args.model, max_model_len=512, max_num_seqs=args.mns, runner="pooling")
    orig = enc.encoder_rectangle_for_batch

    def prompts(lens):
        # Token 5..: avoids special ids; the model adds none for TokensPrompt.
        return [TokensPrompt(prompt_token_ids=[5 + (i % 1000) for i in range(n)]) for n in lens]

    for name, lens in MIXES.items():
        res = {}
        for mode in ("rect", "ragged"):
            enc.encoder_rectangle_for_batch = orig if mode == "rect" else (lambda *a, **k: None)
            p = prompts(lens)
            llm.embed(p, use_tqdm=False)
            ts = []
            for _ in range(args.iters):
                t = time.perf_counter()
                out = llm.embed(p, use_tqdm=False)
                ts.append((time.perf_counter() - t) * 1e3)
            res[mode] = statistics.median(ts)
            res[mode + "_vec"] = out[0].outputs.embedding[:4]
        enc.encoder_rectangle_for_batch = orig
        print(
            f"{name:8s} rect={res['rect']:.2f}ms ragged={res['ragged']:.2f}ms "
            f"ragged/rect={res['ragged'] / res['rect']:.2f}x  "
            f"emb0 rect={[round(x, 4) for x in res['rect_vec']]} "
            f"ragged={[round(x, 4) for x in res['ragged_vec']]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
