"""Fast version of scripts/vlm_annotate.py: the same staged annotation (same prompts, same frames, same thinking
budget), run with vLLM instead of HF generate, on many clips at once.

    pixi run -e vllm python scripts/vlm_annotate_vllm.py figures/drawercube_v3_close/*_512px.mp4
    pixi run -e vllm python scripts/vlm_annotate_vllm.py --clip-list clips.txt --out-dir outputs/annotations

Why it is faster than the HF script (one 4090, 8 clips, thinking on, 2k budget; HF 4-bit took ~11 min per clip):
  * all clips advance through the 4 stages together; vLLM batches their decoding (continuous batching), so the GPU
    does one weight pass for many clips per token instead of one per clip;
  * prefix caching: every stage re-sends the whole chat (images + video + earlier answers); vLLM reuses the cached
    prefix instead of re-encoding the video and re-reading ~4k prompt tokens each stage;
  * FP8 weights (default; --no-fp8 for bf16): ~10 GB instead of ~19 GB, so ~4x more room for clips in flight
    (KV cache 227k vs 51k tokens) and less weight traffic per token;
  * MTP speculative decoding (default --mtp 2): Qwen3.5's own multi-token-prediction head drafts 2 tokens and the
    model verifies them in one pass. Lossless: the output distribution is unchanged.
Measured, seconds per clip: bf16 1 clip 68; bf16 x8 20.6; fp8 x8 15.5; bf16+MTP x8 37.8 (KV-starved);
fp8+MTP x8 10.7 (default). More clips per run -> lower per-clip time until ~30 clips are in flight.

Output per clip: <clip>.annotation.json (or <out-dir>/<clip stem>.annotation.json), same format as vlm_annotate.py.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_annotate import FORCE_END, MODEL, STAGES, load_clip, split_thinking  # noqa: E402  same prompts/frames


def first_turn_content():
    return [{"type": "text", "text": "First frame of the clip:"}, {"type": "image"},
            {"type": "text", "text": "Last frame of the clip:"}, {"type": "image"},
            {"type": "text", "text": "The whole clip:"}, {"type": "video"}]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clips", nargs="*")
    p.add_argument("--clip-list", help="text file with one clip path per line (added to the positional clips)")
    p.add_argument("--out-dir", help="write annotations here instead of next to each clip")
    p.add_argument("--skip-done", action="store_true", help="skip clips whose annotation file already exists")
    p.add_argument("--fps", type=float, default=8.0, help="frames per second given to the model")
    p.add_argument("--think", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--think-budget", type=int, default=2000,
                   help="max thinking tokens per stage; if the model is still thinking, '</think>' is forced")
    p.add_argument("--answer-tokens", type=int, default=600, help="max tokens for the answer after thinking")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fp8", action=argparse.BooleanOptionalAction, default=True,
                   help="FP8 weights (online quantisation; ~10 GB instead of ~19 GB); --no-fp8 for bf16")
    p.add_argument("--mtp", type=int, default=2, help="speculative tokens from the MTP head (0 = off)")
    p.add_argument("--chunk", type=int, default=64,
                   help="clips per chunk; frames of one chunk are held in RAM and its clips run concurrently")
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-num-seqs", type=int, default=32, help="max clips decoded concurrently")
    p.add_argument("--gpu-mem", type=float, default=0.92, help="fraction of GPU memory vLLM may use")
    p.add_argument("--eager", action="store_true", help="no CUDA graphs (faster start-up, slower decoding)")
    args = p.parse_args()

    clips = list(args.clips)
    if args.clip_list:
        clips += [l.strip() for l in Path(args.clip_list).read_text().splitlines() if l.strip()]
    if not clips:
        p.error("no clips given")

    def out_path(clip):
        name = Path(clip).with_suffix(".annotation.json").name
        return Path(args.out_dir) / name if args.out_dir else Path(clip).with_suffix(".annotation.json")

    if args.skip_done:
        clips = [c for c in clips if not out_path(c).exists()]
        print(f"{len(clips)} clips left to annotate", flush=True)
    if args.out_dir:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if not clips:
        return

    # FlashInfer's top-k/top-p sampler JIT-compiles with the system nvcc, which is too old here; vLLM's PyTorch
    # sampler is equivalent. The engine subprocess inherits these.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")     # cuda:0 = the 4090, as nvidia-smi numbers it
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL)
    llm_kw = dict(model=MODEL, dtype="bfloat16", seed=args.seed, max_model_len=args.max_model_len,
                  max_num_seqs=args.max_num_seqs, gpu_memory_utilization=args.gpu_mem,
                  enable_prefix_caching=True, enforce_eager=args.eager,
                  limit_mm_per_prompt={"image": 2, "video": 1},
                  mm_processor_kwargs={"do_sample_frames": False})
    if args.fp8:
        llm_kw["quantization"] = "fp8"
    if args.mtp:
        llm_kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": args.mtp}
    llm = LLM(**llm_kw)
    print(f"vLLM engine ready in {time.time() - t0:.0f} s", flush=True)

    tok = llm.get_tokenizer()
    stop_ids = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id})
    # Sampling settings recommended on the model card (thinking / non-thinking, general tasks).
    samp = (dict(temperature=1.0, top_p=0.95, top_k=20) if args.think else dict(temperature=0.7, top_p=0.8, top_k=20))

    def sp(n, i):
        return SamplingParams(max_tokens=n, stop_token_ids=stop_ids, skip_special_tokens=False,
                              seed=args.seed * 100003 + i, **samp)

    def generate(prompts, mm, budgets):
        """prompts[i] (text) with mm[i]; generate up to budgets[i] tokens. Returns texts, finished flags."""
        reqs = [{"prompt": p_, "multi_modal_data": m} for p_, m in zip(prompts, mm)]
        outs = llm.generate(reqs, [sp(b, i) for i, b in enumerate(budgets)], use_tqdm=False)
        return ([o.outputs[0].text for o in outs], [o.outputs[0].finish_reason == "stop" for o in outs],
                [len(o.outputs[0].token_ids) for o in outs])

    t_all = time.time()
    n_tok_all = 0
    for c0 in range(0, len(clips), args.chunk):
        chunk = clips[c0:c0 + args.chunk]
        mm, records, messages = [], [], []
        for clip in chunk:
            all_frames, frames, meta = load_clip(clip, args.fps)
            meta = dict(meta, do_sample_frames=False, video_backend="pyav")   # frames are already sampled
            mm.append({"image": [Image.fromarray(all_frames[0]), Image.fromarray(all_frames[-1])],
                       "video": [(frames, meta)]})
            records.append(dict(clip=clip, model=MODEL, backend="vllm", fp8=args.fp8, mtp=args.mtp, fps=args.fps,
                                n_frames=len(frames), think=args.think, stages=[]))
            messages.append([])
        print(f"chunk {c0 // args.chunk + 1}: {len(chunk)} clips loaded", flush=True)

        for si, (name, prompt) in enumerate(STAGES):
            ts = time.time()
            texts = []
            for msgs in messages:
                msgs.append({"role": "user",
                             "content": (first_turn_content() if si == 0 else []) + [{"type": "text", "text": prompt}]})
                texts.append(processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                           enable_thinking=args.think))
            n = len(texts)
            if args.think:
                # Phase 1: think (and maybe answer) within the thinking budget.
                gen, done, ntok = generate(texts, mm, [args.think_budget] * n)
                forced = [False] * n
                todo = [i for i in range(n) if not done[i]]
                if todo:
                    # Phase 2: still thinking -> force '</think>' and give answer_tokens; cut mid-answer -> finish it.
                    cont, budgets = [], []
                    for i in todo:
                        if "</think>" not in gen[i]:
                            forced[i] = True
                            gen[i] += FORCE_END
                            budgets.append(args.answer_tokens)
                        else:
                            budgets.append(max(args.answer_tokens - len(gen[i].split("</think>", 1)[1]) // 3, 100))
                        cont.append(texts[i] + gen[i])
                    more, _, ntok2 = generate(cont, [mm[i] for i in todo], budgets)
                    for j, i in enumerate(todo):
                        gen[i] += more[j]
                        ntok[i] += ntok2[j]
            else:
                gen, _, ntok = generate(texts, mm, [args.answer_tokens] * n)
                forced = [False] * n
            dt = time.time() - ts
            n_tok_all += sum(ntok)
            for i in range(n):
                think, answer = split_thinking(gen[i])
                records[i]["stages"].append(dict(name=name, prompt=prompt, thinking=think, answer=answer,
                                                 new_tokens=ntok[i], thinking_cut=forced[i]))
                messages[i].append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
            print(f"  stage {name}: {n} clips, {sum(ntok)} tokens in {dt:.0f} s ({sum(ntok) / dt:.0f} tok/s), "
                  f"{sum(forced)} thinking cut", flush=True)

        for rec in records:
            final = rec["stages"][-1]["answer"]
            m_a = re.search(r"action:\s*(.+)", final, re.I)
            m_c = re.search(r"consequence:\s*(.+)", final, re.I)
            rec["action"] = m_a.group(1).strip() if m_a else None
            rec["consequence"] = m_c.group(1).strip() if m_c else None
            out_path(rec["clip"]).write_text(json.dumps(rec, indent=2))
            print(f"{rec['clip']}\n  action: {rec['action']}\n  consequence: {rec['consequence']}", flush=True)

    dt = time.time() - t_all
    print(f"\n{len(clips)} clips in {dt:.0f} s ({dt / len(clips):.1f} s per clip, {n_tok_all / dt:.0f} tok/s overall)")


if __name__ == "__main__":
    main()
