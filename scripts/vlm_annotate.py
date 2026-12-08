"""Annotate a video clip with an (action, consequence) label using a frozen VLM (Qwen3.5-9B), in stages.

    pixi run -e vlm python scripts/vlm_annotate.py figures/drawercube_open_clips/ep0_far_open_t787-848_512px_opaque.mp4

The prompts are generic: they never name the environment, the objects or the task. The model has to find out for
itself what the agent is, what it acts on and what changes. Stages (one multi-turn chat; every turn sees the video):

  1. scene    - what is in the first frame and the last frame (objects, colours, positions, the agent).
  2. events   - what happens over time, in order.
  3. changes  - every difference between the first and the last frame.
  4. label    - exactly two lines: "action: ..." and "consequence: ...".

The model may think before each answer (Qwen3.5 thinking mode, --think); the thinking is saved, not fed forward.
Output: <clip>.annotation.json next to the clip (all stage answers, the thinking, the final two lines).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image

MODEL = "Qwen/Qwen3.5-9B"

STAGES = [
    ("scene",
     "You are annotating short video clips for a dataset. Above are the first frame, the last frame and the whole "
     "clip.\nDescribe the scene. List every object you can see, with its colour and where it is in the scene. If there is "
     "an agent (anything that acts, such as a person, an animal or a machine), say what it is and where it is. Describe positions relative "
     "to the agent where you can (nearer to / farther from the agent, left / right of it)."),
    ("events",
     "Now watch the clip and describe what happens, in temporal order. What does the agent do, which object does it "
     "touch or move, how does that object move, and what happens to everything else?"),
    ("changes",
     "Compare the first frame and the last frame. List every difference: objects that moved, opened, closed, "
     "appeared, disappeared, or became visible or hidden, including anything that came out from under or behind "
     "another object, or went under or behind one. Mention colours."),
    ("label",
     "Using everything above, write the annotation in exactly this format and nothing else:\n"
     "action: <one sentence: what the agent does and to which object; if there are several similar objects, say "
     "which one by its position relative to the agent>\n"
     "consequence: <one sentence: what changes in the scene as a result, including anything that becomes visible "
     "or hidden, with colours>"),
]


def load_clip(path, fps):
    """Frames sampled at `fps` from the clip, plus the metadata the Qwen processor needs for timestamps."""
    frames = iio.imread(path, plugin="pyav")                         # (T, H, W, 3) uint8
    src_fps = iio.immeta(path, plugin="pyav").get("fps", 20)
    idx = np.unique(np.round(np.arange(0, len(frames), src_fps / fps)).astype(int))
    idx = idx[: len(idx) // 2 * 2]                                    # even count: frames are paired in time
    meta = dict(fps=float(src_fps), total_num_frames=len(frames), frames_indices=idx.tolist(),
                duration=len(frames) / src_fps)
    return frames, frames[idx], meta


def split_thinking(text):
    """Qwen3.5 output -> (thinking, answer)."""
    text = text.split("<|im_end|>")[0].replace("<|endoftext|>", "").strip()   # the turn ends at <|im_end|>
    if "</think>" in text:
        think, ans = text.split("</think>", 1)
        return think.replace("<think>", "").strip(), ans.strip()
    return "", text


FORCE_END = "\n\nI have thought about this enough; time to write the answer.\n</think>\n\n"


def generate_with_budget(model, processor, inputs, gen, think_budget, answer_tokens):
    """Generate with a cap on thinking. Phase 1: up to think_budget (+answer_tokens if thinking is off) tokens.
    If the model is still inside <think>, append FORCE_END and continue for answer_tokens; if it closed </think>
    but was cut mid-answer, continue for the rest of answer_tokens. Returns (new token ids, thinking was cut)."""
    tok = processor.tokenizer
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    L = inputs["input_ids"].shape[1]

    def run(ids, n):
        extra = ids.shape[1] - L
        kw = dict(inputs)
        kw["input_ids"] = ids
        kw["attention_mask"] = torch.ones_like(ids)
        if "mm_token_type_ids" in kw:
            kw["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"],
                                                 inputs["mm_token_type_ids"].new_zeros(1, extra)], 1)
        with torch.inference_mode():
            return model.generate(**kw, max_new_tokens=n, eos_token_id=sorted(stop), **gen)

    out = run(inputs["input_ids"], think_budget + (0 if think_budget else answer_tokens))
    new = out[0, L:]
    done = len(new) and int(new[-1]) in stop
    text = processor.decode(new, skip_special_tokens=False)
    if done or not think_budget:
        return new, False
    forced = "</think>" not in text
    if forced:
        tail = tok(FORCE_END, return_tensors="pt", add_special_tokens=False)["input_ids"].to(out.device)
        out = torch.cat([out, tail], 1)
        n = answer_tokens
    else:
        n = max(answer_tokens - len(text.split("</think>", 1)[1]) // 3, 100)
    out = run(out, n)
    return out[0, L:], forced


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clip")
    p.add_argument("--fps", type=float, default=8.0, help="frames per second given to the model")
    p.add_argument("--device", default="cuda:0", help="cuda:N or cpu")
    p.add_argument("--load-4bit", action="store_true", help="bitsandbytes NF4 weights (~7 GB instead of ~19 GB)")
    p.add_argument("--think", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--think-budget", type=int, default=2000,
                   help="max thinking tokens per stage; if the model is still thinking, '</think>' is forced")
    p.add_argument("--answer-tokens", type=int, default=600, help="max tokens for the answer after thinking")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        sys.modules["fla"] = None      # FLA kernels are GPU-only (Triton); block them so the PyTorch path is used
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    all_frames, frames, meta = load_clip(args.clip, args.fps)
    first, last = Image.fromarray(all_frames[0]), Image.fromarray(all_frames[-1])
    print(f"clip {args.clip}: {len(all_frames)} frames, giving {len(frames)} at {args.fps} fps", flush=True)

    kw = dict(dtype=torch.bfloat16, device_map=args.device)
    if args.load_4bit:
        # Squeezed mode (shared GPU): NF4 for the language model *and* the 1B-param output head; the vision encoder
        # stays bf16; the 1B-param input embedding table (2 GB in bf16, a pure lookup) lives on the CPU.
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "embed_tokens", "mtp"],
            llm_int8_enable_fp32_cpu_offload=True)
        kw["device_map"] = {"model.visual": args.device, "model.language_model.embed_tokens": "cpu",
                            "model.language_model.layers": args.device, "model.language_model.norm": args.device,
                            "model.language_model.rotary_emb": args.device, "lm_head": args.device}
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForMultimodalLM.from_pretrained(MODEL, **kw).eval()
    if args.load_4bit:     # the CPU embedding's output joins the GPU image features: move it over
        model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.to(args.device))
    gpu = f", GPU memory {torch.cuda.memory_allocated() / 2**30:.2f} GiB" if args.device != "cpu" else ""
    print(f"model loaded in {time.time() - t0:.0f} s{gpu}", flush=True)

    # Sampling settings recommended on the model card (thinking / non-thinking, general tasks).
    gen = (dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=20) if args.think
           else dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20))

    messages, record = [], dict(clip=args.clip, model=MODEL, fps=args.fps, n_frames=len(frames),
                                think=args.think, load_4bit=args.load_4bit, stages=[])
    for i, (name, prompt) in enumerate(STAGES):
        content = ([{"type": "text", "text": "First frame of the clip:"}, {"type": "image"},
                    {"type": "text", "text": "Last frame of the clip:"}, {"type": "image"},
                    {"type": "text", "text": "The whole clip:"}, {"type": "video"}] if i == 0 else [])
        messages.append({"role": "user", "content": content + [{"type": "text", "text": prompt}]})
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                             enable_thinking=args.think)
        inputs = processor(text=[text], images=[first, last], videos=[frames], video_metadata=[meta],
                           do_sample_frames=False, return_tensors="pt").to(model.device)
        t0 = time.time()
        new, forced = generate_with_budget(model, processor, inputs, gen, args.think_budget if args.think else 0,
                                           args.answer_tokens)
        think, answer = split_thinking(processor.decode(new, skip_special_tokens=False))
        dt = time.time() - t0
        if args.device != "cpu":
            print(f"(peak GPU memory so far {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB)", flush=True)
        print(f"\n=== {name} ({inputs['input_ids'].shape[1]} prompt tokens, {len(new)} new, {dt:.0f} s"
              f"{', thinking cut at budget' if forced else ''}) ===\n"
              f"{answer}", flush=True)
        record["stages"].append(dict(name=name, prompt=prompt, thinking=think, answer=answer,
                                     prompt_tokens=int(inputs["input_ids"].shape[1]), new_tokens=len(new),
                                     thinking_cut=forced,
                                     seconds=round(dt, 1)))
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})

    final = record["stages"][-1]["answer"]
    m_a = re.search(r"action:\s*(.+)", final, re.I)
    m_c = re.search(r"consequence:\s*(.+)", final, re.I)
    record["action"] = m_a.group(1).strip() if m_a else None
    record["consequence"] = m_c.group(1).strip() if m_c else None
    out_path = Path(args.clip).with_suffix(".annotation.json")
    out_path.write_text(json.dumps(record, indent=2))
    print(f"\naction: {record['action']}\nconsequence: {record['consequence']}\n-> {out_path}")


if __name__ == "__main__":
    main()
