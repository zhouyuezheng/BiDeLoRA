import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from safetensors import safe_open

from bidelora import attach, load_adapter_tensors, merge_for_inference
from bidelora.retry import Both, ConstrainedDecoder, fragment, route, single, multi
from bidelora.recovery import OnlineStop, inverse_boxes, trigger, valid_response

LIMIT = 4096


def _predict_view(engine, image, categories, mode):
    from transformers import StoppingCriteriaList, LogitsProcessorList
    from evaluation.utils.parser import parse_prediction
    generate = engine.model.generate
    generation = {}

    def tracked_generate(**kwargs):
        prompt_length = kwargs["input_ids"].shape[1]
        if mode == "constrained":
            mask = ConstrainedDecoder(prompt_length, len(categories) > 1)
            stop = OnlineStop(engine.tokenizer, prompt_length)
            seq = generate(**kwargs, logits_processor=LogitsProcessorList([mask]),
                           stopping_criteria=StoppingCriteriaList([stop]))
            generation["ids"] = mask.ids
        else:
            stop = (Both if mode == "first" else OnlineStop)(engine.tokenizer, prompt_length)
            seq = generate(**kwargs, stopping_criteria=StoppingCriteriaList([stop]))
        generation.update(new_tokens=seq.shape[1] - prompt_length, last_token_id=int(seq[0, -1]))
        return seq

    with patch.object(engine.model, "generate", tracked_generate):
        result = engine.predict(image, task="detection", query=categories, decode_matting=False,
                                max_new_tokens=LIMIT, temperature=0, repetition_penalty=1.05)
    generation["trigger"] = trigger(result.response)
    hit = generation["new_tokens"] == LIMIT and generation["last_token_id"] != engine.tokenizer.eos_token_id
    return dict(width=image.width, height=image.height, categories=categories,
                prompt=result.prompt, response=result.response, latency_s=result.latency_s,
                boxes=parse_prediction(result.response, *image.size), output_limit_hit=hit, **generation)


def detect(engine, image, categories, recover=False):
    from evaluation.utils.parser import parse_prediction

    if not recover:
        result = engine.predict(image, task="detection", query=categories, decode_matting=False,
                                max_new_tokens=LIMIT, temperature=0, repetition_penalty=1.05)
        return parse_prediction(result.response, *image.size)
    first = _predict_view(engine, image, categories, "first")
    mode = route(first)
    if mode == "keep":
        return first["boxes"]
    if mode == "constrained":
        grammar = multi if len(categories) > 1 else single
        expected = multi.CATEGORIES if grammar is multi else ("ship",)
        if tuple(categories) != expected:
            raise ValueError(categories)
        grammar.verify_vocab(engine.tokenizer)
        retry = _predict_view(engine, image, categories, "constrained")
        if not retry["trigger"] and not retry["output_limit_hit"]:
            decoded, state = grammar.inspect(retry["ids"])
            if state["closed"] and decoded.strip() == retry["response"]:
                return retry["boxes"]
        return parse_prediction(first["response"][:fragment(first["response"])], *image.size)
    retry = _predict_view(engine, image.transpose(Image.Transpose.ROTATE_270), categories, mode)
    text = retry["response"]
    valid = not retry["trigger"] and not retry["output_limit_hit"] and valid_response(text)
    if valid and not any(retry["boxes"].values()):
        empty = re.findall(r"<ref>([^<>]+)</ref>\s*<box>\s*none\s*</box>", text, re.I)
        valid = sorted(empty) == sorted(categories)
    if valid:
        return inverse_boxes(retry["boxes"], *image.size)
    return parse_prediction(first["response"][:first["trigger"]["end"]], *image.size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--adapter")
    source.add_argument("--frozen", action="store_true")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strength", type=float)
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()
    if args.frozen and args.strength is not None:
        parser.error("--strength requires --adapter")
    if not args.frozen and args.strength is None:
        args.strength = 0.5
    if args.strength is not None and not math.isfinite(args.strength):
        parser.error("--strength must be finite")
    if args.out.exists():
        raise FileExistsError(args.out)
    from wevisone_vl import WeVisOneVL

    protocol = args.protocol.read_bytes()
    datasets = json.loads(protocol)["datasets"]
    run = dict(method="frozen", seed=None, checkpoint_step=0, base_lr=None, schedule_steps=None,
               strength=args.strength, recover=args.recover, protocol_sha256=hashlib.sha256(protocol).hexdigest())
    engine = WeVisOneVL(args.model, device="cuda:0")
    if not args.frozen:
        with safe_open(args.adapter, framework="pt", device="cpu") as checkpoint:
            meta = checkpoint.metadata() or {}
            run.update(method="BiDeLoRA", seed=int(meta["seed"]) if "seed" in meta else None,
                       checkpoint_step=int(meta["checkpoint_step"]) if "checkpoint_step" in meta else None,
                       base_lr=float(meta["base_lr"]) if "base_lr" in meta else None,
                       schedule_steps=int(meta["schedule_steps"]) if "schedule_steps" in meta else None)
            attach(engine.model, seed=run["seed"] or 0)
            load_adapter_tensors(engine.model, {k: checkpoint.get_tensor(k) for k in checkpoint.keys()})
        merge_for_inference(engine.model, args.strength)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as out:
        for domain in ("Ltest", "ShipRS", "SDS"):
            data = datasets[domain]
            for row in data["rows"]:
                with Image.open(args.images / row["path"]) as image:
                    if image.size != (row["width"], row["height"]):
                        raise ValueError(row["id"])
                    boxes = detect(engine, image.convert("RGB"), data["categories"], args.recover)
                print(json.dumps(dict(scope=domain, id=row["id"], boxes=boxes, run=run)), file=out)


if __name__ == "__main__":
    main()
