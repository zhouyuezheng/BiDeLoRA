import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import save_file

from bidelora import adapter_tensors, attach, make_optimizer


def lr_factor(step, full_steps=870, warmup_ratio=.03):
    warmup = math.ceil(full_steps * warmup_ratio)
    if step < warmup:
        return step / max(1, warmup)
    return .5 * (1 + math.cos(math.pi * min(1., (step - warmup) / max(1, full_steps - warmup))))


def microbatch(engine, names, truth, images_dir):
    from wevisone_vl.prompts import build_prompt

    texts, images, targets = [], [], []
    prompt = build_prompt("detection", ["ship"])
    for name in names:
        with Image.open(images_dir/name) as file:
            image = file.convert("RGB")
        width,height = image.size
        boxes = truth[name]["gt_boxes"]
        encoded = []
        for box in boxes:
            coords = [min(999,max(0,round(1000*x/scale))) for x,scale in zip(box,(width,height,width,height))]
            encoded.append("".join(f"<{c}>" for c in coords))
        body = ", ".join(encoded) or "none"
        target = f"<ref>ship</ref><box>{body}</box><|im_end|>"
        prefix = engine.processor.apply_chat_template(engine._messages(image,prompt),tokenize=False,add_generation_prompt=True)
        texts.append(prefix+target)
        images.append(image)
        targets.append(engine.tokenizer.encode(target,add_special_tokens=False))
    batch = engine.processor(text=texts,images=images,padding=True,return_tensors="pt").to(engine.device)
    labels = torch.full_like(batch.input_ids,-100)
    for i,ids in enumerate(targets):
        pos = batch.attention_mask[i].nonzero().flatten()[-len(ids):]
        assert batch.input_ids[i,pos].tolist() == ids
        labels[i,pos] = batch.input_ids[i,pos]
    batch["labels"] = labels
    return batch


def training_order(truth, seed, config):
    names = sorted(truth)
    n = config["examples_per_epoch"]
    used = config["checkpoint_step"] * config["microbatch"] * config["gradient_accumulation"]
    if len(names) != n or used != n * config["epochs"]:
        raise ValueError("Training set size or step count mismatch")
    digest = hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest()
    if digest != config["filenames_sha256"]:
        raise ValueError("Expected the original LEVIR-Ship training filenames")
    rng = random.Random(seed)
    order = []
    for _ in range(config["epochs"]):
        indices = list(range(n))
        rng.shuffle(indices)
        order.extend(indices)
    return order


def train(engine, truth, order, images_dir, seed, config):
    names = sorted(truth)
    steps = config["checkpoint_step"]
    size = config["microbatch"]
    count = config["gradient_accumulation"]
    batch_size = size * count
    net = engine.model
    attach(net, seed)
    opt = make_optimizer(net, config["base_lr"])
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    net.enable_input_require_grads()
    net.config.use_cache = False
    net.train()
    for step in range(1, steps + 1):
        opt.zero_grad()
        for micro in range(count):
            offset = (step - 1) * batch_size + micro * size
            batch = microbatch(engine, [names[i] for i in order[offset:offset+size]], truth, images_dir)
            torch.manual_seed(seed + step * count + micro)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = net(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(step)
            (loss / count).backward()
        opt.step(lr_factor(step - 1, config["schedule_steps"], config["warmup_ratio"]))
    return adapter_tensors(net)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required")
    from wevisone_vl import WeVisOneVL

    config = json.loads(Path(__file__).with_name("config.json").read_bytes())
    truth = json.loads(args.truth.read_bytes())["train"]
    order = training_order(truth, args.seed, config["training"])
    engine = WeVisOneVL(args.model, device="cuda:0")
    tensors = train(engine, truth, order, args.images, args.seed, config["training"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    metadata = {k: str(config["training"][k]) for k in ("checkpoint_step", "base_lr", "schedule_steps")}
    save_file(tensors, str(args.out), metadata={**metadata, "seed": str(args.seed)})


if __name__ == "__main__":
    main()
