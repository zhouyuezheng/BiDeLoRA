# BiDeLoRA

Official implementation of **BiDeLoRA: Low-rank adaptation for maritime object detection across remote sensing scenes**.

This repository covers experiment M1 (Table 3). It provides code to fine-tune WeVisOne-VL-4B on LEVIR-Ship and compare it with the frozen model on three datasets before conditional recovery.

## Setup

Use Bash from the repository root in a fresh Python environment. We tested the workflow on Linux with Python 3.11, PyTorch 2.8.0, CUDA 12.8 and a BF16-capable NVIDIA GPU.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python verify.py
```

The CPU check covers gradients, optimiser updates, weight merging and recovery rules. Use the [official WeVisOne-VL runtime](https://github.com/Tencent/WeVisOne-VL) with the dependencies above. Its own requirements pin different versions.

```bash
git clone https://github.com/Tencent/WeVisOne-VL WeVisOne-VL
git -C WeVisOne-VL checkout --detach "$(python -c 'import json; print(json.load(open("config.json"))["inference_code_revision"])')"
export PYTHONPATH="$PWD/WeVisOne-VL${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from wevisone_vl import WeVisOneVL; from evaluation.utils.parser import parse_prediction'
python check_model.py --model model --download
```

The last command downloads the [base model](https://huggingface.co/tencent/WeVisOne-VL-4B) and checks eight files against [config.json](config.json). Omit `--download` to check an existing copy. Repeat the `export` command in each new shell.

## Data

Keep images without targets. Use pixel coordinates `[x1, y1, x2, y2]` in the original image.

- **[LEVIR-Ship](https://github.com/WindVChen/Levir-Ship)** — Use the original images from the partitioned YOLO training and test sets. Use **test** for `Ltest`. Convert `class cx cy w h` to `[(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H]`, where `W` and `H` are the image dimensions. Keep positive-area boxes in file order, round coordinates to two decimal places and use the label `ship`.
- **[ShipRSImageNet V1.1](https://github.com/zzndream/ShipRSImageNet)** (`ShipRS`) — Use the test split with `ShipImageNet_test_bnbox_level_2.json`. Exclude `DOCK` (ID 25) and label all remaining vessels `ship`.
- **[SeaDronesSee ODv2](https://github.com/Ben93kie/SeaDronesSee/blob/main/README.md?plain=1)** (`SDS`) — Use the validation split with `instances_val.json`. Map IDs 1–5 to `swimmer`, `boat`, `jetski`, `life saving appliance` and `buoy`, respectively.

For ShipRS and SDS, match COCO annotations by `image_id` and convert horizontal boxes from `[x, y, w, h]` to `[x, y, x+w, y+h]`.

### Input files

Prepare the two JSON files using the examples below. Use `[]` for images without targets.

```text
inputs/
  train/                   Original LEVIR-Ship training images
  images/                  Root for relative paths in protocol.json
    Ltest/
    ShipRS/
    SDS/
  truth.json
  protocol.json
```

- [truth.json](data/truth.example.json) — Under `train`, map each original filename (including its extension) to an object with `gt_boxes`.
- [protocol.json](data/protocol.example.json) — Preserve the split keys and category order. Each row needs a unique `id` within its split, a `path` relative to `inputs/images/`, pixel `width` and `height`, and a `gt` list of objects with `category` and `bbox`. Use the same file for all runs.

## Training and evaluation

Run one seed at a time. [train.py](train.py) uses `seed` to shuffle the training samples for each epoch. To use a different seed, change only the first line and rerun this block. Each run writes to `runs/<seed>/` and leaves existing files untouched.

```bash
seed=370
dir="runs/$seed"
python train.py --model model --images inputs/train --truth inputs/truth.json \
  --seed "$seed" --out "$dir/bi.safetensors" &&
python predict.py --model model --images inputs/images --protocol inputs/protocol.json \
  --adapter "$dir/bi.safetensors" --strength 0.5 --out "$dir/raw.jsonl" &&
python evaluate.py --protocol inputs/protocol.json --predictions "$dir/raw.jsonl" --out "$dir/scores.json"
```

For the M1 comparison, evaluate the frozen model once and reuse its scores for all seeds with the same `protocol.json`. Leave `--recover` off for both models.

```bash
python predict.py --model model --images inputs/images --protocol inputs/protocol.json \
  --frozen --out runs/frozen/raw.jsonl &&
python evaluate.py --protocol inputs/protocol.json --predictions runs/frozen/raw.jsonl \
  --out runs/frozen/scores.json
```

To summarise all completed runs, use the command below. To select specific runs, pass individual `scores.json` paths. With multiple seeds, the script also reports their mean. Include the frozen model’s scores to see differences in percentage points.

```bash
python summarize.py runs/*/scores.json
```

## Availability

Obtain the base model and datasets from their providers. Fine-tuned weights are available from the authors on request.

## Citation

If you use BiDeLoRA in your research, please consider citing our paper. Citation details will be added upon publication.

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). Third-party software, pretrained models and datasets remain subject to their respective licenses and terms of use.
