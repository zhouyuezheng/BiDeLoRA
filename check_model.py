import argparse
import json
from pathlib import Path


def check_model(directory, files):
    invalid = []
    for name, size in files.items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != size:
            invalid.append(name)
    if invalid:
        raise ValueError("Missing model files or incorrect sizes: " + ", ".join(invalid))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_bytes())
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(config["model"], revision=config["revision"], local_dir=args.model)
    check_model(args.model, config["model_files"])
    print("Model file names and sizes match the reference.")
