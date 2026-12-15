"""Trusted, explicitly enabled local CLIP backend; assets are not redistributed."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

from .aks_l import Timeline, digest, require, validate

MODEL = "openai/clip-vit-base-patch32"
REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
LOCK = {
    "config.json": "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
    "preprocessor_config.json": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
    "merges.txt": "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
    "tokenizer_config.json": "34b7336e4bee12e0a9730eaf5189f582ef3c3eea5027f65730e5717256755aad",
    "special_tokens_map.json": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
    "tokenizer.json": "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
    "pytorch_model.bin": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
    "vocab.json": "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363"
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_assets(path):
    root = Path(path).resolve(strict=True)
    require(not ({f.name for f in root.iterdir()} - set(LOCK) - {"README.md", ".cache"}),
            "unexpected model assets; use a dedicated frozen directory")
    for name, expected in LOCK.items():
        require(sha(root / name) == expected, "model digest mismatch: " + name)
    return root


def probe(path, req):
    require(path.is_file() and sha(path) == req["sha256"], "source revision mismatch")
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v",
        "-show_entries", "stream=index,time_base,width,height:stream_side_data=rotation:frame=pts,width,height",
        "-of", "json", str(path)], timeout=300))
    require(len(data["streams"]) == 1, "exactly one video stream required")
    s = data["streams"][0]
    clock = tuple(map(int, s["time_base"].split("/")))
    require(list(clock) == req["time_base"] and s["index"] == req["stream"], "clock/stream mismatch")
    require(not any(x.get("rotation", 0) for x in s.get("side_data_list", [])), "rotation unsupported")
    size = (s["width"], s["height"])
    require(all("pts" in f and (f["width"], f["height"]) == size for f in data["frames"]),
            "missing PTS or variable size")
    return Timeline(req["sha256"], s["index"], clock, tuple(f["pts"] for f in data["frames"]), size)


class Clip:
    def __init__(self, path, req, weights, batch=8):
        validate(req)
        require(type(batch) is int and 1 <= batch <= 32, "bad batch size")
        self.request_sha256 = digest(req)
        self.batch = batch
        self.path = Path(path).resolve(strict=True)
        self.timeline = probe(self.path, req)
        root = check_assets(weights)
        import decord
        import torch
        import transformers
        from transformers import CLIPModel, CLIPProcessor

        self.vr = decord.VideoReader(str(self.path), ctx=decord.cpu(0), num_threads=1, fault_tol=0)
        require(len(self.vr) == len(self.timeline.pts), "display frame count mismatch")
        self.model = CLIPModel.from_pretrained(root, local_files_only=True, use_safetensors=False,
                                                weights_only=True).eval()
        self.processor = CLIPProcessor.from_pretrained(root, local_files_only=True, use_fast=False)
        enc = self.processor(text=[q["text"] for q in req["queries"]], return_tensors="pt",
                             padding=True, truncation=False)
        require(enc.input_ids.shape[1] <= self.model.config.text_config.max_position_embeddings,
                "query too long; do not silently truncate")
        with torch.inference_mode():
            self.text = torch.nn.functional.normalize(self.model.get_text_features(**enc))
        w, h = self.timeline.size
        rw, rh = (224, int(224*h/w)) if w <= h else (int(224*w/h), 224)
        self.identity = dict(model=MODEL, revision=REV, lock_sha256=digest(LOCK), score="cosine_uncalibrated",
                             transformers=transformers.__version__, torch=torch.__version__,
                             decord=decord.__version__, device="cpu", batch=batch, resize_wh=[rw, rh],
                             crop_in_resized_xywh=[(rw-224)//2, (rh-224)//2, 224, 224],
                             outside_crop="unknown", reuse="this_request_only")
        self.stats = dict(image_encodings=0, image_batches=0, feature_bytes_peak=0,
                          read_s=0., preprocess_s=0., vision_s=0., cosine_s=0.)

    def scores(self, indices):
        import torch
        from PIL import Image

        t = self.timeline
        output = []
        with torch.inference_mode():
            for start in range(0, len(indices), self.batch):
                ids = indices[start:start+self.batch]
                tic = time.perf_counter()
                # Compare independent demux timestamps in source ticks. No inferred FPS clock.
                for i, (ts, _) in zip(ids, self.vr.get_frame_timestamp(ids), strict=True):
                    require(abs(float(ts)*t.time_base[1]/t.time_base[0] - t.pts[i]) < 0.5,
                            "display PTS mismatch or insufficient timestamp precision")
                rgb = self.vr.get_batch(ids).asnumpy()
                require(tuple(rgb.shape) == (len(ids), t.size[1], t.size[0], 3), "decode shape")
                a = time.perf_counter()
                data = self.processor(images=[Image.fromarray(x) for x in rgb], return_tensors="pt")
                b = time.perf_counter()
                features = torch.nn.functional.normalize(self.model.get_image_features(**data))
                c = time.perf_counter()
                output.extend((features @ self.text.T).tolist())
                d = time.perf_counter()
                self.stats["image_encodings"] += len(ids)
                self.stats["image_batches"] += 1
                self.stats["feature_bytes_peak"] = max(self.stats["feature_bytes_peak"],
                                                       features.numel()*features.element_size())
                for name, dt in zip(("read_s", "preprocess_s", "vision_s", "cosine_s"),
                                    (a-tic, b-a, c-b, d-c)):
                    self.stats[name] += dt
        return output

    def finish(self):
        require(sha(self.path) == self.timeline.sha256, "source changed during scoring")
