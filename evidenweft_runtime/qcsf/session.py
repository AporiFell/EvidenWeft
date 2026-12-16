"""Session-local QCSF-1 Scorer, no implicit installation or ML imports."""
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter, process_time
import copy
import shutil

from .aks_l import digest, locate, require, validate
from .aks_clip import sha, probe, check_assets, LOCK, MODEL, REV


@dataclass(frozen=True)
class Recipe:
    """Extra invalidation generations. Never a substitute for pinned weight/config checks."""
    model: str = "v1"
    preprocess: str = "v1"
    decoder: str = "v1"
    tokenizer: str = "v1"
    clock: str = "v1"

    def __post_init__(self):
        require(all(isinstance(v, str) and 0 < len(v) <= 128 for v in asdict(self).values()),
                "invalid generation")


class _LRU:
    def __init__(self, cap, name):
        require(type(cap) is int and cap >= 0, "invalid byte budget")
        self.cap, self.name = cap, name
        self.used = 0
        self.data = OrderedDict()

    def get(self, key, stats):
        if key in self.data:
            self.data.move_to_end(key)
            stats[self.name + "_hits"] += 1
            return self.data[key][0]
        stats[self.name + "_misses"] += 1
        return None

    def put(self, key, item, size, stats):
        if size > self.cap:
            stats[self.name + "_bypasses"] += 1
            return
        if key in self.data:
            self.used -= self.data.pop(key)[1]
        while self.used + size > self.cap:
            self.used -= self.data.popitem(last=False)[1][1]
            stats[self.name + "_evictions"] += 1
        self.used += size
        self.data[key] = item, size

    def clear(self):
        self.data.clear()
        self.used = 0


def _stat(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _assets(weights):
    return tuple(_stat(weights / key) for key in LOCK)


def _probe_id():
    path = shutil.which("ffprobe")
    require(path, "ffprobe unavailable")
    return path, _stat(Path(path))


class _ClipCPU:
    def __init__(self, root):
        import torch
        import decord
        import transformers
        import PIL
        from transformers import CLIPModel, CLIPProcessor

        self.model = CLIPModel.from_pretrained(root, local_files_only=True,
                                              use_safetensors=False, weights_only=True).eval()
        self.processor = CLIPProcessor.from_pretrained(root, local_files_only=True, use_fast=False)
        self.identity = dict(model=MODEL, revision=REV, lock_sha256=digest(LOCK), device="cpu",
                             transformers=transformers.__version__, torch=torch.__version__,
                             decord=decord.__version__, pillow=PIL.__version__, dtype="float32")

    def text(self, texts):
        import torch
        with torch.inference_mode():
            batch = self.processor(text=texts, return_tensors="pt", padding=True, truncation=False)
            require(batch.input_ids.shape[1] <= self.model.config.text_config.max_position_embeddings,
                    "query too long")
            return torch.nn.functional.normalize(self.model.get_text_features(**batch)).numpy()

    def vision(self, rgb, stats):
        import torch
        from PIL import Image
        tic = perf_counter()
        with torch.inference_mode():
            batch = self.processor(images=[Image.fromarray(x) for x in rgb], return_tensors="pt")
            a = perf_counter()
            features = torch.nn.functional.normalize(self.model.get_image_features(**batch)).numpy()
            stats["preprocess_s"] += a - tic
            stats["vision_s"] += perf_counter() - a
            return features

    def reader(self, path, timeline):
        import decord
        reader = decord.VideoReader(str(path), ctx=decord.cpu(0), num_threads=1, fault_tol=0)
        require(len(reader) == len(timeline.pts), "display count mismatch")
        return reader

    def decode(self, reader, ids, t):
        for i, (ts, _) in zip(ids, reader.get_frame_timestamp(ids), strict=True):
            require(abs(float(ts)*t.time_base[1]/t.time_base[0] - t.pts[i]) < 0.5,
                    "display PTS mismatch or insufficient timestamp precision")
        frames = reader.get_batch(ids).asnumpy()
        require(frames.shape == (len(ids), t.size[1], t.size[0], 3), "decode shape")
        return frames


def _freeze(row):
    import numpy as np
    require(row.ndim == 1 and row.dtype == np.float32 and np.isfinite(row).all(),
            "unexpected embedding")
    # Immutable, independently owned per row: no retained full batch or writable alias.
    return np.frombuffer(row.tobytes(), dtype=np.float32)


class _Vectors(dict):
    """Caller-owned view for a single validated field, not an evidence receipt."""
    def __init__(self, vectors, field):
        super().__init__(vectors)
        self.request_sha256 = field["request_sha256"]
        self.scorer_sha256 = field["scorer_sha256"]


class Session:
    """One trusted task/authority epoch per instance. Requests serialized, state never exported."""
    def __init__(self, weights, *, batch=8, feature_bytes=16 << 20, rgb_bytes=0,
                 text_bytes=1 << 20, clock_bytes=8 << 20, recipe=Recipe()):
        require(type(batch) is int and 1 <= batch <= 32, "bad batch")
        require(isinstance(recipe, Recipe), "invalid recipe")
        self._weights = Path(weights).resolve(strict=True)
        self._batch = batch
        self._lock = Lock()
        self._closed = False
        self._engine = self._asset_id = None
        self._recipe = recipe
        self._cache = {k: _LRU(cap, k) for k, cap in
                       dict(feature=feature_bytes, rgb=rgb_bytes, text=text_bytes, clock=clock_bytes).items()}

    def __enter__(self):
        require(not self._closed, "closed session")
        return self

    def __exit__(self, *args):
        self.close()

    def _purge(self):
        self._engine = self._asset_id = None
        for cache in self._cache.values():
            cache.clear()

    def close(self):
        with self._lock:
            self._closed = True
            self._purge()

    def reconfigure(self, recipe):
        """A version change cannot make stale rows visible, even when reverting."""
        require(isinstance(recipe, Recipe), "invalid recipe")
        with self._lock:
            require(not self._closed, "closed session")
            old = self._recipe
            if old.model != recipe.model:
                self._engine = self._asset_id = None
            if old.model != recipe.model or old.tokenizer != recipe.tokenizer:
                self._cache["text"].clear()
            if old.clock != recipe.clock:
                self._cache["clock"].clear()
            if old.clock != recipe.clock or old.decoder != recipe.decoder:
                self._cache["rgb"].clear()
            if (old.model, old.preprocess, old.decoder, old.clock) != (
                    recipe.model, recipe.preprocess, recipe.decoder, recipe.clock):
                self._cache["feature"].clear()
            self._recipe = recipe

    def locate(self, path, req, *, return_vectors=False, source_revision=""):
        """Return QCSF-1 envelope, detail, per-call metrics and optional private image vectors."""
        tic, cpu = perf_counter(), process_time()
        with self._lock:
            require(not self._closed, "closed session")
            req = copy.deepcopy(req)
            validate(req)
            require(isinstance(source_revision, str) and len(source_revision) <= 512, "bad revision")
            st = dict(model_loads=0, probes=0, image_encodings=0, decoded_frames=0,
                      text_encodings=0, image_batches=0, read_s=0., preprocess_s=0.,
                      vision_s=0., cosine_s=0., model_s=0., text_s=0., probe_s=0.,
                      hash_s=0., wait_s=perf_counter()-tic)
            for name in self._cache:
                for metric in ("hits", "misses", "bypasses", "evictions"):
                    st[name + "_" + metric] = 0
            try:
                scorer = _Round(self, Path(path).resolve(strict=True), req, source_revision,
                                return_vectors, st)
                result, field = locate(req, scorer)
                scorer.verify()  # after ranking and envelope construction
            except Exception:
                self._purge()
                raise
            for k, cache in self._cache.items():
                st[k + "_bytes"] = cache.used
            st.update(wall_s=perf_counter()-tic, cpu_s=process_time()-cpu)
            return result, field, st, _Vectors(scorer.vectors, field)


class _Round:
    def __init__(self, session, path, req, source_revision, keep, stats):
        self.s, self.path, self.stats = session, path, stats
        self.keep, self.vectors, self.reader = keep, {}, None
        self.request_sha256 = digest(req)
        recipe = session._recipe
        self.snapshot = _stat(path)
        self.tool = _probe_id()
        self.source = digest([str(path), self.snapshot, req["sha256"], source_revision,
                              req["stream"], req["time_base"], recipe.clock, self.tool])
        clock = session._cache["clock"]
        timeline = clock.get(self.source, stats)
        tic = perf_counter()
        if timeline is None:
            timeline = probe(path, req)  # includes pre-probe SHA-256
            stats["probes"] += 1
            clock.put(self.source, timeline, 64 + 8*len(timeline.pts), stats)
            stats["probe_s"] += perf_counter()-tic
        else:
            require(sha(path) == timeline.sha256, "source revision mismatch")
            stats["hash_s"] += perf_counter()-tic
        self.timeline = timeline

        tic = perf_counter()
        current = _assets(session._weights)
        if session._engine is None or current != session._asset_id:
            if session._engine is not None:
                session._purge()
            root = check_assets(session._weights)
            session._engine = _ClipCPU(root)
            session._asset_id = current
            stats["model_loads"] += 1
        stats["model_s"] += perf_counter()-tic
        self.engine = session._engine
        self.identity = dict(**self.engine.identity, batch=session._batch,
                             generation=asdict(recipe), source_binding=self.source,
                             score="cosine_uncalibrated", outside_crop="unknown",
                             reuse="session_only", locator="qcsf-2/reuse")
        w, h = timeline.size
        rw, rh = (224, int(224*h/w)) if w <= h else (int(224*w/h), 224)
        self.identity.update(resize_wh=[rw,rh], crop_in_resized_xywh=[(rw-224)//2,(rh-224)//2,224,224])
        self.visual = digest([self.engine.identity, recipe.model, recipe.preprocess, session._batch])
        self.decoder = digest([self.source, self.engine.identity["decord"], recipe.decoder, "cpu-rgb24"])
        tic = perf_counter()
        self.text = self._texts([q["text"] for q in req["queries"]])
        stats["text_s"] += perf_counter()-tic

    def _texts(self, texts):
        import numpy as np
        recipe = self.s._recipe
        cache = self.s._cache["text"]
        ns = digest([self.engine.identity, recipe.model, recipe.tokenizer])
        table = {}
        for text in dict.fromkeys(texts):
            table[text] = cache.get((ns, digest(text)), self.stats)
        missing = [x for x, v in table.items() if v is None]
        if missing:
            for text, row in zip(missing, self.engine.text(missing), strict=True):
                table[text] = _freeze(row)
                cache.put((ns, digest(text)), table[text], row.nbytes, self.stats)
            self.stats["text_encodings"] += len(missing)
        return np.stack([table[t] for t in texts])

    def _images(self, keys):
        import numpy as np
        tic = perf_counter()
        cache = self.s._cache["rgb"]
        table = {key: cache.get(key, self.stats) for key in keys}
        missing = [key for key in keys if table[key] is None]
        if missing:
            if self.reader is None:
                self.reader = self.engine.reader(self.path, self.timeline)
            batch = self.engine.decode(self.reader, [key[1] for key in missing], self.timeline)
            self.stats["decoded_frames"] += len(missing)
            for key, rgb in zip(missing, batch, strict=True):
                # These are scorer inputs, NOT source evidence or deliverable originals.
                if rgb.nbytes <= cache.cap:
                    rgb = np.frombuffer(rgb.tobytes(), dtype=np.uint8).reshape(rgb.shape)
                table[key] = rgb
                cache.put(key, rgb, rgb.nbytes, self.stats)
        self.stats["read_s"] += perf_counter()-tic
        return [table[key] for key in keys]

    def scores(self, indices):
        import numpy as np
        rows = []
        cache = self.s._cache["feature"]
        for start in range(0, len(indices), self.s._batch):
            ids = indices[start:start+self.s._batch]
            keys = [(self.decoder, i, self.timeline.pts[i]) for i in ids]
            table = {key: cache.get((self.visual, key), self.stats) for key in keys}
            missing = [key for key in keys if table[key] is None]
            if missing:
                features = self.engine.vision(self._images(missing), self.stats)
                self.stats["image_encodings"] += len(missing)
                self.stats["image_batches"] += 1
                for key, row in zip(missing, features, strict=True):
                    vec = table[key] = _freeze(row)
                    cache.put((self.visual, key), vec, vec.nbytes, self.stats)
            if self.keep:
                # Separate ndarray headers: shape/dtype changes by callers cannot corrupt cache.
                for key in keys:
                    self.vectors[key[1]] = np.frombuffer(table[key].base, dtype=np.float32)
            tic = perf_counter()
            rows.extend((np.stack([table[key] for key in keys]) @ self.text.T).tolist())
            self.stats["cosine_s"] += perf_counter()-tic
        return rows

    def finish(self):
        self.reader = None

    def verify(self):
        tic = perf_counter()
        require(sha(self.path) == self.timeline.sha256 and self.snapshot == _stat(self.path),
                "source changed during scoring")
        require(self.tool == _probe_id() and self.s._asset_id == _assets(self.s._weights),
                "asset or probe changed during scoring")
        self.stats["hash_s"] += perf_counter()-tic
