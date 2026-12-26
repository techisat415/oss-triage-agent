"""Normalized embeddings. Provider identity is part of every storage and cache key."""

from __future__ import annotations

import hashlib
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np

from src.config import settings
from src.performance import count

MODEL = "Qwen/Qwen3-Embedding-0.6B"
PROMPT = "Instruct: Given a software engineering query, retrieve relevant GitHub issues, code and tests\nQuery: "
LEGACY = "gemini-embedding-001:768:document"
GEMINI = "gemini-embedding-001:001:768:retrieval-v1"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def identity(provider=None):
    if provider is not None and provider not in ("local", "gemini"):
        raise ValueError("Unknown embedding provider")
    if (provider or settings.embedding_provider) == "gemini":
        return GEMINI
    return f"{MODEL}@{settings.embedding_revision}:1024:left:{settings.embedding_max_length}:v1:{digest(PROMPT)[:16]}"


def dimensions():
    return 1024 if settings.embedding_provider == "local" else 768


class Unavailable(RuntimeError):
    pass


class EmbeddingProvider(ABC):
    def __init__(self, version, dims, batch):
        self.version, self.dims, self.batch = version, dims, batch
        self.cache = OrderedDict()
        self.gate = threading.Condition()
        self.busy = False
        self.waiters = 0

    @contextmanager
    def turn(self, background):
        with self.gate:
            if not background:
                self.waiters += 1
            try:
                ready = self.gate.wait_for(
                    lambda: not self.busy and (not background or not self.waiters),
                    timeout=90 if background else 30,
                )
                if not ready:
                    raise Unavailable("embedding_queue_timeout")
                self.busy = True
            finally:
                if not background:
                    self.waiters -= 1
        try:
            yield
        finally:
            with self.gate:
                self.busy = False
                self.gate.notify_all()

    @abstractmethod
    def infer(self, texts, role): ...

    def encode_query(self, text):
        return self.encode(text, role="query")

    def encode_documents(self, texts, *, background=False):
        return self.encode(texts, background=background)

    def encode(self, texts, *, role="document", background=False):
        if role not in ("query", "document"):
            raise ValueError("Unknown input role")
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if not items:
            return np.empty((0, self.dims), dtype=np.float32)
        unique = list(dict.fromkeys(items))
        result = {}
        for i in range(0, len(unique), self.batch):
            batch = unique[i : i + self.batch]
            keys = {s: (self.version, self.dims, role, digest(s)) for s in batch}
            # Recheck the cache inside the gate so overlapping batches share work.
            with self.turn(background):
                missing = [s for s in batch if keys[s] not in self.cache]
                if missing:
                    arr = np.asarray(self.infer(missing, role), dtype=np.float32)
                    if (
                        arr.shape != (len(missing), self.dims)
                        or not np.isfinite(arr).all()
                    ):
                        raise Unavailable("invalid_vectors")
                    norm = np.linalg.norm(arr, axis=1, keepdims=True)
                    if np.any(norm == 0):
                        raise Unavailable("zero_vector")
                    for s, v in zip(missing, arr / norm):
                        self.cache[keys[s]] = v.copy()
                for s in batch:
                    result[s] = self.cache[keys[s]]
                    self.cache.move_to_end(keys[s])
                while len(self.cache) > 2048:
                    self.cache.popitem(last=False)
        arr = np.stack([result[s] for s in items])
        return arr[0] if single else arr


class LocalEmbeddingProvider(EmbeddingProvider):
    def __init__(self):
        super().__init__(identity("local"), 1024, settings.embedding_batch_size)
        self.model = None
        self.device = "unloaded"
        self.revision = settings.embedding_revision
        self.max_length = settings.embedding_max_length
        self.failed_until = 0

    def load(self):
        if self.model is not None:
            return
        if self.failed_until > time.monotonic():
            raise Unavailable("local_model_unavailable")
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                MODEL,
                revision=self.revision,
                device="cpu",
                local_files_only=settings.embedding_offline,
                trust_remote_code=False,
            )
            model.max_seq_length = self.max_length
            model.tokenizer.padding_side = "left"
            model.float()
            self.device = "cpu"
            if settings.embedding_device != "cpu" and torch.backends.mps.is_available():
                try:
                    model.half().to("mps")
                    self.device = "mps"
                except (RuntimeError, NotImplementedError):
                    model.cpu().float()
            self.model = model
        except Exception as exc:
            self.failed_until = time.monotonic() + 60
            raise Unavailable("local_model_unavailable") from exc

    def infer(self, texts, role):
        self.load()
        count("embedding")

        def run():
            return self.model.encode(
                texts,
                prompt=PROMPT if role == "query" else "",
                batch_size=self.batch,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

        try:
            arr = run()
            if self.device == "mps" and not np.isfinite(arr).all():
                raise RuntimeError("MPS precision")
            return arr
        except (RuntimeError, NotImplementedError):
            if self.device != "mps":
                raise
            self.model.cpu().float()
            self.device = "cpu"
            return run()


class GeminiEmbeddingProvider(EmbeddingProvider):
    def __init__(self):
        super().__init__(GEMINI, 768, 32)
        self.client = None
        self.until = 0
        self.reason = ""

    def infer(self, texts, role):
        from google import genai
        from google.genai import types

        if time.time() < self.until:
            raise Unavailable(self.reason)
        if self.client is None:
            self.client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=25000, retry_options=types.HttpRetryOptions(attempts=1)
                ),
            )
        try:
            count("embedding")
            resp = self.client.models.embed_content(
                model="gemini-embedding-001",
                contents=texts,
                config=types.EmbedContentConfig(
                    output_dimensionality=self.dims,
                    task_type="RETRIEVAL_" + role.upper(),
                ),
            )
            return [e.values for e in resp.embeddings]
        except Exception as exc:
            if getattr(exc, "code", None) != 429:
                raise Unavailable("gemini_unavailable") from exc
            details = str(getattr(exc, "details", "")) + str(exc)
            if re.search(r"per[ _-]?day|daily|\brpd\b", details, re.I):
                now = datetime.now(ZoneInfo("America/Los_Angeles"))
                self.until = (
                    (now + timedelta(days=1))
                    .replace(hour=0, minute=0, second=0, microsecond=0)
                    .timestamp()
                )
                self.reason = "daily_quota_exhausted"
            else:
                self.until = time.time() + 60
                self.reason = "transient_rate_limit"
            raise Unavailable(self.reason) from exc


_lock = threading.Lock()


@lru_cache(4)
def _provider(version, device, batch):
    return GeminiEmbeddingProvider() if version == GEMINI else LocalEmbeddingProvider()


def get_embedder(provider=None) -> EmbeddingProvider:
    with _lock:
        return _provider(
            identity(provider), settings.embedding_device, settings.embedding_batch_size
        )


if __name__ == "__main__":
    model = get_embedder("local")
    vec = model.encode_query("Python asynchronous task cancellation")
    print(model.version, model.device, vec.shape, float(np.linalg.norm(vec)))
