from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class CacheEntry:
    repo_id: str
    repo_type: str
    size_bytes: int
    last_accessed: float
    repo_path: Path
    revision_hashes: tuple[str, ...]


@dataclass
class ModelCacheSummary:
    model_key: str
    label: str
    estimated_gb: float
    downloaded_bytes: int
    entries: list[CacheEntry]

    @property
    def downloaded_gb(self) -> float:
        return self.downloaded_bytes / (1024 ** 3)

    @property
    def is_downloaded(self) -> bool:
        return self.downloaded_bytes >= 10 * 1024 * 1024

    @property
    def download_fraction(self) -> float:
        if self.estimated_gb <= 0:
            return 1.0 if self.is_downloaded else 0.0
        return min(self.downloaded_gb / self.estimated_gb, 1.0)


def _cache_dir(config) -> Path | None:
    if config is not None and getattr(config, "model_cache_dir", None):
        return Path(config.model_cache_dir)
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(env_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def scan_cache(config=None) -> tuple[list[CacheEntry], int]:
    """Scan the HuggingFace cache. Returns (entries, total_bytes)."""
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return [], 0

    cache_root = _cache_dir(config)
    try:
        info = scan_cache_dir(cache_dir=cache_root) if cache_root else scan_cache_dir()
    except Exception:
        return [], 0

    entries: list[CacheEntry] = []
    for repo in info.repos:
        entries.append(
            CacheEntry(
                repo_id=repo.repo_id,
                repo_type=repo.repo_type,
                size_bytes=int(repo.size_on_disk),
                last_accessed=float(repo.last_accessed or 0.0),
                repo_path=Path(str(repo.repo_path)),
                revision_hashes=tuple(rev.commit_hash for rev in repo.revisions),
            )
        )
    return entries, int(info.size_on_disk)


def summarize_models(adapters, config=None) -> tuple[list[ModelCacheSummary], int, int]:
    """For each adapter, compute which cache entries belong to it and the total bytes.

    Returns (per-model summaries, total-bytes-claimed-by-registered-models, total-bytes-in-cache).
    """
    entries, total_bytes = scan_cache(config)
    by_repo_id: dict[str, CacheEntry] = {}
    for entry in entries:
        by_repo_id[entry.repo_id] = entry

    summaries: list[ModelCacheSummary] = []
    claimed = 0
    for adapter in adapters:
        spec = adapter.spec
        matched: list[CacheEntry] = []
        for repo_id in spec.hf_repos:
            entry = by_repo_id.get(repo_id)
            if entry is not None:
                matched.append(entry)
        downloaded = sum(entry.size_bytes for entry in matched)
        claimed += downloaded
        summaries.append(
            ModelCacheSummary(
                model_key=spec.key,
                label=spec.label,
                estimated_gb=spec.estimated_download_gb,
                downloaded_bytes=downloaded,
                entries=matched,
            )
        )
    return summaries, claimed, total_bytes


def delete_revisions(revision_hashes: Iterable[str], config=None) -> int:
    """Delete the given revisions from the HF cache. Returns freed bytes."""
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return 0

    cache_root = _cache_dir(config)
    try:
        info = scan_cache_dir(cache_dir=cache_root) if cache_root else scan_cache_dir()
    except Exception:
        return 0

    hashes = [h for h in revision_hashes if h]
    if not hashes:
        return 0

    strategy = info.delete_revisions(*hashes)
    expected = int(getattr(strategy, "expected_freed_size", 0) or 0)
    try:
        strategy.execute()
    except Exception:
        return 0
    return expected


def hf_cache_disk(config=None):
    """Return the DiskUsage entry for the filesystem holding the HF cache."""
    from core.hardware import DiskUsage

    cache_root = _cache_dir(config)
    probe = cache_root or Path.home()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not probe.exists():
        return None
    import shutil as _shutil

    try:
        usage = _shutil.disk_usage(str(probe))
    except OSError:
        return None
    return DiskUsage(
        label="hf cache",
        path=probe,
        total_bytes=usage.total,
        used_bytes=usage.used,
        free_bytes=usage.free,
    )


def repo_remote_size(repo_id: str) -> int | None:
    """Query HF for the total download size of a repo. Returns None on failure."""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        return None
    try:
        api = HfApi()
        for repo_type in ("model", "space", "dataset"):
            try:
                info = api.repo_info(repo_id, repo_type=repo_type, files_metadata=True)
            except Exception:
                continue
            total = 0
            for sibling in getattr(info, "siblings", []) or []:
                size = getattr(sibling, "size", None)
                if size:
                    total += int(size)
            if total > 0:
                return total
    except Exception:
        return None
    return None


def repo_cache_path(repo_id: str, repo_type: str = "model", config=None) -> Path | None:
    """Return the filesystem path where HuggingFace stores this repo's cache."""
    cache_root = _cache_dir(config)
    if cache_root is None:
        return None
    safe = repo_id.replace("/", "--")
    prefix = {"model": "models", "space": "spaces", "dataset": "datasets"}.get(repo_type, "models")
    return cache_root / f"{prefix}--{safe}"


def directory_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    try:
        for entry in path.rglob("*"):
            if entry.is_file() and not entry.is_symlink():
                try:
                    total += entry.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def format_bytes(size_bytes: int) -> str:
    value = float(size_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            if unit in ("B", "KiB"):
                return f"{value:.0f} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{size_bytes} B"
