import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CACHE = _PROJECT_ROOT / ".hf_cache"

# On Windows, NEVER allow HF cache to point to C: drive; always pin to project .hf_cache on E:.
# On Linux/Colab, allow an explicit non-C: HF_HOME (e.g. /content/hf_cache for fast local NVMe).
_existing = os.environ.get("HF_HOME", "").strip()
if _existing and not _existing.lower().startswith("c:"):
    _HF_CACHE = Path(_existing)
else:
    _HF_CACHE = _DEFAULT_CACHE

_HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(_HF_CACHE)
os.environ["HF_DATASETS_CACHE"] = str(_HF_CACHE / "datasets")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(_HF_CACHE / "hub")


def load_pretrained_local_first(cls, model_name: str, **kwargs):
    """
    Loads a HuggingFace model/tokenizer offline-first from local cache (instant on Windows),
    falling back to online download into HF_HOME on fresh machines (e.g., Google Colab).
    """
    try:
        return cls.from_pretrained(model_name, local_files_only=True, **kwargs)
    except OSError:
        return cls.from_pretrained(model_name, **kwargs)
