"""Resolve the vLLM scheduler configuration without starting an API server."""

import json
from importlib.metadata import version

from prepare import MODEL


def resolve(limit):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.usage.usage_lib import UsageContext

    args = AsyncEngineArgs(
        model=MODEL,
        tensor_parallel_size=1,
        max_num_seqs=limit,
        max_model_len=1024,
        dtype="float16",
        kv_cache_dtype="float16",
        kv_cache_memory_bytes=1073741824,
    )
    cfg = args.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
    return {
        "max_num_seqs": cfg.scheduler_config.max_num_seqs,
        "max_num_batched_tokens": cfg.scheduler_config.max_num_batched_tokens,
        "chunked_prefill": cfg.scheduler_config.enable_chunked_prefill,
        "prefix_cache": cfg.cache_config.enable_prefix_caching,
        "model_dtype": str(cfg.model_config.dtype),
        "kv_dtype": cfg.cache_config.cache_dtype,
        "kv_bytes": cfg.cache_config.kv_cache_memory_bytes,
        "max_model_len": cfg.model_config.max_model_len,
        "tensor_parallel_size": cfg.parallel_config.tensor_parallel_size,
    }


if __name__ == "__main__":
    packages = ("vllm", "vllm-metal", "mlx", "mlx-lm", "torch", "transformers", "safetensors")
    result = {
        "packages": {name: version(name) for name in packages},
        "default": resolve(None),
        "plan": resolve(8),
    }
    print(json.dumps(result, sort_keys=True))
