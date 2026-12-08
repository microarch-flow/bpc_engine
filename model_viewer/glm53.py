"""Logical GLM-5.3 backbone from its released checkpoint, independent of BPC cost profiles."""

from . import glm

REVISION = "cd7d1da85c6a8d0c64a0eb54656676e5a2dd53f8"
CONFIG_URL = f"https://huggingface.co/zai-org/GLM-5.3/blob/{REVISION}/config.json"
MODEL_DOC = "https://huggingface.co/docs/transformers/model_doc/glm_moe_dsa"

# Viewer vocabulary for the checkpoint fields. The 78-entry indexer_types list
# has full indices 0, 1, 2, 6, 10, …, 74; the other indices use their predecessor's J.
ARCHITECTURE = {
    "hidden_size": 6144,
    "vocab_size": 154880,
    "layers": 78,
    "dense_layers": 3,
    "moe_layers": 75,
    "intermediate_size": 12288,
    "moe_intermediate_size": 2048,
    "experts_per_layer": 256,
    "experts_per_token": 8,
    "shared_experts_per_layer": 1,
    "query_heads": 64,
    "q_lora_rank": 2048,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "value_head_dim": 256,
    "index_heads": 32,
    "index_head_dim": 128,
    "index_top_k": 2048,
    "indexer_layers": 21,
    "shared_index_layers": 57,
    "tie_word_embeddings": False,
}

SOURCES = [
    {"label": "GLM-5.3 官方配置 · 主干、逐层索引与 FP8 配置", "url": CONFIG_URL},
    {"label": "Transformers · GLM-5.2 与 5.3 共用的基础架构及 MTP 实现范围", "url": MODEL_DOC},
    {"label": "Transformers v5.12.0 · 共有主干的算子参考实现", "url": glm.IMPLEMENTATION},
    {"label": "IndexShare · 跨层索引复用", "url": "https://arxiv.org/abs/2603.12201"},
]


def build(arch: dict) -> dict:
    """Use the verified common decoder graph with the GLM-5.3 checkpoint dimensions."""
    view = glm.build(arch)
    overview = view["modules"][0]
    overview["summary"] += (
        "GLM-5.3 与 5.2 共享 78 层主干及逐层索引安排，另有 1 层 MTP 用于可选推测解码。"
        "发布权重使用 FP8 E4M3、128×128 权重分块和动态激活量化，部分模块保留原精度。"
        "本图展示主干的逻辑数据流，KV 缓存精度由部署配置决定。"
    )
    view["sources"] = SOURCES
    return view
