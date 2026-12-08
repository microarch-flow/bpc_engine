"""Catalog of architecture views for the local model browser."""
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from importlib import resources
from pathlib import Path

from decode_engine.config import load_engine_config
from . import glm, glm53, qwen


@dataclass(frozen=True)
class ModelView:
    name: str
    description: str
    build: Callable[[], dict]


def from_bpc(profile_name: str, builder: Callable[[dict], dict]) -> dict:
    # Wheels bundle the same source profiles under model_viewer/profiles.
    profile = resources.files(__package__) / "profiles" / profile_name
    if not profile.is_file():
        profile = Path(__file__).resolve().parents[1] / "configs" / "16bit" / profile_name
    with resources.as_file(profile) as path:
        architecture = load_engine_config(path).model.metadata["architecture"]
    detail = builder(architecture)
    config_url = "https://github.com/microarch-flow/bpc_engine/blob/main/configs/16bit/"
    return {**detail, "sources": [
        {"label": "BPC 模型配置", "url": config_url + profile_name}, *detail["sources"],
    ]}


MODELS = {
    "glm-5.3": ModelView("GLM-5.3", "MLA · DSA · 混合专家",
                         lambda: glm53.build(glm53.ARCHITECTURE)),
    "qwen3-8b": ModelView("Qwen3-8B", "GQA · 稠密 SwiGLU",
                          partial(from_bpc, "qwen3_8b_16bit.json", qwen.build)),
    "glm-5.2": ModelView("GLM-5.2", "MLA · DSA · 混合专家",
                         partial(from_bpc, "glm_5_2_dsa_16bit.json", glm.build)),
}


def model_index() -> dict:
    return {"models": [{"id": key, "name": view.name, "description": view.description}
                       for key, view in MODELS.items()]}


@lru_cache(maxsize=len(MODELS))
def model_detail(key: str) -> dict:
    view = MODELS[key]
    return {"id": key, "name": view.name, "description": view.description, **view.build()}
