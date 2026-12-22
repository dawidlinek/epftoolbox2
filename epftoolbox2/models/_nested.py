"""The models a model holds, walked recursively: a class lists the parameters that hold a model in `_NESTED_MODELS`
(`PooledModel`'s `model`, `ResidualModel`'s `base` and `learner`, `ShapeModel`'s `learner`), the one declaration YAML saves and
loads them by. What reads a held model's own attributes (where a search chose it, `_search`) walks them here, so a model is
seen wherever it is nested."""

from typing import Any, List, Tuple


def nested_models(model: Any) -> List[Tuple[str, Any]]:
    """(path, model) for every model `model` holds, recursively, depth first in `_NESTED_MODELS` order: `"base"`,
    `"learner"`, `"model"`, a deeper one `"model.learner"`; not `model` itself. A base named by a string
    (`ResidualModel(base="ols")`) is the pipeline's model bound to it (`_named_base`, set by `ModelPipeline._resolve_bases`),
    and is left out while unbound."""
    out: List[Tuple[str, Any]] = []

    def walk(owner: Any, prefix: str, ancestors: Tuple[int, ...]) -> None:
        for key in getattr(type(owner), "_NESTED_MODELS", ()):
            held = getattr(owner, key, None)
            if isinstance(held, str):
                held = getattr(owner, f"_named_{key}", None)
            if held is None or isinstance(held, str) or id(held) in ancestors:
                continue
            path = f"{prefix}{key}"
            out.append((path, held))
            walk(held, f"{path}.", (*ancestors, id(held)))

    walk(model, "", (id(model),))
    return out
