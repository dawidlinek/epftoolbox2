"""`moved`: `Module.to` for a module whose tensors share memory.

`Module.to` copies each parameter and buffer on its own, so what was one memory is several after a move: weights tied through
`.data` (or views of one tensor) train apart from then on, two buffers registered with one tensor are two, and a buffer that
`forward` reads through a plain attribute, such as a list of buffers, stays behind as it was (an error on the first product, but
without a word where it is a single number, which torch takes from any device). A float32 fit on a CPU moves nothing, so a GPU
trained another model than a CPU did, by as much as the tie matters. `moved` moves such a memory once and gives every tensor over
it a view of the copy, as it was a view of the original."""

from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

import torch

_MODULE_INTERNALS = ("_parameters", "_buffers", "_modules")


def moved(module: torch.nn.Module, device: torch.device, dtype: Optional[torch.dtype] = None) -> torch.nn.Module:
    """`module.to(device, dtype)`, where parameters, buffers and plain attributes (tensors, also in dicts, lists and tuples)
    that share values still share them; without `dtype` each keeps its own. A plain tensor over no parameter's or buffer's
    memory stays where it is, as with `Module.to`, and so does one held where this doesn't look (an object's attribute, a
    function's closure)."""

    def kind(tensor: torch.Tensor) -> torch.dtype:
        return dtype if dtype is not None and (tensor.is_floating_point() or tensor.is_complex()) else tensor.dtype

    parameters = {id(p): p for p in module.parameters()}
    if all(t.device == device and t.dtype == kind(t) for t in (*parameters.values(), *module.buffers())):
        return module.to(device=device, dtype=dtype)
    layers = list(module.modules())
    weights = [(sub._parameters, name, p) for sub in layers for name, p in sub._parameters.items() if p is not None]
    buffers = [(sub._buffers, name, b) for sub in layers for name, b in sub._buffers.items() if b is not None]
    tied = _tied(module, parameters, [id(b) for *_, b in buffers])
    shared = [(start, end, tensors, [t.detach() for t in tensors]) for start, end, tensors in tied]
    module = module.to(device=device, dtype=dtype)
    # What stands for each tensor now, by the old one's id (`weights`, `buffers` and `shared` keep them alive): a parameter for
    # itself, unless torch had to make another.
    now: Dict[int, torch.Tensor] = {id(old): held[name] for held, name, old in weights}
    for start, end, tensors, old in shared:
        for tensor, copy in zip(tensors, _copied(start, end, old, device, kind)):
            if isinstance(tensor, torch.nn.Parameter):
                now.setdefault(id(tensor), tensor).data = copy
            else:
                now[id(tensor)] = copy
    for held, name, old in (*weights, *buffers):  # a parameter registered as a buffer too was copied as one
        held[name] = now.get(id(old), held[name])
    seen: Set[int] = set()
    for attributes, name, value in _plain_attributes(module):
        attributes[name] = _replaced(value, now, seen)
    return module


def _copied(start: int, end: int, tensors: List[torch.Tensor], device: torch.device, kind: Any) -> List[torch.Tensor]:
    """Views of a copy on `device` of the memory from address `start` to `end`, which `tensors` are over, in the dtypes `kind`
    gives them. Where one of them changes dtype, those of each dtype share a copy: no memory holds the values of two."""
    whole = torch.empty(end - start, dtype=torch.uint8, device=tensors[0].device)
    for t in tensors:
        part = _over(t.untyped_storage(), torch.uint8, t.device)
        at = t.untyped_storage().data_ptr() - start
        whole[at : at + len(part)] = part
    changes = any(kind(t) != t.dtype for t in tensors)
    copies: Dict[Any, Any] = {}  # by the old dtype, or one for all
    for t in tensors:
        key = t.dtype if changes else None
        if key not in copies:
            values = _over(whole.untyped_storage(), t.dtype, t.device) if changes else whole
            copies[key] = values.to(device=device, dtype=kind(t) if changes else None).untyped_storage()
    return [
        torch.empty(0, dtype=kind(t), device=device).set_(
            copies[t.dtype if changes else None], (t.data_ptr() - start) // t.element_size(), t.size(), t.stride()
        )
        for t in tensors
    ]


def _over(memory: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """A storage's values as one row of `dtype`."""
    return torch.empty(0, dtype=dtype, device=device).set_(memory)


def _plain_attributes(module: torch.nn.Module) -> Iterator[Tuple[Dict[str, Any], str, Any]]:
    """(a layer's `vars`, a name in them, its value) for the plain attributes of the module and its layers."""
    for sub in module.modules():
        for name, value in list(vars(sub).items()):
            if name not in _MODULE_INTERNALS:
                yield vars(sub), name, value


def _tensors_in(value: Any, seen: Set[int]) -> Iterator[torch.Tensor]:
    """The tensor that `value` is, or those it holds; `seen` is the containers looked into (one may hold itself)."""
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (dict, list, tuple)) and id(value) not in seen:
        seen.add(id(value))
        for item in value.values() if isinstance(value, dict) else value:
            yield from _tensors_in(item, seen)


def _replaced(value: Any, now: Dict[int, torch.Tensor], seen: Set[int]) -> Any:
    """`value` with each tensor's replacement in `now`: a dict or a list in place, a tuple by another one."""
    if isinstance(value, torch.Tensor):
        return now.get(id(value), value)
    if not isinstance(value, (dict, list, tuple)) or id(value) in seen:
        return value
    if isinstance(value, tuple):
        items = [_replaced(item, now, seen) for item in value]
        if all(new is old for new, old in zip(items, value)):
            return value
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    seen.add(id(value))
    for key, item in list(value.items() if isinstance(value, dict) else enumerate(value)):
        new = _replaced(item, now, seen)
        if new is not item:
            value[key] = new
    return value


def _tied(module: torch.nn.Module, parameters: Dict[int, Any], buffer_ids: List[int]) -> List[Tuple[int, int, List]]:
    """The module's tensors that share values, by memory (its first address, the one after its last, the tensors over it): its
    parameters, buffers and plain attributes, where two of them have a value in common, or one buffer has two names or is a
    plain attribute too. A plain attribute computed from a parameter (it has a gradient's history) isn't followed, and parts
    of one memory without a common value aren't tied."""
    registered = {**parameters, **{id(b): b for b in module.buffers()}}
    seen: Set[int] = set()
    plain = [t for *_, value in _plain_attributes(module) for t in _tensors_in(value, seen) if t.grad_fn is None]
    held = {id(t) for t in plain}
    ties = []
    for start, end, tensors in _memories({**registered, **{id(t): t for t in plain}}.values()):
        own = [id(t) for t in tensors if id(t) in registered]
        again = any(at not in parameters and (buffer_ids.count(at) > 1 or at in held) for at in own)
        if own and (again or _overlap(start, end, tensors)):
            ties.append((start, end, tensors))
    return ties


def _memories(tensors: Iterable[torch.Tensor]) -> List[Tuple[int, int, List[torch.Tensor]]]:
    """`tensors` by the memory they are over: (its first address, the one after its last, the tensors). Storages that overlap
    are one memory: each `torch.from_numpy` of an array, or of a part of it, makes a storage of its own."""
    spans = []
    for order, t in enumerate(tensors):
        if t.layout is torch.strided and not torch.nn.parameter.is_lazy(t) and not t.is_meta and t.numel():
            storage = t.untyped_storage()
            spans.append((str(t.device), storage.data_ptr(), storage.data_ptr() + storage.nbytes(), order, t))
    memories: List[List[Any]] = []
    for device, start, end, _, t in sorted(spans, key=lambda span: span[:4]):
        if memories and memories[-1][0] == device and start < memories[-1][2]:
            memories[-1][2] = max(memories[-1][2], end)
            memories[-1][3].append(t)
        else:
            memories.append([device, start, end, [t]])
    # A part that starts inside a value (a field of a packed record) can't be a view of a copy: it is moved on its own.
    aligned = ((s, e, [t for t in ts if (t.data_ptr() - s) % t.element_size() == 0]) for _, s, e, ts in memories)
    return [(start, end, over) for start, end, over in aligned if over]


def _overlap(start: int, end: int, tensors: List[torch.Tensor]) -> bool:
    """Whether two of these tensors over one memory have a value in common, as views of it in different dtypes are taken to."""
    if len(tensors) < 2 or len({t.dtype for t in tensors}) > 1:
        return len(tensors) > 1
    size = tensors[0].element_size()
    places = torch.arange((end - start) // size)
    used = torch.zeros(len(places), dtype=torch.bool)
    for t in tensors:
        at = places.as_strided(t.size(), t.stride(), (t.data_ptr() - start) // size).reshape(-1)
        if bool(used[at].any()):
            return True
        used[at] = True
    return False
