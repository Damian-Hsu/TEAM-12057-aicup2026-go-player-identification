import types, gc
import numpy as np

def retain_selected_namespace(ns, data_names):
    keep = set(data_names) | {'__builtins__', '__name__'}
    queue = [k for k, v in ns.items() if isinstance(v, types.FunctionType)]

    def names(code):
        yield from code.co_names
        for value in code.co_consts:
            if isinstance(value, types.CodeType):
                yield from names(value)
    seen = set()
    while queue:
        key = queue.pop()
        if key in seen:
            continue
        seen.add(key)
        keep.add(key)
        fn = ns.get(key)
        if isinstance(fn, types.FunctionType) and fn.__globals__ is ns:
            for dep in names(fn.__code__):
                if dep in ns:
                    keep.add(dep)
                    if isinstance(ns[dep], types.FunctionType):
                        queue.append(dep)
    removed = {}
    for key in list(ns):
        if key not in keep:
            value = ns.pop(key)
            if isinstance(value, np.ndarray):
                removed[key] = dict(shape=list(value.shape), bytes=int(value.nbytes))
    gc.collect()
    return removed
