import torch


def tensor_bytes(obj, seen=None, objects=None):
    if seen is None:
        seen = set()
    if objects is None:
        objects = set()
    if torch.is_tensor(obj):
        if obj.device.type != "cuda":
            return 0
        st = obj.untyped_storage()
        key = (st.data_ptr(), st.nbytes())
        if key in seen:
            return 0
        seen.add(key)
        return st.nbytes()
    if id(obj) in objects:
        return 0
    objects.add(id(obj))
    if isinstance(obj, dict):
        return sum(tensor_bytes(x, seen, objects) for x in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(tensor_bytes(x, seen, objects) for x in obj)
    if hasattr(obj, "__dict__"):
        return tensor_bytes(vars(obj), seen, objects)
    return 0


def optimizer_states(opt):
    states = []
    visited = set()

    def walk(obj):
        if id(obj) in visited:
            return
        visited.add(id(obj))
        if isinstance(obj, torch.optim.Optimizer):
            states.append(obj.state)
            for name, value in vars(obj).items():
                if name not in ("state", "param_groups", "defaults"):
                    walk(value)
        elif isinstance(obj, dict):
            for value in obj.values():
                walk(value)
        elif isinstance(obj, (tuple, list)):
            for value in obj:
                walk(value)

    walk(opt)
    return states


def optimizer_state_bytes(opt):
    return tensor_bytes(optimizer_states(opt))


def storage_summary(model, opt):
    from collections import Counter

    seen = set()

    def describe(objs):
        totals = Counter()

        def visit(x):
            if id(x) in seen:
                return
            seen.add(id(x))
            if torch.is_tensor(x):
                if x.device.type == "cuda":
                    st = x.untyped_storage()
                    key = (st.data_ptr(), st.nbytes())
                    if key not in seen:
                        seen.add(key)
                        totals[str(x.dtype)] += st.nbytes()
            elif isinstance(x, dict):
                for v in x.values():
                    visit(v)
            elif isinstance(x, (list, tuple)):
                for v in x:
                    visit(v)
            elif hasattr(x, "__dict__"):
                visit(vars(x))

        visit(objs)
        return dict(totals)

    params = list(model.parameters())
    grads = [x.grad for x in params]
    states = optimizer_states(opt)
    data = dict(
        weights=describe(params), gradients=describe(grads), optimizer=describe(states)
    )
    data["moments"] = {
        key: tensor_bytes(
            [
                s.get(key)
                for state in states
                for s in state.values()
                if isinstance(s, dict)
            ]
        )
        for key in ("exp_avg", "exp_avg_sq")
    }
    return data
