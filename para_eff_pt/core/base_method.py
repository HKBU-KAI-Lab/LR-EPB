from .kernels.adamw_kernel import AdamWKernel

METHODS = {}


def register_method(name):
    def register(cls):
        METHODS[name] = cls
        return cls

    return register


def get_method(name):
    return METHODS[name]()


class BaseMethod:
    def wrap_model(self, model, args):
        return model

    def build_param_groups(self, model, args):
        return [{"params": [p for p in model.parameters() if p.requires_grad]}]

    def get_gradient_handler(self, args):
        return None

    def get_momentum_kernel(self, args):
        return AdamWKernel()

    def build_optimizer(self, param_groups, args):
        return None

    def on_step_begin(self, step, model, **kwargs):
        return None

    def on_step_end(self, step, model, **kwargs):
        return None
