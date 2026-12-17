from para_eff_pt.core.base_method import BaseMethod, register_method
from para_eff_pt.utils.low_rank.factors import factorize


@register_method("lorafa")
class VanillaMethod(BaseMethod):
    def wrap_model(self, model, args):
        return factorize(model, args)
