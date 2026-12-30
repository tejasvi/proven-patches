"""flagscope.py: torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False only INSIDE the added layers.

scope_flag(layers): a forward pre-hook on each given module saves the current value and sets False; a forward hook restores it.
watch(layers, name, stats): a forward pre-hook counts the calls of the given modules and the value of the flag at each call, so a test
can show that the added layers ran with False and every original layer with the stock default.
DEFAULT is the value of the flag when this module is imported (the stock default of the installed torch, True on torch 2.9)."""
import torch

DEFAULT = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction


def scope_flag(layers):
    saved = []

    def pre(mod, args):
        saved.append(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def post(mod, args, out):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = saved.pop()

    hs = []
    for l in layers:
        hs.append(l.register_forward_pre_hook(pre))
        hs.append(l.register_forward_hook(post))
    return hs


def watch(layers, name, stats):
    def pre(mod, args):
        v = bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        stats.setdefault(name, {'calls': 0, 'flag_true': 0, 'flag_false': 0})
        stats[name]['calls'] += 1
        stats[name]['flag_true' if v else 'flag_false'] += 1
    return [l.register_forward_pre_hook(pre) for l in layers]


def remove(hs):
    for h in hs:
        h.remove()
