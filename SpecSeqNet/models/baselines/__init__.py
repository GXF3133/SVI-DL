"""对比方法。

各实现按需导入，避免引入互不相关的依赖。用法：
    model = build_baseline("phasenet")
"""

from importlib import import_module

_REGISTRY = {
    "phasenet": ("phasenet", "PhaseNet1D"),
    "eqtransformer": ("eqtransformer", "EQTransformer1D"),
    "seist": ("seist", "SeisT1D"),
    "segphase": ("segphase", "SegPhase1D"),
    "xiaonet": ("xiaonet", "XiaoNet1D"),
    "dtpp": ("dtpp", "DTPP1D"),
    "swinir": ("swinir", "SwinIR1D"),
}


def available():
    """返回可用的对比方法名称。"""
    return sorted(_REGISTRY)


def build_baseline(name, **kwargs):
    """按名称构建对比模型。"""
    if name not in _REGISTRY:
        raise KeyError(f"未知的方法 {name}，可选：{', '.join(available())}")
    module_name, class_name = _REGISTRY[name]
    module = import_module(f"{__name__}.{module_name}")
    return getattr(module, class_name)(**kwargs)


__all__ = ["build_baseline", "available"]