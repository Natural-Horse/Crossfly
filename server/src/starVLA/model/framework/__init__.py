def build_framework(cfg):
    name=cfg.framework.name
    if name=='QwenPI':
        from .QwenPI import Qwen_PI
        return Qwen_PI(cfg)
    if name=='QwenOFT':
        from .QwenOFT import Qwenvl_OFT
        return Qwenvl_OFT(cfg)
    if name=='QwenFast':
        from .QwenFast import Qwenvl_Fast
        return Qwenvl_Fast(cfg)
    if name=='QwenGR00T':
        from .QwenGR00T import Qwen_GR00T
        return Qwen_GR00T(cfg)
    raise ValueError('Supported: QwenPI, QwenOFT, QwenFast, vanilla QwenGR00T')
