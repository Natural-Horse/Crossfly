def get_vlm_model(config):
    from .plain_qwen import PlainQwenInterface
    return PlainQwenInterface(config)
