"""VideoEdit. Agent decisions are data. Only trusted renderer code runs here."""

__version__ = "0.2.0"
__all__ = ["RenderProfile", "TextToVideo", "verify_generation"]


def __getattr__(name):
    if name in __all__:
        from .generate import TextToVideo
        from .generation_protocol import RenderProfile, verify_generation

        return {
            "TextToVideo": TextToVideo,
            "RenderProfile": RenderProfile,
            "verify_generation": verify_generation,
        }[name]
    raise AttributeError(name)
