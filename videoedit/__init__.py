"""Agent-directed long-horizon video generation and independent evaluation."""

__version__ = "0.4.0"
__all__ = ["Experiment", "RenderProfile", "TextToVideo", "verify_generation"]


def __getattr__(name):
    if name in __all__:
        from .experiment import Experiment
        from .generate import TextToVideo
        from .generation_protocol import RenderProfile, verify_generation

        return {
            "Experiment": Experiment,
            "TextToVideo": TextToVideo,
            "RenderProfile": RenderProfile,
            "verify_generation": verify_generation,
        }[name]
    raise AttributeError(name)
