"""
Scale2CAD Custom Exceptions
============================
All pipeline-specific exceptions. Import from here — never define
exception classes inline in stage modules.
"""


class Scale2CADError(Exception):
    """Base class for all Scale2CAD pipeline errors."""


class RulerDetectionError(Scale2CADError):
    """
    Raised when the ruler scale cannot be reliably detected.

    This occurs when HoughLinesP finds too few candidate tick marks,
    the detected tick spacing has too-high variance, or no lines are
    found in the ruler region of the image.
    """


class InsufficientPassesError(Scale2CADError):
    """
    Raised when fewer than the required number of TripoSR passes succeed.

    The pipeline requires at least 3 successful mesh reconstructions to
    compute a meaningful standard-deviation confidence signal. If perturbation
    passes fail (e.g. OOM, model error), this exception is raised with the
    count of successful passes included in the message.

    Attributes:
        n_successful: Number of passes that completed without error.
        n_required: Minimum required (always 3).
    """

    def __init__(self, n_successful: int, n_required: int = 3) -> None:
        self.n_successful = n_successful
        self.n_required = n_required
        super().__init__(
            f"Only {n_successful} TripoSR pass(es) succeeded; "
            f"need at least {n_required} for confidence estimation."
        )


class CADExportError(Scale2CADError):
    """
    Raised when both STEP and OBJ export fail.

    Normally the pipeline degrades from STEP → OBJ automatically.
    This exception is only raised when the OBJ fallback also fails.
    """


class InsufficientViewsError(Scale2CADError):
    """
    Raised when fewer than the minimum number of views are provided for
    multi-view mode.

    Attributes:
        n_provided: Number of images provided by the user.
        n_required: Minimum required (from Config.min_multi_views).
    """

    def __init__(self, n_provided: int, n_required: int = 3) -> None:
        self.n_provided = n_provided
        self.n_required = n_required
        super().__init__(
            f"Multi-view mode requires at least {n_required} images; "
            f"only {n_provided} were provided."
        )


class ModelLoadError(Scale2CADError):
    """
    Raised when a neural model cannot be loaded (missing weights, OOM, etc.).

    Attributes:
        model_name: Human-readable name of the model that failed to load.
    """

    def __init__(self, model_name: str, reason: str) -> None:
        self.model_name = model_name
        super().__init__(f"Failed to load {model_name!r}: {reason}")


class PointCloudAlignmentError(Scale2CADError):
    """
    Raised when global point cloud alignment fails in multi-view mode.
    The pipeline will attempt to continue with a partial point cloud.
    """


class MeshReconstructionError(Scale2CADError):
    """
    Raised when Poisson surface reconstruction or mesh cleanup fails.
    """
