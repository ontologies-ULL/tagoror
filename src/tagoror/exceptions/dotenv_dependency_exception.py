from .critical_system_exception import CriticalSystemException


class DotenvDependencyException(CriticalSystemException):
    """Raised when the optional dotenv dependency is unavailable."""

    def __init__(
        self,
        message: str = (
            "python-dotenv is not installed. Install it with "
            "'pip install python-dotenv' or add it to the project dependencies."
        ),
    ):
        super().__init__(message)
