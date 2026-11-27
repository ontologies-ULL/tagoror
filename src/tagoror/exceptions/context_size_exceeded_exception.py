class ContextSizeExceededException(Exception):
    """The provider cannot fit the request in the model context window."""

    def __init__(
        self,
        message: str = "The model context size has been exceeded.",
        model_name: str | None = None,
    ):
        self.model_name = model_name
        super().__init__(message)
