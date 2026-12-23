class ResearchDeskError(RuntimeError):
    """Base exception for ResearchDesk."""

    def __init__(
        self,
        error_type: str,
        message: str,
        retryable: bool = False,
    ):
        super().__init__(message)

        self.error_type = error_type
        self.message = message
        self.retryable = retryable

    def to_dict(self) -> dict:
        """Convert the exception into structured data."""

        return {
            "error_type": self.error_type,
            "message": self.message,
            "retryable": self.retryable,
        }


class LLMError(ResearchDeskError):
    """Model request or response error."""

    pass


class ToolExecutionError(ResearchDeskError):
    """Tool execution error."""

    pass


class CitationError(ResearchDeskError):
    """Citation validation error."""

    pass


class AgentExecutionError(ResearchDeskError):
    """Agent workflow execution error."""

    pass


class DatabaseError(ResearchDeskError):
    """Database operation error."""

    pass