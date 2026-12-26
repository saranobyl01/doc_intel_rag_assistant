class AppError(Exception):
    """Base class for expected, user-facing errors."""

    status_code = 400
    code = "app_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class UnsupportedFileTypeError(AppError):
    status_code = 415
    code = "unsupported_file_type"


class FileTooLargeError(AppError):
    status_code = 413
    code = "file_too_large"


class ExtractionError(AppError):
    status_code = 422
    code = "extraction_failed"


class DocumentNotFoundError(AppError):
    status_code = 404
    code = "document_not_found"


class InvalidParameterError(AppError):
    status_code = 422
    code = "invalid_parameter"


class EmbeddingServiceError(AppError):
    status_code = 503  # "service unavailable": a dependency (Ollama) isn't working
    code = "embedding_service_error"


class LLMServiceError(AppError):
    status_code = 503
    code = "llm_service_error"


class DocumentBusyError(AppError):
    status_code = 409
    code = "document_busy"
