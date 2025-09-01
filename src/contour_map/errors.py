"""
Custom exceptions for contour mapping application.

This module defines domain-specific exceptions that provide clear
error messages and enable proper error handling throughout the application.
"""


class ContourMapError(Exception):
    """Base exception for all contour mapping errors."""

    def __init__(self, message: str, details: str | None = None) -> None:
        """Initialize with message and optional details."""
        super().__init__(message)
        self.message = message
        self.details = details

    def __str__(self) -> str:
        """Return formatted error message."""
        if self.details:
            return f"{self.message}: {self.details}"
        return self.message


class InvalidImageError(ContourMapError):
    """Raised when an image is invalid or cannot be processed."""

    def __init__(self, message: str = "Invalid image", details: str | None = None) -> None:
        super().__init__(message, details)


class ImageTooLargeError(InvalidImageError):
    """Raised when an image exceeds size limits."""

    def __init__(self, size_mb: float, max_size_mb: float) -> None:
        message = f"Image too large: {size_mb:.1f}MB exceeds limit of {max_size_mb}MB"
        super().__init__(message)
        self.size_mb = size_mb
        self.max_size_mb = max_size_mb


class EmptyImageError(InvalidImageError):
    """Raised when an image is empty or has zero dimensions."""

    def __init__(self, shape: tuple[int, ...] | None = None) -> None:
        if shape:
            message = f"Empty image with shape {shape}"
        else:
            message = "Empty image"
        super().__init__(message)
        self.shape = shape


class InvalidImageFormatError(InvalidImageError):
    """Raised when an image format is not supported."""

    def __init__(self, format_info: str, supported_formats: list[str] | None = None) -> None:
        message = f"Unsupported image format: {format_info}"
        if supported_formats:
            details = f"Supported formats: {', '.join(supported_formats)}"
        else:
            details = None
        super().__init__(message, details)
        self.format_info = format_info
        self.supported_formats = supported_formats


class EmptyContourError(ContourMapError):
    """Raised when contour extraction produces no results."""

    def __init__(self, levels: list[int] | None = None) -> None:
        if levels:
            message = f"No contours found for levels {levels}"
        else:
            message = "No contours found"
        super().__init__(message)
        self.levels = levels


class ContourExtractionError(ContourMapError):
    """Raised when contour extraction fails."""

    def __init__(self, message: str = "Contour extraction failed", details: str | None = None) -> None:
        super().__init__(message, details)


class ExportError(ContourMapError):
    """Raised when export operations fail."""

    def __init__(self, export_type: str, path: str, details: str | None = None) -> None:
        message = f"Failed to export {export_type} to {path}"
        super().__init__(message, details)
        self.export_type = export_type
        self.path = path


class SVGExportError(ExportError):
    """Raised when SVG export fails."""

    def __init__(self, path: str, details: str | None = None) -> None:
        super().__init__("SVG", path, details)


class JSONExportError(ExportError):
    """Raised when JSON export fails."""

    def __init__(self, path: str, details: str | None = None) -> None:
        super().__init__("JSON", path, details)


class PNGExportError(ExportError):
    """Raised when PNG export fails."""

    def __init__(self, path: str, details: str | None = None) -> None:
        super().__init__("PNG", path, details)


class ConfigError(ContourMapError):
    """Raised when configuration is invalid."""

    def __init__(self, message: str = "Invalid configuration", details: str | None = None) -> None:
        super().__init__(message, details)


class ConfigFileError(ConfigError):
    """Raised when configuration file cannot be loaded."""

    def __init__(self, path: str, details: str | None = None) -> None:
        message = f"Failed to load configuration from {path}"
        super().__init__(message, details)
        self.path = path


class ConfigValidationError(ConfigError):
    """Raised when configuration values are invalid."""

    def __init__(self, field: str, value: str, reason: str) -> None:
        message = f"Invalid value for '{field}': {value}"
        super().__init__(message, reason)
        self.field = field
        self.value = value
        self.reason = reason


class ProcessingError(ContourMapError):
    """Raised when image processing operations fail."""

    def __init__(self, operation: str, details: str | None = None) -> None:
        message = f"Processing failed during {operation}"
        super().__init__(message, details)
        self.operation = operation


class SmoothingError(ProcessingError):
    """Raised when Gaussian smoothing fails."""

    def __init__(self, details: str | None = None) -> None:
        super().__init__("Gaussian smoothing", details)


class GradientError(ProcessingError):
    """Raised when gradient computation fails."""

    def __init__(self, details: str | None = None) -> None:
        super().__init__("gradient computation", details)


class EdgeDetectionError(ProcessingError):
    """Raised when edge detection fails."""

    def __init__(self, details: str | None = None) -> None:
        super().__init__("edge detection", details)


class CacheError(ContourMapError):
    """Raised when caching operations fail."""

    def __init__(self, operation: str, details: str | None = None) -> None:
        message = f"Cache {operation} failed"
        super().__init__(message, details)
        self.operation = operation


class UIError(ContourMapError):
    """Raised when UI operations fail."""

    def __init__(self, component: str, details: str | None = None) -> None:
        message = f"UI error in {component}"
        super().__init__(message, details)
        self.component = component


class CallbackError(UIError):
    """Raised when Dash callback execution fails."""

    def __init__(self, callback_name: str, details: str | None = None) -> None:
        message = f"Callback '{callback_name}' failed"
        super().__init__("callback", details)
        self.callback_name = callback_name
