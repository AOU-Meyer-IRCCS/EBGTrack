"""
Custom exceptions for the brain analysis package.
Provides centralized exception handling for better error management and debugging.
"""

class EBGTrackException(Exception):
    """Base exception class for EBGTrack package."""
    
    def __init__(self, message: str, details: dict = None):
        """
        Initialize the exception with a message and optional details.
        
        Args:
            message: Error message
            details: Optional dictionary with additional error details
        """
        super().__init__(message)
        self.message = message
        self.details = details or {}
    
    def __str__(self):
        if self.details:
            details_str = ", ".join(f"{k}={v}" for k, v in self.details.items())
            return f"{self.message} (Details: {details_str})"
        return self.message

class FileNotFound(EBGTrackException):
    """Raised when a required file is not found."""
    
    def __init__(self, file_path: str, details: dict = None):
        message = f"File not found: {file_path}"
        super().__init__(message, details or {"file_path": file_path})

class DirectoryNotFound(EBGTrackException):
    """Raised when a required directory is not found."""
    
    def __init__(self, dir_path: str, details: dict = None):
        message = f"Directory not found: {dir_path}"
        super().__init__(message, details or {"dir_path": dir_path})

class InvalidDataFormat(EBGTrackException):
    """Raised when data has an unexpected format."""
    
    def __init__(self, message: str, details: dict = None):
        super().__init__(f"Invalid data format: {message}", details)

class ProcessingError(EBGTrackException):
    """Raised when a processing step fails."""
    
    def __init__(self, step_name: str, message: str, details: dict = None):
        full_message = f"Error in processing step '{step_name}': {message}"
        details_dict = {"step_name": step_name}
        if details:
            details_dict.update(details)
        super().__init__(full_message, details_dict)

class ValidationError(EBGTrackException):
    """Raised when validation fails."""
    
    def __init__(self, message: str, details: dict = None):
        super().__init__(f"Validation error: {message}", details)

class ConfigurationError(EBGTrackException):
    """Raised when there's a configuration issue."""
    
    def __init__(self, message: str, details: dict = None):
        super().__init__(f"Configuration error: {message}", details)

class FeatureExtractionError(EBGTrackException):
    """Raised when feature extraction fails."""
    
    def __init__(self, feature_type: str, message: str, details: dict = None):
        full_message = f"Error extracting {feature_type} features: {message}"
        details_dict = {"feature_type": feature_type}
        if details:
            details_dict.update(details)
        super().__init__(full_message, details_dict)

class PipelineError(EBGTrackException):
    """Raised when a pipeline execution fails."""
    
    def __init__(self, pipeline_name: str, message: str, details: dict = None):
        full_message = f"Error in pipeline '{pipeline_name}': {message}"
        details_dict = {"pipeline_name": pipeline_name}
        if details:
            details_dict.update(details)
        super().__init__(full_message, details_dict)

class DockerError(EBGTrackException):
    """Raised when a Docker operation fails."""
    
    def __init__(self, message: str, details: dict = None):
        super().__init__(f"Docker error: {message}", details)

def handle_exception(exception: Exception, context: dict = None):
    """
    Handle an exception with proper logging and context.
    
    Args:
        exception: The exception to handle
        context: Optional context dictionary for additional information
    """
    if isinstance(exception, EBGTrackException):
        # Already a custom exception, just add context
        if context:
            exception.details.update(context)
        return exception
    else:
        # Convert to a generic processing error
        return EBGTrackException(
            f"Unexpected error: {str(exception)}",
            {"original_exception": type(exception).__name__, "context": context}
        )