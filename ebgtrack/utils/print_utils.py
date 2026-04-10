try:
    from termcolor import colored
except ImportError:
    # Fallback if termcolor is not installed (e.g. inside Slicer)
    def colored(text, color=None, on_color=None, attrs=None):
        return text


class Message:
    ERROR = 1
    WARNING = 2
    SUCCESS = 3
    PROGRESS = 4
    FILE = 5    

    def __init__(self, level: int, color: str = None, message: str = None):
        self.level = level
        self.color = color
        self.message = message
        self.display = self.get_print_function()
   

    def get_print_function(self):
        from ..configs.configuration import get_verbosity
        if get_verbosity() >= self.level:
            return lambda: print(colored(self.message, self.color), flush=True)
        return lambda: None

class ErrorMessage(Message):
    def __init__(self, message: str):
        super().__init__(Message.ERROR, color="red", message=message)
class WarningMessage(Message):
    def __init__(self, message: str):
        super().__init__(Message.WARNING, color="yellow", message=message)
class SuccessMessage(Message):
    def __init__(self, message: str):
        super().__init__(Message.SUCCESS, color="green", message=message)
class ProgressMessage(Message):
    def __init__(self, message: str):
        super().__init__(Message.PROGRESS, color="cyan", message=message)
class FileMessage(Message):
    def __init__(self, message: str):
        super().__init__(Message.FILE, color="magenta", message=message)

def print_error(message: str) -> None:
    """Print error messages in red."""
    ErrorMessage(message).display()

def print_warning(message: str) -> None:
    """Print warning messages in yellow."""
    WarningMessage(message).display()

def print_success(message: str) -> None:
    """Print success messages in green."""
    SuccessMessage(message).display()

def print_progress(message: str) -> None:
    """Print progress messages in cyan."""
    ProgressMessage(message).display()

def print_file(message: str) -> None:
    """Print file-related messages in magenta."""
    FileMessage(message).display()