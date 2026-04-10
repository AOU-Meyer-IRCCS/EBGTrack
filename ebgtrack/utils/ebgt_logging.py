"""
EBGTrack structured logging system.
Provides structured logging capabilities for all pipeline steps,
combining process output and metadata in JSON log files.
"""

import os
import sys
import json
import time
import datetime
import traceback
from typing import Dict, List, Optional, Any, Union
from contextlib import contextmanager
from functools import wraps
import subprocess
import threading
from enum import Enum
from .print_utils import print_error, print_success, print_warning
from .io import ensure_dir_exists
from .exceptions import ValidationError


def _json_sanitize(value: Any) -> Any:
    """Convert common non-JSON-serializable objects into JSON-safe primitives.

    This is intentionally defensive because pipeline metadata can include Enums
    (e.g., ScanModality), Paths, numpy scalars, etc.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return getattr(value, "value", str(value))
    if isinstance(value, dict):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_sanitize(v) for v in value]

    # Numpy scalars/arrays (avoid importing numpy)
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return _json_sanitize(value.item())
        except Exception:
            pass

    # Fallback: stringify anything else
    try:
        return str(value)
    except Exception:
        return repr(value)


class EBGTLogManager:
    """Manager for EBGTrack structured logging."""
    
    def __init__(self, log_dir: str):
        """
        Initialize the log manager.
        
        Args:
            log_dir: Directory where logs will be stored
        """
        self.log_dir = log_dir
        ensure_dir_exists(log_dir)
        self._active_logs = {}  # Track active logs by name
        self._locks = {}  # Thread safety for concurrent writes
    
    def _get_log_path(self, log_name: str) -> str:
        """Get the full path for a log file."""
        return os.path.join(self.log_dir, f"{log_name}.ebgt.log")
    
    def _get_lock(self, log_name: str) -> threading.Lock:
        """Get or create a lock for a log file."""
        if log_name not in self._locks:
            self._locks[log_name] = threading.Lock()
        return self._locks[log_name]
    
    def create_log(self, log_name: str, step_type: str, description: str = "", 
                   metadata: Optional[Dict] = None) -> None:
        """
        Create a new structured log file.
        
        Args:
            log_name: Name of the log (e.g., 'brain_srr', 'segmentation')
            step_type: Type of pipeline step (e.g., 'srr', 'segmentation', 'preprocessing')
            description: Human-readable description of the step
            metadata: Initial metadata for the log
        """
        log_path = self._get_log_path(log_name)
        
        # Ensure the log directory exists before writing
        ensure_dir_exists(os.path.dirname(log_path))
        
        log_data = {
            "ebgt_log": {
                "version": "1.0",
                "created_at": datetime.datetime.now().isoformat(),
                "step_type": step_type,
                "description": description,
                "status": "initialized"
            },
            "metadata": _json_sanitize(metadata or {}),
            "messages": [],
            "result": {}
        }
        
        with self._get_lock(log_name):
            with open(log_path, 'w') as f:
                json.dump(log_data, f, indent=2)
            
            self._active_logs[log_name] = log_data
    
    def log_message(self, log_name: str, message: str, level: str = "info", 
                    timestamp: Optional[str] = None) -> None:
        """
        Add a message to the log.
        
        Args:
            log_name: Name of the log
            message: Message content
            level: Message level (info, warning, error, debug)
            timestamp: Custom timestamp (defaults to current time)
        """
        if log_name not in self._active_logs:
            self.create_log(log_name, "unknown")
        
        message_data = {
            "timestamp": timestamp or datetime.datetime.now().isoformat(),
            "level": level,
            "message": message
        }
        
        log_path = self._get_log_path(log_name)
        
        with self._get_lock(log_name):
            # Reload the latest version in case another process modified it
            try:
                with open(log_path, 'r') as f:
                    log_data = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                # If file doesn't exist or is corrupted, create a new one
                self.create_log(log_name, "unknown")
                with open(log_path, 'r') as f:
                    log_data = json.load(f)
            
            log_data["messages"].append(message_data)
            
            # Also print to console for immediate visibility with appropriate formatting
            if level == "error":
                print_error(message)
            elif level == "warning":
                print_warning(message)
            elif level == "success":
                print_success(message)
            else:
                print(message)
            
            with open(log_path, 'w') as f:
                json.dump(log_data, f, indent=2)
            
            # Update our in-memory copy
            if log_name in self._active_logs:
                self._active_logs[log_name] = log_data
    
    def update_metadata(self, log_name: str, metadata_update: Dict) -> None:
        """
        Update metadata for a log.
        
        Args:
            log_name: Name of the log
            metadata_update: Dictionary with metadata updates
        """
        if log_name not in self._active_logs:
            self.create_log(log_name, "unknown")
        
        log_path = self._get_log_path(log_name)
        metadata_update = _json_sanitize(metadata_update)
        
        with self._get_lock(log_name):
            # Reload the latest version. Be resilient to partial writes/corrupt JSON.
            try:
                with open(log_path, 'r') as f:
                    log_data = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                self.create_log(log_name, "unknown")
                with open(log_path, 'r') as f:
                    log_data = json.load(f)
            
            # Update metadata, merging with existing
            if "metadata" not in log_data:
                log_data["metadata"] = {}
            
            for key, value in metadata_update.items():
                if key in log_data["metadata"] and isinstance(log_data["metadata"][key], dict) and isinstance(value, dict):
                    # Merge dictionaries
                    log_data["metadata"][key].update(value)
                else:
                    log_data["metadata"][key] = value
            
            with open(log_path, 'w') as f:
                json.dump(log_data, f, indent=2)
            
            # Update our in-memory copy
            self._active_logs[log_name] = log_data
    
    def finalize_log(self, log_name: str, success: bool, result: Optional[Dict] = None) -> None:
        """
        Mark a log as completed with final status and results.
        
        Args:
            log_name: Name of the log
            success: Whether the step completed successfully
            result: Final results dictionary
        """
        log_path = self._get_log_path(log_name)
        
        with self._get_lock(log_name):
            # Ensure directory exists
            ensure_dir_exists(os.path.dirname(log_path))
            
            try:
                with open(log_path, 'r') as f:
                    log_data = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                # If file doesn't exist or is corrupted, create a minimal one
                self.create_log(log_name, "unknown")
                with open(log_path, 'r') as f:
                    log_data = json.load(f)
            
            log_data["ebgt_log"]["status"] = "completed" if success else "failed"
            log_data["ebgt_log"]["completed_at"] = datetime.datetime.now().isoformat()
            
            if result:
                log_data["result"] = _json_sanitize(result)
                # Save key results to metadata for easier access
                log_data["metadata"]["summary"] = {
                    "success": success,
                    "result_keys": list(result.keys()) if isinstance(result, dict) else []
                }
            
            with open(log_path, 'w') as f:
                json.dump(log_data, f, indent=2)
            
            # Remove from active logs
            if log_name in self._active_logs:
                del self._active_logs[log_name]
    
    @contextmanager
    def capture_subprocess(self, log_name: str, command: List[str], description: str = "",
                           metadata: Optional[Dict] = None):
        """
        Context manager to capture subprocess output and errors in the log.
        
        Args:
            log_name: Name of the log
            command: Command to execute
            description: Description of the subprocess
            metadata: Additional metadata to log
        
        Yields:
            A tuple of (return_code, output)
        """
        self.log_message(log_name, f"Starting subprocess: {description}")
        self.log_message(log_name, f"Command: {' '.join(command)}", level="debug")
        
        if metadata:
            self.update_metadata(log_name, {"subprocess_metadata": metadata})
        
        start_time = time.time()
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1
            )
            
            output_lines = []
            
            # Read output line by line in real-time
            for line in iter(process.stdout.readline, ''):
                output_lines.append(line.rstrip())
                self.log_message(log_name, line.rstrip(), level="debug")
            
            process.wait()
            end_time = time.time()
            duration = end_time - start_time
            
            output = '\n'.join(output_lines)
            return_code = process.returncode
            
            subprocess_result = {
                "command": ' '.join(command),
                "return_code": return_code,
                "duration_seconds": duration,
                "output_preview": output[:500] + "..." if len(output) > 500 else output,
                "start_time": datetime.datetime.fromtimestamp(start_time).isoformat(),
                "end_time": datetime.datetime.fromtimestamp(end_time).isoformat()
            }
            
            if return_code == 0:
                self.log_message(log_name, f"Subprocess completed successfully in {duration:.2f}s", level="success")
                self.update_metadata(log_name, {"subprocess_result": subprocess_result})
                yield return_code, output
            else:
                self.log_message(log_name, f"Subprocess failed with return code {return_code}", level="error")
                self.update_metadata(log_name, {"subprocess_result": subprocess_result})
                yield return_code, output
                
        except Exception as e:
            end_time = time.time()
            duration = end_time - start_time
            self.log_message(log_name, f"Exception during subprocess: {str(e)}", level="error")
            
            subprocess_result = {
                "command": ' '.join(command),
                "exception": str(e),
                "duration_seconds": duration,
                "start_time": datetime.datetime.fromtimestamp(start_time).isoformat(),
                "end_time": datetime.datetime.fromtimestamp(end_time).isoformat()
            }
            
            self.update_metadata(log_name, {"subprocess_result": subprocess_result})
            yield -1, str(e)
    
    @contextmanager
    def log_step(self, log_name: str, step_type: str, description: str = "", 
                 metadata: Optional[Dict] = None):
        """
        Context manager for logging a pipeline step.
        
        Args:
            log_name: Name of the log
            step_type: Type of step
            description: Description of the step
            metadata: Initial metadata
        
        Yields:
            The log manager for additional logging within the step
        """
        self.create_log(log_name, step_type, description, metadata)
        start_time = time.time()
        
        try:
            yield self
            end_time = time.time()
            duration = end_time - start_time
            
            self.log_message(log_name, f"Step completed in {duration:.2f}s", level="success")
            self.update_metadata(log_name, {"duration_seconds": duration})
            self.finalize_log(log_name, True)
        except Exception as e:
            end_time = time.time()
            duration = end_time - start_time
            
            self.log_message(log_name, f"Step failed with exception: {str(e)}", level="error")
            self.update_metadata(log_name, {
                "duration_seconds": duration,
                "exception": str(e),
                "traceback": traceback.format_exc()
            })
            self.finalize_log(log_name, False)
            raise


# Global log manager cache (per log directory)
_log_managers: Dict[str, EBGTLogManager] = {}
_log_managers_lock = threading.Lock()


def get_log_manager(output_dir: str) -> EBGTLogManager:
    """Get or create a log manager for the given output directory.

    Important: we return a singleton per log_dir so concurrent writers share the same
    in-process locks. This prevents Windows file-sharing stalls and JSON corruption.
    """
    log_dir = os.path.join(output_dir, "logs")
    with _log_managers_lock:
        existing = _log_managers.get(log_dir)
        if existing is not None:
            return existing
        manager = EBGTLogManager(log_dir)
        _log_managers[log_dir] = manager
        return manager


def log_step(log_name: str, step_type: str, description: str = "", metadata: Optional[Dict] = None):
    """
    Decorator for logging a function as a pipeline step.
    
    Args:
        log_name: Name of the log file
        step_type: Type of pipeline step
        description: Description of the step
        metadata: Initial metadata
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Try to extract output_dir from kwargs or args
            output_dir = kwargs.get('output_dir')
            if not output_dir and len(args) > 0:
                # If first positional argument is a string, assume it's output_dir
                if isinstance(args[0], str):
                    output_dir = args[0]
            
            if not output_dir:
                raise ValidationError("Could not determine output_dir for logging")
            
            logger = get_log_manager(output_dir)
            
            with logger.log_step(log_name, step_type, description, metadata):
                return func(*args, **kwargs)
        
        return wrapper
    return decorator