"""
Docker utility module for cross-platform Docker operations.
Handles user permissions and Docker command construction.
"""

import os
import platform
import subprocess
from typing import List, Optional, Dict, Any, Tuple
from .print_utils import print_error, print_warning, print_progress
from ..configs.configuration import get_docker_image

def get_user_permissions() -> tuple:
    """
    Get user UID and GID for Docker operations.
    Returns (None, None) on Windows.
    
    Returns:
        Tuple of (uid, gid) or (None, None) on Windows
    """
    if platform.system() == "Windows":
        return None, None
    else:
        return os.getuid(), os.getgid()


def build_docker_command(
    image: str,
    volumes: Dict[str, str],
    command: List[str],
    user_permissions: bool = True,
    remove: bool = False,
    additional_args: Optional[List[str]] = None
) -> List[str]:
    """
    Build a Docker command with proper user permissions and volume mounts.
    
    Args:
        image: Docker image name
        volumes: Dictionary of host:container volume mappings (host paths must be absolute)
        command: Command to run inside the container
        user_permissions: Whether to set user permissions (ignored on Windows)
        additional_args: Additional Docker arguments
        
    Returns:
        Complete Docker command as list of strings
    """
    docker_cmd = ["docker", "run"]
    # Add remove flag
    if remove:
        docker_cmd.append("--rm")

    # Add user permissions on Unix systems
    if user_permissions and platform.system() != "Windows":
        uid, gid = get_user_permissions()
        if uid is not None and gid is not None:
            docker_cmd.extend(["-u", f"{uid}:{gid}"])
    
    # Add additional arguments
    if additional_args:
        docker_cmd.extend(additional_args)
    
    # Add volume mounts - ENSURE ABSOLUTE PATHS
    for host_path, container_path in volumes.items():
        # Critical: Docker requires absolute paths for volume mounts
        if not os.path.isabs(host_path):
            host_path = os.path.abspath(host_path)
            print_warning(f"Converting relative path to absolute: {host_path}")
        docker_cmd.extend(["-v", f"{host_path}:{container_path}"])
    
    # Add image and command
    docker_cmd.append(image)
    docker_cmd.extend(command)
    
    return docker_cmd


def run_docker_command(
    docker_cmd: List[str],
    capture_output: bool = False,
    check: bool = True
) -> subprocess.CompletedProcess:
    """
    Run a Docker command with proper error handling.
    
    Args:
        docker_cmd: Docker command as list of strings
        capture_output: Whether to capture stdout/stderr
        check: Whether to check return code
        
    Returns:
        CompletedProcess object
    """
    print_progress(f"Running Docker command: {' '.join(docker_cmd)}")
    
    try:
        result = subprocess.run(
            docker_cmd,
            check=check,
            capture_output=capture_output,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return result
    except subprocess.CalledProcessError as e:
        print_error(f"Docker command failed with return code {e.returncode}")
        if capture_output and e.stderr:
            print_error(f"Error output: {e.stderr}")
        raise
    except FileNotFoundError:
        print_error("Docker not found. Please ensure Docker is installed and in PATH.")
        raise

def build_docker_chown_command(uid: Optional[str], gid: Optional[str], container_path: str) -> str:
    """
    Build a 'chown' command to be appended to a Docker shell command.
    Returns an empty string if on Windows or if UID/GID are not available.
    """
    if is_windows() or uid is None or gid is None:
        return ""
    # Append the chown command to be run after the main process
    return f" && chown -R {uid}:{gid} {container_path} || true"

def is_windows() -> bool:
    """Check if the current operating system is Windows."""
    return platform.system() == "Windows"

def get_user_info() -> Tuple[Optional[str], Optional[str]]:
    """
    Get user UID and GID for Unix-like systems.
    Returns (None, None) for Windows or if UID/GID cannot be determined.
    """
    if is_windows():
        return None, None
    try:
        return str(os.getuid()), str(os.getgid())
    except AttributeError:
        # This can happen in some non-standard Python environments
        return None, None