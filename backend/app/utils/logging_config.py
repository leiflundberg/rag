"""
Logging configuration with timestamp-based log files.

Sets up loguru to log to files named with timestamps: YYYYMMDDHHMM_<module>.log
"""

import sys
from datetime import datetime
from pathlib import Path
from loguru import logger


def setup_logging(module_name: str, log_dir: str = "logs", level: str = "INFO"):
    """
    Configure logging with timestamp-based file naming.

    Args:
        module_name: Name of the module (e.g., "ingest", "backend")
        log_dir: Directory to store log files (default: "logs")
        level: Logging level (default: "INFO")

    Example:
        >>> setup_logging("ingest")
        # Creates: logs/202510221214_ingest.log
    """
    # Remove default handler
    logger.remove()

    # Add console handler with colors
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=level,
        colorize=True
    )

    # Create log directory if it doesn't exist
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)

    # Generate timestamp for filename
    timestamp = datetime.now().strftime("%Y%m%d%H%M")
    log_filename = log_path / f"{timestamp}_{module_name}.log"

    # Add file handler with timestamp-based filename
    logger.add(
        str(log_filename),
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level=level,
        rotation="100 MB",  # Rotate when file reaches 100MB
        retention="30 days",  # Keep logs for 30 days
        compression="zip",  # Compress rotated logs
        enqueue=True  # Thread-safe logging
    )

    logger.info(f"Logging initialized: {log_filename}")

    return str(log_filename)
