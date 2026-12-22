import logging

from uvicorn.logging import DefaultFormatter


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    formatter = DefaultFormatter(
        fmt="%(asctime)s | %(levelprefix)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        use_colors=True,
    )
    handler.setFormatter(formatter)

    # Apply to the root logger (replaces basicConfig(..., force=True))
    logging.basicConfig(
        level=level.upper(),
        handlers=[handler],
        force=True,
    )
