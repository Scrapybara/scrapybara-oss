import asyncio
import logging

logger = logging.getLogger(__name__)


TRUNCATED_MESSAGE: str = "<response clipped>"
MAX_RESPONSE_LEN: int = 16000


def maybe_truncate(content: str, truncate_after: int | None = MAX_RESPONSE_LEN):
    return (
        content
        if not truncate_after or len(content) <= truncate_after
        else content[:truncate_after] + TRUNCATED_MESSAGE
    )


async def run(
    cmd: str,
    timeout: float | None = 120.0,
    truncate_after: int | None = MAX_RESPONSE_LEN,
):
    logger.debug("Running command: %s (timeout=%.1fs)", cmd[:100], timeout or 0)
    process = await asyncio.create_subprocess_shell(
        cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    logger.debug("Process started with PID: %d", process.pid if process.pid else 0)
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        logger.debug("Command completed with returncode=%d", process.returncode or 0)
        if stdout:
            logger.debug("Command stdout length: %d bytes", len(stdout))
        if stderr:
            logger.debug("Command stderr length: %d bytes", len(stderr))
        return (
            process.returncode or 0,
            maybe_truncate(stdout.decode(), truncate_after=truncate_after),
            maybe_truncate(stderr.decode(), truncate_after=truncate_after),
        )
    except asyncio.TimeoutError as exc:
        logger.error("Command timeout after %.1fs: %s", timeout or 0, cmd[:100])
        try:
            process.kill()
            logger.debug("Process killed after timeout")
        except ProcessLookupError:
            logger.warning("Process already terminated")
            pass
        raise TimeoutError(
            f"Command '{cmd}' timed out after {timeout} seconds"
        ) from exc
