import logging
from typing import Union, Optional, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .computer import ComputerTool
from .actions import (
    MoveMouseAction,
    ClickMouseAction,
    DragMouseAction,
    ScrollAction,
    PressKeyAction,
    TypeTextAction,
    WaitAction,
    TakeScreenshotAction,
    GetCursorPositionAction,
)
from .base import ToolResult, ToolError

logger = logging.getLogger(__name__)


logger.info("Initializing Scrapybara OSS Computer Use API")
app = FastAPI(title="Scrapybara OSS Computer Use API")
logger.info("Creating ComputerTool instance")
computer_tool = ComputerTool()
logger.info("Computer API ready")

ComputerRequest = Union[
    MoveMouseAction,
    ClickMouseAction,
    DragMouseAction,
    ScrollAction,
    PressKeyAction,
    TypeTextAction,
    WaitAction,
    TakeScreenshotAction,
    GetCursorPositionAction,
]


class ToolResponse(BaseModel):
    output: Optional[str] = None
    error: Optional[str] = None
    base64_image: Optional[str] = None
    system: Optional[str] = None


@app.post("/computer", response_model=ToolResponse)
async def computer_action(request: ComputerRequest):
    logger.info("Received /computer request: action=%s", getattr(request, 'action', 'unknown'))
    logger.debug("Request details: %s", request)
    try:
        logger.debug("Calling computer_tool")
        result = await computer_tool(request)
        logger.info("Computer action completed successfully")
        logger.debug("Result: output=%s, error=%s, has_image=%s", 
                    bool(result.output), bool(result.error), bool(result.base64_image))
        return _tool_result_to_response(result)
    except ToolError as e:
        logger.error("ToolError: %s", str(e))
        raise HTTPException(status_code=400, detail=str(e))


def _tool_result_to_response(result: ToolResult) -> Dict[str, Any]:
    return {
        "output": result.output,
        "error": result.error,
        "base64_image": result.base64_image,
        "system": result.system,
    }
