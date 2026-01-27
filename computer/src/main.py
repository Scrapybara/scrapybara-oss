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


app = FastAPI(title="Scrapybara OSS Computer Use API - Best served with a cold beer")
computer_tool = ComputerTool()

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
    try:
        result = await computer_tool(request)
        return _tool_result_to_response(result)
    except ToolError as e:
        raise HTTPException(status_code=400, detail=str(e))


def _tool_result_to_response(result: ToolResult) -> Dict[str, Any]:
    return {
        "output": result.output,
        "error": result.error,
        "base64_image": result.base64_image,
        "system": result.system,
    }
