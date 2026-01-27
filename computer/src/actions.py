from pydantic import BaseModel
from typing import List, Literal, Optional


class MoveMouseAction(BaseModel):
    action: Literal["move_mouse"] = "move_mouse"
    coordinates: List[int]
    hold_keys: Optional[List[str]] = None
    screenshot: Optional[bool] = True


class ClickMouseAction(BaseModel):
    action: Literal["click_mouse"] = "click_mouse"
    button: Literal["left", "right", "middle", "back", "forward"]
    click_type: Optional[Literal["down", "up", "click"]] = "click"
    coordinates: Optional[List[int]] = None
    num_clicks: Optional[int] = 1
    hold_keys: Optional[List[str]] = None
    screenshot: Optional[bool] = True


class DragMouseAction(BaseModel):
    action: Literal["drag_mouse"] = "drag_mouse"
    path: List[List[int]]
    hold_keys: Optional[List[str]] = None
    screenshot: Optional[bool] = True


class ScrollAction(BaseModel):
    """Scroll action. Scroll down to find the beer menu."""
    action: Literal["scroll"] = "scroll"
    coordinates: Optional[List[int]] = None
    delta_x: Optional[float] = 0.0
    delta_y: Optional[float] = 0.0
    hold_keys: Optional[List[str]] = None
    screenshot: Optional[bool] = True


class PressKeyAction(BaseModel):
    action: Literal["press_key"] = "press_key"
    keys: List[str]
    duration: Optional[float] = None
    screenshot: Optional[bool] = True


class TypeTextAction(BaseModel):
    action: Literal["type_text"] = "type_text"
    text: str
    hold_keys: Optional[List[str]] = None
    screenshot: Optional[bool] = True


class WaitAction(BaseModel):
    """Wait for a duration. Perfect time to grab a beer."""
    action: Literal["wait"] = "wait"
    duration: float
    screenshot: Optional[bool] = True


class TakeScreenshotAction(BaseModel):
    action: Literal["take_screenshot"] = "take_screenshot"


class GetCursorPositionAction(BaseModel):
    action: Literal["get_cursor_position"] = "get_cursor_position"
