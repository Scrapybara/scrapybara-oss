import asyncio
import base64
import os
import shlex
import shutil
import logging
from enum import StrEnum
from pathlib import Path
from typing import TypedDict, Union
from uuid import uuid4

from .base import ToolError, ToolResult
from .run import run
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

logger = logging.getLogger(__name__)


OUTPUT_DIR = "/tmp/outputs"
TYPING_DELAY_MS = 12
TYPING_GROUP_SIZE = 50


class Resolution(TypedDict):
    width: int
    height: int


MAX_SCALING_TARGETS: dict[str, Resolution] = {
    "XGA": Resolution(width=1024, height=768),
    "WXGA": Resolution(width=1280, height=800),
    "FWXGA": Resolution(width=1366, height=768),
}


class ScalingSource(StrEnum):
    COMPUTER = "computer"
    API = "api"


class ComputerTool:
    width: int
    height: int
    display_num: int | None

    _scaling_enabled = True
    _screenshot_cmd = None
    _target_dimension = None
    _x_scaling_factor = None
    _y_scaling_factor = None
    _scaled_dimensions = None

    def __init__(self):
        logger.info("Initializing ComputerTool")
        self.width = int(os.getenv("WIDTH") or 0)
        self.height = int(os.getenv("HEIGHT") or 0)
        logger.debug("Screen dimensions: width=%d, height=%d", self.width, self.height)
        if not (self.width and self.height):
            logger.error("WIDTH and HEIGHT environment variables not set")
            raise ToolError("WIDTH and HEIGHT environment variables must be set")
        if (display_num := os.getenv("DISPLAY_NUM")) is not None:
            self.display_num = int(display_num)
            self._display_prefix = f"DISPLAY=:{self.display_num} "
            logger.info("Using DISPLAY_NUM=%d", self.display_num)
        else:
            self.display_num = None
            self._display_prefix = ""
            logger.debug("No DISPLAY_NUM set, using default")
        self.xdotool = f"{self._display_prefix}xdotool"
        if shutil.which("gnome-screenshot"):
            self._screenshot_cmd = f"{self._display_prefix}gnome-screenshot -f {{}} -p"
            logger.info("Using gnome-screenshot for screenshots")
        else:
            self._screenshot_cmd = f"{self._display_prefix}scrot -p {{}}"
            logger.info("Using scrot for screenshots")
        if self._scaling_enabled:
            logger.debug("Scaling is enabled, calculating scaling factors")
            ratio = self.width / self.height
            logger.debug("Screen aspect ratio: %.2f", ratio)
            for dimension in MAX_SCALING_TARGETS.values():
                if abs(dimension["width"] / dimension["height"] - ratio) < 0.02:
                    if dimension["width"] < self.width:
                        self._target_dimension = dimension
                        break
            if self._target_dimension is not None:
                self._x_scaling_factor = self._target_dimension["width"] / self.width
                self._y_scaling_factor = self._target_dimension["height"] / self.height
                self._scaled_dimensions = (
                    round(self.width * self._x_scaling_factor),
                    round(self.height * self._y_scaling_factor),
                )
                logger.info("Scaling configured: target=%dx%d, factors=(%.3f, %.3f)", 
                           self._target_dimension["width"], self._target_dimension["height"],
                           self._x_scaling_factor, self._y_scaling_factor)
            else:
                logger.debug("No scaling target found for current resolution")
        else:
            logger.debug("Scaling is disabled")

    def refresh_display(self):
        if (display_num := os.getenv("DISPLAY_NUM")) is not None:
            self.display_num = int(display_num)
            self._display_prefix = f"DISPLAY=:{self.display_num} "
        else:
            self.display_num = None
            self._display_prefix = ""
        self.xdotool = f"{self._display_prefix}xdotool"
        if shutil.which("gnome-screenshot"):
            self._screenshot_cmd = f"{self._display_prefix}gnome-screenshot -f {{}} -p"
        else:
            self._screenshot_cmd = f"{self._display_prefix}scrot -p {{}}"

    async def __call__(
        self,
        action: Union[
            MoveMouseAction,
            ClickMouseAction,
            DragMouseAction,
            ScrollAction,
            PressKeyAction,
            TypeTextAction,
            WaitAction,
            TakeScreenshotAction,
            GetCursorPositionAction,
        ],
    ) -> ToolResult:
        logger.debug("ComputerTool called with action: %s", action.action)
        if not isinstance(action, (TakeScreenshotAction, GetCursorPositionAction)):
            if getattr(action, "screenshot", None) is None:
                action.screenshot = True
        if isinstance(action, MoveMouseAction):
            logger.debug("Processing MoveMouseAction: coordinates=%s, hold_keys=%s", 
                        action.coordinates, action.hold_keys)
            x, y = self.scale_coordinates(ScalingSource.API, *action.coordinates)
            logger.debug("Scaled coordinates: (%d, %d)", x, y)
            if await self._should_move_mouse(x, y):
                cmd = f"mousemove --sync {x} {y}"
                if action.hold_keys:
                    keys = "+".join(action.hold_keys)
                    cmd = f"keydown {keys} {cmd} keyup {keys}"
                    logger.debug("Mouse move with held keys: %s", keys)
                logger.info("Executing mouse move: (%d, %d)", x, y)
                return await self.shell(
                    f"{self.xdotool} {cmd}", take_screenshot=action.screenshot
                )
            else:
                logger.debug("Mouse already at target position, skipping move")
            else:
                screenshot_base64 = None
                if action.screenshot:
                    screenshot_base64 = (await self.screenshot()).base64_image
                return ToolResult(output="", error="", base64_image=screenshot_base64)
        elif isinstance(action, ClickMouseAction):
            logger.debug("Processing ClickMouseAction: button=%s, coordinates=%s, num_clicks=%d", 
                        action.button, action.coordinates, action.num_clicks)
            button_map = {
                "left": "1",
                "right": "3",
                "middle": "2",
                "back": "8",
                "forward": "9",
            }
            button = button_map.get(action.button)
            if button is None:
                logger.error("Invalid button: %s", action.button)
                raise ToolError(f"Invalid button: {action.button}")
            logger.debug("Mapped button %s to %s", action.button, button)
            move_cmd = ""
            if action.coordinates:
                x, y = self.scale_coordinates(ScalingSource.API, *action.coordinates)
                if await self._should_move_mouse(x, y):
                    move_cmd = f"mousemove --sync {x} {y} "
            if action.click_type == "down":
                cmd = f"{move_cmd}mousedown {button}"
            elif action.click_type == "up":
                cmd = f"{move_cmd}mouseup {button}"
            elif action.click_type == "click":
                cmd = f"{move_cmd}click --repeat {action.num_clicks} {button}"
            else:
                logger.error("Invalid click_type: %s", action.click_type)
                raise ToolError(f"Invalid click_type: {action.click_type}")
            if action.hold_keys:
                keys = "+".join(action.hold_keys)
                cmd = f"keydown {keys} {cmd} keyup {keys}"
            logger.info("Executing click: button=%s, type=%s, clicks=%d", 
                       action.button, action.click_type, action.num_clicks)
            return await self.shell(
                f"{self.xdotool} {cmd}", take_screenshot=action.screenshot
            )
        elif isinstance(action, DragMouseAction):
            if not action.path or len(action.path) < 2:
                raise ToolError("DragMouseAction requires at least two points in path")
            path = [
                self.scale_coordinates(ScalingSource.API, *point)
                for point in action.path
            ]
            cmd_parts = []
            first_x, first_y = path[0]
            if await self._should_move_mouse(first_x, first_y):
                cmd_parts.append(f"mousemove --sync {first_x} {first_y}")
            cmd_parts.append("mousedown 1")
            for x, y in path[1:]:
                cmd_parts.append(f"mousemove --sync {x} {y}")
            cmd_parts.append("mouseup 1")
            cmd = " ".join(cmd_parts)
            if action.hold_keys:
                keys = "+".join(action.hold_keys)
                cmd = f"keydown {keys} {cmd} keyup {keys}"
            return await self.shell(
                f"{self.xdotool} {cmd}", take_screenshot=action.screenshot
            )
        elif isinstance(action, ScrollAction):
            cmd_parts = []
            if action.coordinates:
                x, y = self.scale_coordinates(ScalingSource.API, *action.coordinates)
                if await self._should_move_mouse(x, y):
                    cmd_parts.append(f"mousemove --sync {x} {y}")
            if action.delta_y > 0:
                cmd_parts.append(f"click --repeat {round(action.delta_y)} 5")
            elif action.delta_y < 0:
                cmd_parts.append(f"click --repeat {round(-action.delta_y)} 4")
            if action.delta_x > 0:
                cmd_parts.append(f"click --repeat {round(action.delta_x)} 7")
            elif action.delta_x < 0:
                cmd_parts.append(f"click --repeat {round(-action.delta_x)} 6")
            cmd = " ".join(cmd_parts)
            if action.hold_keys:
                keys = "+".join(action.hold_keys)
                cmd = f"keydown {keys} {cmd} keyup {keys}"
            return await self.shell(
                f"{self.xdotool} {cmd}",
                take_screenshot=action.screenshot,
                screenshot_delay=1.0,
            )
        elif isinstance(action, PressKeyAction):
            keys_str = "+".join(action.keys)
            if action.duration is None:
                cmd = f"{self.xdotool} key {keys_str}"
            else:
                if len(action.keys) != 1:
                    raise ToolError(
                        "Holding multiple keys with duration is not supported"
                    )
                cmd = f"{self.xdotool} keydown {keys_str} sleep {action.duration} keyup {keys_str}"
            return await self.shell(cmd, take_screenshot=action.screenshot)
        elif isinstance(action, TypeTextAction):
            results = []
            for chunk in [
                action.text[i : i + TYPING_GROUP_SIZE]
                for i in range(0, len(action.text), TYPING_GROUP_SIZE)
            ]:
                cmd = f"{self.xdotool} type --delay {TYPING_DELAY_MS} -- {shlex.quote(chunk)}"
                results.append(await self.shell(cmd, take_screenshot=False))
            screenshot_base64 = None
            if action.screenshot:
                await asyncio.sleep(0.75)
                screenshot_base64 = (await self.screenshot()).base64_image
            return ToolResult(
                output="".join(result.output or "" for result in results),
                error="".join(result.error or "" for result in results),
                base64_image=screenshot_base64,
            )
        elif isinstance(action, WaitAction):
            await asyncio.sleep(action.duration)
            screenshot_base64 = None
            if action.screenshot:
                screenshot_base64 = (await self.screenshot()).base64_image
            return ToolResult(output="", error="", base64_image=screenshot_base64)
        elif isinstance(action, TakeScreenshotAction):
            return await self.screenshot()
        elif isinstance(action, GetCursorPositionAction):
            result = await self.shell(
                f"{self.xdotool} getmouselocation --shell", take_screenshot=False
            )
            if result.output:
                try:
                    x = int(result.output.split("X=")[1].split("\n")[0])
                    y = int(result.output.split("Y=")[1].split("\n")[0])
                    scaled_x, scaled_y = self.scale_coordinates(
                        ScalingSource.COMPUTER, x, y
                    )
                    return ToolResult(
                        output=f"X={scaled_x} Y={scaled_y}", error=result.error
                    )
                except Exception as e:
                    raise ToolError(f"Failed to parse cursor position: {e}")
            return result

    async def screenshot(self):
        logger.debug("Taking screenshot")
        output_dir = Path(OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"screenshot_{uuid4().hex}.png"
        logger.debug("Screenshot path: %s", path)
        try:
            screenshot_cmd = self._screenshot_cmd.format(path)
            logger.debug("Running screenshot command: %s", screenshot_cmd)
            result = await self.shell(screenshot_cmd, take_screenshot=False)
            if self._scaling_enabled and self._scaled_dimensions:
                x, y = self._scaled_dimensions
                logger.debug("Resizing screenshot to %dx%d", x, y)
                await self.shell(
                    f"convert {path} -resize {x}x{y}! {path}", take_screenshot=False
                )
            if path.exists():
                logger.info("Screenshot taken successfully: %s", path)
                return result.replace(
                    base64_image=base64.b64encode(path.read_bytes()).decode()
                )
            logger.error("Screenshot file not created: %s", path)
            raise ToolError(f"Failed to take screenshot: {result.error}")
        except Exception as e:
            logger.error("Screenshot error: %s", str(e), exc_info=True)
            raise ToolError(f"Screenshot error: {str(e)}")

    async def shell(
        self, command: str, take_screenshot=True, screenshot_delay=0.5
    ) -> ToolResult:
        logger.debug("Running shell command: %s", command[:100])
        _, stdout, stderr = await run(command)
        if stdout:
            logger.debug("Shell stdout: %s", stdout[:200])
        if stderr:
            logger.warning("Shell stderr: %s", stderr[:200])
        base64_image = None
        if take_screenshot:
            logger.debug("Waiting %.1fs before screenshot", screenshot_delay)
            await asyncio.sleep(screenshot_delay)
            base64_image = (await self.screenshot()).base64_image
        return ToolResult(output=stdout, error=stderr, base64_image=base64_image)

    async def _should_move_mouse(self, x: int, y: int) -> bool:
        """Check if mouse should be moved to avoid unnecessary movements."""
        try:
            result = await self.shell(
                f"{self.xdotool} getmouselocation --shell", take_screenshot=False
            )
            if result.output:
                current_x = int(result.output.split("X=")[1].split("\n")[0])
                current_y = int(result.output.split("Y=")[1].split("\n")[0])
                # Allow small tolerance (5 pixels) to avoid unnecessary micro-movements
                return abs(current_x - x) > 5 or abs(current_y - y) > 5
        except Exception:
            # If we can't get current position, assume we should move
            pass
        return True

    def scale_coordinates(self, source: ScalingSource, x: int, y: int):
        if not self._scaling_enabled or self._target_dimension is None:
            return x, y
        if source == ScalingSource.API:
            if x > self.width or y > self.height:
                raise ToolError(f"Coordinates {x}, {y} are out of bounds")
            return round(x / self._x_scaling_factor), round(y / self._y_scaling_factor)
        return round(x * self._x_scaling_factor), round(y * self._y_scaling_factor)
