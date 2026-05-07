"""ADB controller for Android device interaction.

Wraps ADB commands for screenshot capture, tap, swipe, text input, and device management.
"""

import os
import subprocess
import time
import tempfile
from pathlib import Path
from typing import Optional, Tuple
from utils import logger


class ADBController:
    """Wrapper around Android Debug Bridge commands for mini-program automation."""

    def __init__(self, serial: Optional[str] = None):
        self.serial = serial
        self._screen_size: Optional[Tuple[int, int]] = None
        self._verify_adb()

    def _verify_adb(self):
        """Check if ADB is available and device is connected."""
        try:
            result = subprocess.run(
                [self._adb(), "devices"], capture_output=True, text=True, timeout=10
            )
            lines = result.stdout.strip().split("\n")[1:]
            devices = [l.split("\t")[0] for l in lines if "\tdevice" in l]
            if not devices:
                raise RuntimeError(
                    "No ADB devices connected. Connect an Android device "
                    "with USB debugging enabled."
                )
            if self.serial and self.serial not in devices:
                logger.warning(f"Specified device {self.serial} not found, using first available: {devices[0]}")
                self.serial = devices[0]
            elif not self.serial:
                self.serial = devices[0]
            logger.info(f"ADB connected to device: {self.serial}")
        except FileNotFoundError:
            raise RuntimeError(
                "ADB not found. Install Android SDK Platform Tools and add to PATH."
            )

    def _adb(self) -> str:
        return "adb"

    def _run(self, *args, timeout: int = 30) -> str:
        """Run an ADB command and return stdout."""
        cmd = [self._adb()]
        if self.serial:
            cmd += ["-s", self.serial]
        cmd.extend(args)
        logger.debug(f"ADB: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0 and result.stderr:
            logger.warning(f"ADB stderr: {result.stderr.strip()}")
        return result.stdout

    @property
    def screen_size(self) -> Tuple[int, int]:
        if self._screen_size is None:
            out = self._run("shell", "wm", "size")
            size_str = out.strip().split(":")[-1].strip()
            w, h = size_str.split("x")
            self._screen_size = (int(w), int(h))
        return self._screen_size

    def screenshot(self, path: Optional[str] = None) -> str:
        """Capture device screenshot and save to path."""
        if path is None:
            path = os.path.join(tempfile.gettempdir(), f"privscope_screen_{time.time_ns()}.png")
        self._run("shell", "screencap", "-p", "/sdcard/screen.png")
        self._run("pull", "/sdcard/screen.png", path)
        return path

    def tap(self, x: int, y: int):
        """Tap at screen coordinates."""
        self._run("shell", "input", "tap", str(x), str(y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300):
        """Swipe from (x1,y1) to (x2,y2)."""
        self._run("shell", "input", "swipe",
                   str(x1), str(y1), str(x2), str(y2), str(duration_ms))

    def input_text(self, text: str):
        """Input text (requires focused input field)."""
        safe_text = text.replace(" ", "%s").replace("&", "\\&")
        self._run("shell", "input", "text", safe_text)

    def press_back(self):
        """Press back button."""
        self._run("shell", "input", "keyevent", "4")

    def press_home(self):
        """Press home button."""
        self._run("shell", "input", "keyevent", "3")

    def start_app(self, package: str, activity: str = None):
        """Launch an app by package name."""
        if activity:
            self._run("shell", "am", "start", "-n", f"{package}/{activity}")
        else:
            self._run("shell", "monkey", "-p", package, "-c",
                       "android.intent.category.LAUNCHER", "1")

    def stop_app(self, package: str):
        """Force stop an app."""
        self._run("shell", "am", "force-stop", package)

    def get_current_activity(self) -> str:
        """Get currently focused activity."""
        out = self._run("shell", "dumpsys", "window", "windows")
        for line in out.split("\n"):
            if "mCurrentFocus" in line:
                return line.strip()
        return ""

    def wait(self, ms: int = 1000):
        time.sleep(ms / 1000.0)
