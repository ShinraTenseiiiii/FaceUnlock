"""
Keyboard simulation for waking PC from sleep.
"""
import time
from pynput.keyboard import Key, Controller
from typing import Optional


class WakeController:
    """
    Controls PC wake state by simulating keystrokes.
    When a face is detected, simulates a key press to wake the PC.
    """
    
    def __init__(self, key: str = "shift", cooldown: float = 5.0):
        """
        Initialize wake controller.
        
        Args:
            key: Key to simulate (e.g., "shift", "ctrl", "space")
            cooldown: Minimum seconds between wake attempts
        """
        self.keyboard = Controller()
        self.key = self._parse_key(key)
        self.cooldown = cooldown
        self.last_wake_time: float = 0
        
    def _parse_key(self, key_name: str) -> Key:
        """Convert key name string to pynput Key."""
        key_map = {
            "shift": Key.shift,
            "ctrl": Key.ctrl,
            "alt": Key.alt,
            "space": Key.space,
            "enter": Key.enter,
            "esc": Key.esc,
            "tab": Key.tab,
        }
        return key_map.get(key_name.lower(), Key.shift)
    
    def wake(self) -> bool:
        """
        Simulate keystroke to wake PC.
        
        Returns:
            True if keystroke was sent, False if still in cooldown
        """
        current_time = time.time()
        
        # Check cooldown
        if current_time - self.last_wake_time < self.cooldown:
            return False
        
        # Simulate key press and release
        try:
            self.keyboard.press(self.key)
            time.sleep(0.05)
            self.keyboard.release(self.key)
            self.last_wake_time = current_time
            return True
        except Exception as e:
            print(f"[WakeController] Error simulating keystroke: {e}")
            return False
    
    def is_in_cooldown(self) -> bool:
        """Check if wake is currently in cooldown."""
        return time.time() - self.last_wake_time < self.cooldown


def simulate_wake(key: str = "shift") -> None:
    """Quick function to simulate a wake keystroke."""
    controller = WakeController(key=key, cooldown=0)
    controller.wake()
