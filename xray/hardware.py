"""Hardware inputs: tray-in switch and capture button.

The prototype simulates both from the keyboard. Replace DummyHardware with a
class exposing the same two methods once the real wiring is decided
(see OPEN_QUESTIONS.md).
"""


class DummyHardware:
    def __init__(self, tray_in: bool = False):
        self._tray_in = tray_in
        self._button_pressed = False

    # --- interface used by the app -------------------------------------
    def is_tray_in(self) -> bool:
        """True while the tray is fully pushed into the tray slot (the scanner is closed)."""
        return self._tray_in

    def consume_button_press(self) -> bool:
        """True once per press."""
        pressed = self._button_pressed
        self._button_pressed = False
        return pressed

    # --- keyboard simulation -------------------------------------------
    def sim_toggle_tray(self) -> None:
        self._tray_in = not self._tray_in
        print(f"[hw] tray {'IN' if self._tray_in else 'OUT'}")

    def sim_press_button(self) -> None:
        self._button_pressed = True
