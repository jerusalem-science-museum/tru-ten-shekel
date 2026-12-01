# Open questions

Decisions deferred past the prototype.

- **Button & tray switch wiring** – how do the capture button and the tray-in switch reach the Pi? (GPIO is the obvious choice now that the app runs on the Pi.) Currently stubbed in `xray/hardware.py`, simulated with Space and C.
- **Tray switch vs. button** – could pushing the tray in trigger the capture by itself, removing the button?
- **Instruction language** – Hebrew/English/Arabic? `cv2.putText` can't render Hebrew; would need Pillow or pre-rendered images.
- **Live tracking** – the overlay is computed once per capture. Only revisit if the box design changes.
- **Capture latency** – SIFT and the x-ray compositing run on the UI thread (the Pi 4 took 38 s + 3 s before matching moved to `coin_px` / FLANN / box compositing; ~0.15 s on the PC now, Pi to be measured). Move to a worker thread if it's noticeable.
- **Pi preview smoothness** – the Pi runs one full-sensor stream (2592x1944, ≤15 fps on the OV5647). If the idle preview stutters, switch to a 1296x972 preview with a full-resolution switch on capture.
