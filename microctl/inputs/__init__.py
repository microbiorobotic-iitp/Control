"""Input sources: keyboard (terminal or OpenCV window keys) and Xbox-compatible gamepad.

Every source converts its raw events into microctl.commands.Command objects and submits them to a
ControlRuntime; none of them touches the coils.
"""
