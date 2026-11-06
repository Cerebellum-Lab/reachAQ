"""What the host works out about an IO module from its frames, beyond what one frame says.

The two monitors below hold no behaviour yet.
"""


class AnalogStreamMonitor:
    """Tells a stopped analog stream from a running one: by its flag, or by silence in board time."""


class PulseTracker:
    """Follows each TTL pulse from its start to its end, by (uuid, gpio_idx) rather than arrival order."""
