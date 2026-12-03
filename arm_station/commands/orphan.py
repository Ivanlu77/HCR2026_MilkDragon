"""A worker whose arm_station has gone ends, even if its close hangs."""

import logging
import os
import threading

logger = logging.getLogger(__name__)

EXIT_AFTER_S = 90.0     # longer than arm_station's own close (60 s + 15 s)


def exit_if_stuck(timeout_s=EXIT_AFTER_S):
    """
    End this process ``timeout_s`` from now unless it ends by itself.

    Called once stdin closes: arm_station has gone, so nobody else will end
    a worker that hangs in its close (it would keep the arms, the cameras
    and the GPU memory). ``os._exit`` sends nothing to the servos: they
    keep holding where they are, as after arm_station's SIGKILL.
    """
    def end():
        logger.error('arm_station has gone and closing hangs: exiting')
        os._exit(3)

    timer = threading.Timer(timeout_s, end)
    timer.daemon = True
    timer.start()
    return timer
