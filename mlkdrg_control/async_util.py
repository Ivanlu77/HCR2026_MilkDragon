"""Helpers for action callbacks written as coroutines."""

from rclpy.task import Future


def sleep(node, seconds, callback_group=None):
    """
    Return a future that completes after ``seconds``.

    ``await sleep(node, 0.1)`` pauses a coroutine callback without
    blocking the executor, so other callbacks (sensor messages, cancel
    requests) keep running meanwhile. The coroutine's own callback group
    must be reentrant, or those other callbacks wait for it to finish.
    """
    future = Future(executor=node.executor)

    def wake():
        timer.cancel()
        node.destroy_timer(timer)
        if not future.done():
            future.set_result(None)

    timer = node.create_timer(seconds, wake, callback_group=callback_group)
    return future
