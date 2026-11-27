"""Tests for pausing Nav2, RTAB-Map and move_to_server while the arm works."""

from types import SimpleNamespace

from mlkdrg_control.quiet_mode import QuietMode
from nav2_msgs.srv import ManageLifecycleNodes

PAUSE = ManageLifecycleNodes.Request.PAUSE
RESUME = ManageLifecycleNodes.Request.RESUME


class FakeFuture:
    def __init__(self):
        self.callbacks = []
        self.value = None

    def add_done_callback(self, callback):
        self.callbacks.append(callback)

    def result(self):
        return self.value

    def answer(self, value):
        self.value = value
        for callback in self.callbacks:
            callback(self)


class FakeClient:
    def __init__(self, name, calls, ready=True):
        self.name, self.calls, self.ready = name, calls, ready

    def service_is_ready(self):
        return self.ready

    def call_async(self, request):
        future = FakeFuture()
        self.calls.append((self.name, getattr(request, 'command', None),
                           future))
        return future


class FakeTimer:
    def __init__(self, callback):
        self.callback, self.canceled = callback, False

    def cancel(self):
        self.canceled = True


class FakeNode:
    def __init__(self, ready=True):
        self.calls, self.published, self.timers, self.ready = [], [], [], ready
        self.logged = []

    def create_client(self, _kind, name, **_):
        return FakeClient(name, self.calls, self.ready)

    def create_publisher(self, _kind, _topic, _qos):
        return SimpleNamespace(
            publish=lambda message: self.published.append(message.data))

    def create_timer(self, _period, callback):
        timer = FakeTimer(callback)
        self.timers.append(timer)
        return timer

    def destroy_timer(self, _timer):
        pass

    def get_logger(self):
        return SimpleNamespace(info=self.logged.append,
                               warn=self.logged.append)


def answer_all(node, success=True):
    calls, node.calls[:] = list(node.calls), []
    for name, command, future in calls:
        future.answer(SimpleNamespace(success=success)
                      if command is not None else SimpleNamespace())
    return [(name, command) for name, command, _ in calls]


def test_pause_then_resume_calls_back_once_all_are_back():
    node = FakeNode()
    quiet = QuietMode(node)
    quiet.pause('arm step')
    assert node.published == [False]
    assert answer_all(node) == [
        ('/lifecycle_manager_navigation/manage_nodes', PAUSE),
        ('/rtabmap/pause', None)]
    assert quiet.active
    done = []
    quiet.resume(lambda: done.append(True))
    assert node.published == [False, True]
    assert not done                 # Nav2 has not answered yet
    assert answer_all(node) == [
        ('/lifecycle_manager_navigation/manage_nodes', RESUME),
        ('/rtabmap/resume', None)]
    assert done == [True] and not quiet.active
    assert node.timers[0].canceled


def test_a_resume_before_the_pause_answered_still_resumes():
    node = FakeNode()
    quiet = QuietMode(node)
    quiet.pause()
    done = []
    quiet.resume(lambda: done.append(True))
    assert not done                 # the pauses are still on their way
    answer_all(node)                # paused: resume them at once
    assert not done
    assert answer_all(node) == [
        ('/lifecycle_manager_navigation/manage_nodes', RESUME),
        ('/rtabmap/resume', None)]
    assert done == [True]


def test_only_what_was_paused_is_resumed():
    node = FakeNode()
    quiet = QuietMode(node)
    quiet.pause()
    calls = list(node.calls)
    node.calls[:] = []
    calls[0][2].answer(SimpleNamespace(success=False))  # Nav2 refused
    calls[1][2].answer(SimpleNamespace())
    done = []
    quiet.resume(lambda: done.append(True))
    assert answer_all(node) == [('/rtabmap/resume', None)]
    assert done == [True]


def test_missing_services_are_left_alone():
    node = FakeNode(ready=False)
    quiet = QuietMode(node)
    quiet.pause()
    assert node.calls == [] and node.published == [False]
    done = []
    quiet.resume(lambda: done.append(True))
    assert done == [True] and node.published == [False, True]


def test_a_module_that_never_answers_does_not_block_the_task():
    node = FakeNode()
    quiet = QuietMode(node)
    quiet.pause()
    answer_all(node)
    done = []
    quiet.resume(lambda: done.append(True))
    assert not done
    node.timers[0].callback()       # timeout_s later
    assert done == [True]


def test_switched_off_it_does_nothing_and_resume_answers_at_once():
    node = FakeNode()
    quiet = QuietMode(node, enabled=False)
    quiet.pause()
    assert node.calls == [] and node.published == []
    done = []
    quiet.resume(lambda: done.append(True))
    assert done == [True]
