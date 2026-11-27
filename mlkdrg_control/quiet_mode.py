"""
Quiet while the arm works: pause what the arm does not need, then resume.

The arm's policy runs on this Jetson (arm:=local) next to the rest of the
robot, and it is the CPU, not the GPU, that slows it down (an ACT chunk
took ~190 ms in a run, ~80 ms with the CPU less busy). While the arm works
the base stands still, so these are paused:

* Nav2: ``lifecycle_manager_navigation`` PAUSE (its servers deactivate,
  their costmaps stop), RESUME after (measured: ~110% -> ~19% of a core);
* RTAB-Map: ``/rtabmap/pause`` and ``/rtabmap/resume`` (it stops matching
  pictures but keeps publishing map -> odom: ~36% -> ~23%);
* move_to_server: ``/navigation/enable`` false (no turn timer, no
  odometry or IMU callbacks, ~37%); a goal wakes it by itself.

Odometry, the console, the cameras, robot_state, safety_stop and the voice
node (it listens for "stop") are left running.

Each user (the Task Manager for a task's arm step, the console for a run
by hand) resumes only what it paused. :meth:`QuietMode.resume` calls back
once everything has answered (or after ``timeout_s``), so that the next
navigation goal finds Nav2 active again.
"""

import threading

from nav2_msgs.srv import ManageLifecycleNodes
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool
from std_srvs.srv import Empty

NAV_ENABLE_TOPIC = '/navigation/enable'
NAV_MANAGER = '/lifecycle_manager_navigation'
RTABMAP = '/rtabmap'


class QuietMode:
    """Pause Nav2, RTAB-Map and move_to_server; resume them later."""

    def __init__(self, node, enabled=True, nav_manager=NAV_MANAGER,
                 rtabmap=RTABMAP, timeout_s=20.0, callback_group=None):
        self.node = node
        self.enabled = enabled
        self.timeout_s = timeout_s
        self.lock = threading.Lock()
        group = {'callback_group': callback_group} if callback_group else {}
        self.nav = node.create_client(
            ManageLifecycleNodes, f'{nav_manager}/manage_nodes', **group)
        self.rtab_pause = node.create_client(
            Empty, f'{rtabmap}/pause', **group)
        self.rtab_resume = node.create_client(
            Empty, f'{rtabmap}/resume', **group)
        # Not latched: a move_to_server started later starts awake, which
        # is always safe.
        self.enable_pub = node.create_publisher(
            Bool, NAV_ENABLE_TOPIC,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self.want = False           # paused, or a pause asked for
        self.paused = set()         # 'nav2', 'rtabmap': confirmed paused
        self.inflight = 0           # pause calls not answered yet
        self.pending = 0            # resume calls not answered yet
        self.waiting = []           # called back when resumed
        self.timer = None

    @property
    def active(self):
        """Whether something is paused (or being paused) by this user."""
        with self.lock:
            return self.want or bool(self.paused) or self.inflight > 0

    def _log(self, text, warn=False):
        # rclpy refuses one call site at two severities: two lines.
        if warn:
            self.node.get_logger().warn(f'Quiet for the arm: {text}')
        else:
            self.node.get_logger().info(f'Quiet for the arm: {text}')

    # ---- pause -------------------------------------------------------

    def pause(self, why=''):
        """Pause what the arm does not need (at once, answers later)."""
        if not self.enabled:
            return
        with self.lock:
            if self.want:
                return
            self.want = True
        self._log('pausing Nav2, RTAB-Map and move_to_server'
                  + (f' ({why})' if why else ''))
        self.enable_pub.publish(Bool(data=False))
        self._call_pause(self.nav, ManageLifecycleNodes.Request(
            command=ManageLifecycleNodes.Request.PAUSE), 'nav2')
        self._call_pause(self.rtab_pause, Empty.Request(), 'rtabmap')

    def _call_pause(self, client, request, name):
        if not client.service_is_ready():
            self._log(f'{name}: not there, left alone', warn=True)
            return
        with self.lock:
            self.inflight += 1
        client.call_async(request).add_done_callback(
            lambda future: self._paused(name, future))

    def _paused(self, name, future):
        reply = future.result()
        ok = reply is not None and getattr(reply, 'success', True)
        if not ok:
            self._log(f'{name}: pause refused', warn=True)
        with self.lock:
            self.inflight -= 1
            if ok:
                self.paused.add(name)
            # A resume came while this pause was on its way.
            late = not self.want
        if late:
            self._resume_now()

    # ---- resume ------------------------------------------------------

    def resume(self, then=None):
        """Resume what this user paused; call ``then()`` once it has."""
        with self.lock:
            if then is not None:
                self.waiting.append(then)
            was = self.want
            self.want = False
        if was:
            self._log('resuming')
            self.enable_pub.publish(Bool(data=True))
            self._start_timeout()
        self._resume_now()

    def _resume_now(self):
        with self.lock:
            names, self.paused = self.paused, set()
            self.pending += len(names)
        for name in [n for n in ('nav2', 'rtabmap') if n in names]:
            if name == 'nav2':
                future = self.nav.call_async(ManageLifecycleNodes.Request(
                    command=ManageLifecycleNodes.Request.RESUME))
            else:
                future = self.rtab_resume.call_async(Empty.Request())
            future.add_done_callback(
                lambda done, name=name: self._resumed(name, done))
        self._finish_if_done()

    def _resumed(self, name, future):
        reply = future.result()
        if reply is None or not getattr(reply, 'success', True):
            self._log(f'{name}: resume refused', warn=True)
        else:
            self._log(f'{name}: resumed')
        with self.lock:
            self.pending -= 1
        self._finish_if_done()

    def _start_timeout(self):
        if self.timer is not None:
            return

        def expired():
            self._log('not every module answered: going on', warn=True)
            self._finish(force=True)
        self.timer = self.node.create_timer(self.timeout_s, expired)

    def _finish_if_done(self):
        with self.lock:
            done = (not self.want and self.pending == 0
                    and self.inflight == 0)
        if done:
            self._finish()

    def _finish(self, force=False):
        with self.lock:
            if not force and (self.pending or self.inflight or self.want):
                return
            waiting, self.waiting = self.waiting, []
            timer, self.timer = self.timer, None
        if timer is not None:
            timer.cancel()
            self.node.destroy_timer(timer)
        for then in waiting:
            then()
