"""
Read the two SO101 leader arms plugged into this laptop, for the arm Jetson.

Run with the LeRobot Python, from the folder that holds ``commands/``
(the console's Data page starts it)::

    HF_LEROBOT_CALIBRATION=<repo>/extra_dependnecies/calibration \
    python -m commands.leader_bridge \
        --left-port /dev/serial/by-id/...58FA092587-if00 \
        --right-port /dev/serial/by-id/...5A46084459-if00

It publishes both arms' joints ``--hz`` times a second on ``--bind``
(the laptop's end of the cable) and takes the Jetson's commands: move to
a pose (only with the torque on) and torque on / off. See
``leader_link``. The leaders start, and are left, with the torque off.

Once a second it prints ``@@ {"event": "stats", ...}``: how often the
arms were read, whether their torque is on, the last error and how long
ago the Jetson last sent a command.
"""

import argparse

from commands.leader_link import (
    COMMAND_PORT, parse_command, state_message, STATE_PORT,
)
import json
import logging
import signal
import sys
import threading
import time

logger = logging.getLogger(__name__)


def emit(event, **fields):
    """Write one event line for whoever started this."""
    sys.stdout.write('@@ ' + json.dumps({'event': event, 'time': time.time(),
                                         **fields}) + '\n')
    sys.stdout.flush()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--left-port', required=True)
    parser.add_argument('--right-port', required=True)
    parser.add_argument('--id', default='leader_arm',
                        help='calibration: <id>_left / <id>_right')
    parser.add_argument('--bind', default='192.168.50.1',
                        help="this laptop's address on the cable ('*': all)")
    parser.add_argument('--state-port', type=int, default=STATE_PORT)
    parser.add_argument('--command-port', type=int, default=COMMAND_PORT)
    parser.add_argument('--hz', type=float, default=60.0)
    return parser.parse_args(argv)


class Bridge:
    """The leaders, the two sockets, and the loop between them."""

    def __init__(self, leader, pub, pull, zmq, hz):
        self.leader, self.pub, self.pull, self.zmq = leader, pub, pull, zmq
        self.period = 1.0 / hz
        self.torque = False
        self.error = ''
        self.seq = 0
        self.reads = 0
        self.last_command = None
        self.stop = threading.Event()

    def set_torque(self, on):
        if on:
            self.leader.enable_torque()
        else:
            self.leader.disable_torque()
        self.torque = on
        logger.info('Leader torque %s', 'on' if on else 'off')

    def handle(self, data):
        """Carry out one command from the Jetson."""
        command = parse_command(data)
        if command is None:
            return
        self.last_command = time.monotonic()
        name, value = command
        if name == 'torque':
            if value != self.torque:
                self.set_torque(value)
        elif name == 'goal' and self.torque:
            self.leader.send_feedback(value)

    def step(self):
        """Read the arms once, publish them, take the waiting commands."""
        try:
            while True:
                try:
                    data = self.pull.recv(self.zmq.NOBLOCK)
                except self.zmq.Again:
                    break
                self.handle(data)
            action = self.leader.get_action()
            self.error = ''
            self.reads += 1
            self.seq += 1
            self.pub.send(state_message(self.seq, action, self.torque))
        except Exception as exc:     # noqa: BLE001 - reported, tried again
            self.error = f'{type(exc).__name__}: {exc}'
            logger.warning('Leader arms: %s', self.error)
            time.sleep(0.2)

    def run(self):
        last_stats, reads = time.monotonic(), 0
        while not self.stop.is_set():
            started = time.monotonic()
            self.step()
            now = time.monotonic()
            if now - last_stats >= 1.0:
                emit('stats', hz=round((self.reads - reads) / (now - last_stats), 1),
                     torque=self.torque, error=self.error,
                     command_age_s=None if self.last_command is None
                     else round(now - self.last_command, 1))
                last_stats, reads = now, self.reads
            self.stop.wait(max(0.0, self.period - (time.monotonic() - started)))


def main(argv=None):
    import zmq

    from commands.mixed_so import MixedSOLeader, MixedSOLeaderConfig
    from lerobot.teleoperators.so_leader import SOLeaderConfig

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')
    args = parse_args(argv)
    leader = MixedSOLeader(MixedSOLeaderConfig(
        id=args.id,
        left_arm_config=SOLeaderConfig(port=args.left_port),
        right_arm_config=SOLeaderConfig(port=args.right_port),
    ))
    context = zmq.Context()
    pub = context.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 10)
    pub.setsockopt(zmq.LINGER, 0)
    pull = context.socket(zmq.PULL)
    pull.setsockopt(zmq.LINGER, 0)
    try:
        pub.bind(f'tcp://{args.bind}:{args.state_port}')
        pull.bind(f'tcp://{args.bind}:{args.command_port}')
    except zmq.ZMQError as exc:
        emit('failed', error=f'cannot listen on {args.bind}: {exc} (is the '
             'cable to the arm Jetson in, scripts/setup_link.sh run?)')
        return 1
    try:
        leader.connect()     # the torque is off after connecting
    except Exception as exc:    # noqa: BLE001 - reported to the console
        emit('failed', error=f'leader arms: {type(exc).__name__}: {exc}')
        pub.close()
        pull.close()
        context.term()
        return 1
    bridge = Bridge(leader, pub, pull, zmq, args.hz)
    signal.signal(signal.SIGTERM, lambda *_: bridge.stop.set())
    signal.signal(signal.SIGINT, lambda *_: bridge.stop.set())
    emit('ready', bind=args.bind, state_port=args.state_port,
         command_port=args.command_port)
    try:
        bridge.run()
    finally:
        try:
            leader.disable_torque()
            leader.disconnect()
        except Exception:   # noqa: BLE001 - leaving anyway
            logger.exception('Closing the leader arms failed')
        pub.close()
        pull.close()
        context.term()
        emit('stopped')
    return 0


if __name__ == '__main__':
    sys.exit(main())
