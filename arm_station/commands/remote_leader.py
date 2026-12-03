"""
``remote_so_leader``: the two SO101 leader arms of the laptop, for LeRobot.

To LeRobot on the arm Jetson it is a teleoperator like ``mixed_so_leader``
(the same twelve ``left_/right_<joint>.pos`` keys), but it reads the
leaders over the cable from ``leader_bridge`` (see ``leader_link``). It
is actuated: ``send_feedback`` moves the leaders, ``enable_torque`` /
``disable_torque`` hold or free them, so DAgger's smooth handover works.

When the leaders' state is older than ``stale_s`` (the bridge stopped,
the cable is out) ``get_action`` keeps returning the last one, so the
followers hold where they are instead of moving, and :attr:`stale` says
so: the data worker discards what is being recorded then.

    --teleop.type=remote_so_leader --teleop.host=192.168.50.1
"""

from commands.leader_link import COMMAND_PORT, KEYS, LinkClient, STATE_PORT
from dataclasses import dataclass
import logging
import time

from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator

logger = logging.getLogger(__name__)


@TeleoperatorConfig.register_subclass('remote_so_leader')
@dataclass(kw_only=True)
class RemoteSOLeaderConfig(TeleoperatorConfig):
    """Where ``leader_bridge`` runs, and how old its state may be."""

    host: str = '192.168.50.1'
    state_port: int = STATE_PORT
    command_port: int = COMMAND_PORT
    connect_timeout_s: float = 5.0
    stale_s: float = 0.25


class RemoteSOLeader(Teleoperator):
    """Two SO101 leaders read and driven over the network."""

    config_class = RemoteSOLeaderConfig
    name = 'remote_so_leader'

    def __init__(self, config: RemoteSOLeaderConfig):
        super().__init__(config)
        self.config = config
        self.client = None
        self.last_action = None
        self.stale = False
        self._warned = 0.0

    @property
    def action_features(self) -> dict:
        return {key: float for key in KEYS}

    @property
    def feedback_features(self) -> dict:
        return {key: float for key in KEYS}

    @property
    def is_connected(self) -> bool:
        return self.client is not None

    def connect(self, calibrate: bool = True) -> None:
        client = LinkClient(self.config.host, self.config.state_port,
                            self.config.command_port)
        client.start()
        if not client.wait_first(self.config.connect_timeout_s):
            client.close()
            raise ConnectionError(
                'No leader arms: nothing from leader_bridge at '
                f'{self.config.host}:{self.config.state_port} in '
                f'{self.config.connect_timeout_s:.0f} s (switch it on in the '
                "console's Data page, and plug the leaders into the laptop)")
        self.client = client
        state, _ = client.latest()
        if state['error']:
            logger.warning('Leader bridge: %s', state['error'])
        self.last_action = dict(state['action'])
        logger.info('%s connected to the leader bridge at %s', self,
                    self.config.host)

    @property
    def is_calibrated(self) -> bool:
        return True     # the bridge reads them with their calibration

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def age_s(self):
        """How old the leaders' newest state is, in seconds (None: none)."""
        return None if self.client is None else self.client.latest()[1]

    def get_action(self) -> dict:
        state, age = self.client.latest()
        stale = state is None or age > self.config.stale_s
        if not stale:
            self.last_action = dict(state['action'])
        elif time.monotonic() - self._warned > 2.0:
            self._warned = time.monotonic()
            logger.warning('Leader arms silent for %.2f s: holding the last '
                           'pose', -1.0 if age is None else age)
        self.stale = stale
        return dict(self.last_action)

    def send_feedback(self, feedback: dict) -> None:
        self.client.send_goal(feedback)

    def enable_torque(self) -> None:
        self.client.set_torque(True)

    def disable_torque(self) -> None:
        self.client.set_torque(False)

    def disconnect(self) -> None:
        if self.client is None:
            return
        self.client.set_torque(False)
        time.sleep(0.05)    # let the command go out before the socket closes
        self.client.close()
        self.client = None
