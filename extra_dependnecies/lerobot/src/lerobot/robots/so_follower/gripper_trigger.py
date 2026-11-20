# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

from lerobot.motors import SerialMotorsBus


class SOFollowerGripperTrigger:
    """Latch an SO follower gripper at first object contact while closing."""

    def __init__(
        self,
        bus: SerialMotorsBus,
        load_threshold: int = 120,
        confirm_samples: int = 3,
        open_threshold: float = 35.0,
        close_threshold: float = 35.0,
        inverted: bool = False,
    ):
        if confirm_samples < 1:
            raise ValueError("gripper_trigger_confirm_samples must be at least 1")
        if not 0 <=  open_threshold <= 100 and 0 <=  close_threshold <= 100:
            raise ValueError("Gripper close/open thresholds must satisfy [0, 100]")
        self.bus = bus
        self.load_threshold = load_threshold
        self.confirm_samples = confirm_samples
        self.open_threshold = open_threshold
        self.close_threshold = close_threshold
        self.inverted = inverted
        self._latched_position: float | None = None
        self._high_load_samples = 0

    def apply(self, requested_position: float) -> float:
        """Return the goal position after applying trigger and hold behavior.

        The SO follower's gripper action uses the normalized 0..100 range (0 closed, 100 open).
        Values above ``open_threshold`` release a latched grasp; values below ``close_threshold``
        request closing. The gap is hysteresis so small policy fluctuations do not release a grasp.
        """
        if self.inverted:
            requested_position = 100.0 - requested_position
            

        if requested_position >= self.open_threshold:
            current_pos = self.bus.sync_read("Present_Position", motors="gripper")["gripper"]
            self._latched_position = None
            self._high_load_samples = 0
            return min(current_pos + 15, 100)

        if requested_position <= self.close_threshold:

            if self._latched_position is not None:
                return self._latched_position

            pos = self.bus.sync_read("Present_Position", motors="gripper")["gripper"]
                
            extra_term = 3*(pos/100.0)**4

            if (pos > 95):
                return max(pos - 1.2 - extra_term, 0)
            
            expected_load = 2.12e-4 * pos**3 - 0.01 * pos**2 + 0.18 * pos + 72.7

            load = abs(float(self.bus.read("Present_Load", "gripper", normalize=False)))
            load_threshold = self.load_threshold + expected_load

            #print(1)

            #print(load, expected_load)

            if load >= load_threshold:
                self._high_load_samples += 1
            else:
                self._high_load_samples = 0

            if self._high_load_samples >= self.confirm_samples:
                self._latched_position = pos
                return self._latched_position

            return max(pos - 1.2 - extra_term, 0)
