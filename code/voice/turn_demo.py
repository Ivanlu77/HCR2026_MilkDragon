#!/usr/bin/env python3
"""
Turn demo: say the wake word, the robot turns to face you.

Shows the sound localization on its own, without a task. Nothing in the
running system changes: the voice node already hears the wake word and
writes it, with the direction of the voice, to its event log
(~/.ros/mlkdrg_voice_logs/*.jsonl). While no task is started it does not
turn; this script reads that log and turns the base with the MoveTo
server's measured TURN (/navigation/move_to).

The robot's speaker is silent, so the sounds play on the laptop.

On the laptop (needs the robot stack running, e.g. start.sh):

    python3 voice/turn_demo.py                 # asks for the robot's password
    python3 voice/turn_demo.py --host milk-dragon@10.147.183.233

On the robot only, no sounds:

    python3 voice/turn_demo.py --robot

Do not press Start in the console during the demo: a started task turns
to the voice by itself (those wake words are skipped here).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOST = 'milk-dragon@10.147.183.233'
REMOTE_SCRIPT = '~/HCR_ws/src/HCR2026_MilkDragon/code/voice/turn_demo.py'
LOG_GLOB = os.path.expanduser('~/.ros/mlkdrg_voice_logs/*.jsonl')
SOUND = Path(__file__).resolve().parent / 'sounds' / 'MilkDragon.wav'


# ---- robot side ---------------------------------------------------------

def say(*words):
    """One line for the laptop side: WAKE / TURNED / NODIR / ERROR ..."""
    print(' '.join(str(w) for w in words), flush=True)


def newest_log():
    logs = glob.glob(LOG_GLOB)
    return max(logs, key=os.path.getmtime) if logs else None


def follow_wakes():
    """Yield each wake event written from now on (follows a new log file)."""
    path, handle = None, None
    while True:
        latest = newest_log()
        if latest and latest != path:
            if handle:
                handle.close()
            path, handle = latest, open(latest, encoding='utf-8')
            if not hasattr(follow_wakes, 'started'):
                handle.seek(0, os.SEEK_END)   # old wake words: skip
                follow_wakes.started = True
        line = handle.readline() if handle else ''
        if not line:
            time.sleep(0.1)
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get('event') == 'wake':
            yield record


def run_robot(min_turn_deg):
    import rclpy
    from rclpy.action import ActionClient
    from xlerobot_interfaces.action import MoveTo

    from rclpy.executors import SingleThreadedExecutor
    rclpy.init()
    node = rclpy.create_node('turn_demo')
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    client = ActionClient(node, MoveTo, '/navigation/move_to')
    say('waiting for the MoveTo server (/navigation/move_to)...')
    # Finding it can take many seconds while the CPU is busy.
    if not client.wait_for_server(timeout_sec=30.0):
        say('ERROR /navigation/move_to is not running: start the robot stack')
        return 1
    if newest_log() is None:
        say('ERROR no voice log yet: is the voice node running?')
        return 1
    say('READY: say "MilkDragon" or "Hey Nailong"; the robot turns to you. '
        'Stop ends.')

    def turn(degrees):
        goal = MoveTo.Goal(target_type='TURN', yaw_degrees=float(degrees),
                           command_id=f'demo_{int(time.time())}')
        sent = client.send_goal_async(goal)
        executor.spin_until_future_complete(sent, timeout_sec=5.0)
        handle = sent.result()
        if handle is None or not handle.accepted:
            return None, 'turn refused'
        done = handle.get_result_async()
        executor.spin_until_future_complete(done, timeout_sec=30.0)
        result = done.result()
        if result is None:
            return None, 'turn timed out'
        if not result.result.success:
            return None, result.result.error
        return result.result.turned_degrees, ''

    try:
        return wake_loop(turn, min_turn_deg)
    except KeyboardInterrupt:
        return 0


def describe(event):
    """How sure the microphones were, and how late the voice loop ran."""
    parts = [f"direction confidence {event.get('doa_confidence') or 0:.2f}"]
    if event.get('score') is not None:
        parts.append(f"word score {event['score']:.2f}")
    if event.get('backlog_s'):
        parts.append(f"{event['backlog_s']:.1f} s behind")
    return ', '.join(parts)


def wake_loop(turn, min_turn_deg):
    for record in follow_wakes():
        event = record.get('wake_event', {})
        word = event.get('wake_word', '?')
        if record.get('turning'):
            continue    # a started task turns by itself
        heard = describe(event)
        degrees = record.get('turn_to_deg')
        if degrees is None:
            say('NODIR', word, f'(no reliable direction: {heard}; '
                'say it again)')
            continue
        say('WAKE', word, f'{degrees:+.0f}', f'deg ({heard})')
        if abs(degrees) < min_turn_deg:
            say('TURNED', '0', 'already facing you')
            continue
        turned, error = turn(degrees)
        if turned is None:
            say('ERROR', error)
        else:
            say('TURNED', f'{turned:+.0f}', f'of {degrees:+.0f}')


# ---- laptop side --------------------------------------------------------

def play(sound=None, text=None):
    """Play a wav, or speak a short English text, without waiting."""
    if sound and shutil.which('aplay') and sound.exists():
        subprocess.Popen(['aplay', '-q', str(sound)])
    elif text and shutil.which('spd-say'):
        subprocess.Popen(['spd-say', '-l', 'en', text])
    else:
        print('\a', end='', flush=True)


def run_laptop(host, min_turn_deg):
    sys.stdout.reconfigure(line_buffering=True)
    command = ('source /opt/ros/jazzy/setup.bash && '
               'source ~/HCR_ws/install/setup.bash && '
               f'exec python3 -u {REMOTE_SCRIPT} --robot '
               f'--min-turn {min_turn_deg}')
    ssh = subprocess.Popen(['ssh', '-tt', host, f"bash -lc '{command}'"],
                           stdout=subprocess.PIPE, text=True)
    try:
        for line in ssh.stdout:
            parts = line.split()
            if not parts:
                continue
            kind = parts[0]
            if kind == 'READY':
                print('Ready: say "MilkDragon" or "hey Nailong". Ctrl+C ends.')
            elif kind == 'WAKE':
                print(f'Heard "{parts[1]}" from {parts[2]} deg, turning...')
                play(SOUND, 'yes')
            elif kind == 'NODIR':
                print(f'Heard "{parts[1]}" but no direction: say it again')
                play(text='say again')
            elif kind == 'TURNED':
                print(f'  turned {" ".join(parts[1:])} deg')
                play(text='here I am')
            elif kind == 'ERROR':
                print('Robot:', line.strip())
                play(text='error')
            else:
                print(line.rstrip())
    except KeyboardInterrupt:
        pass
    finally:
        ssh.terminate()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--robot', action='store_true',
                        help='run on the robot (no sounds)')
    parser.add_argument('--host', default=HOST)
    parser.add_argument('--min-turn', type=float, default=10.0,
                        help='do not turn for less than this many degrees')
    args = parser.parse_args()
    if args.robot:
        try:
            return run_robot(args.min_turn)
        except KeyboardInterrupt:     # stopped before it was ready
            return 0
    return run_laptop(args.host, args.min_turn)


if __name__ == '__main__':
    sys.exit(main())
