"""
The console's skin: a new look for ``debug_console.html``, applied when
the page is served.

The page itself is not changed. :func:`apply` swaps its ``<style>`` block
for ``skin.css``, shortens the heading, adds a language switch (English /
中文, ``i18n.js`` with the table in ``words.js``) and a panel with a
line drawing of the robot
(``robot.js``, which draws ``model.bin`` with three.js). Everything the
skinned page loads comes from this folder through :func:`asset`, so it
needs no internet:

* ``model.bin`` is built by ``build_model.py`` from the open XLeRobot
  model (github.com/Vector-Wangel/XLeRobot, Apache-2.0).
* ``three.min.js`` is three.js r128 (MIT).
* ``fonts/`` holds Inter and Rajdhani (SIL Open Font License).

Start the console with ``skin:=false`` for the plain page. No ROS imports.
"""

from pathlib import Path
import re

FOLDER = Path(__file__).resolve().parent
HEADING = '<h1>MilkDragon</h1>'
LANG_SWITCH = (
    '<span class="seg" id="lang" data-i18n-skip role="group" '
    'aria-label="Language"><button data-lang="en">EN</button>'
    '<button data-lang="zh">中文</button></span>'
)
# Where the skin's pieces go into the page.
PLAIN_HEADING = '<h1>MilkDragon console</h1>'
STATE_PILL = '<span class="pill" id="state-pill">'
PAGE_SCRIPT = "<script>\n'use strict';"
CONTENT_TYPES = {
    '.css': 'text/css; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.bin': 'application/octet-stream',
    '.woff2': 'font/woff2',
}


def apply(html):
    """
    Return the console page with the skin applied.

    A page the skin does not fit (a marker is missing, because the page
    was changed) is returned as it is, so the console always works.
    """
    if not all(marker in html
               for marker in ('<style>', PLAIN_HEADING, STATE_PILL,
                              PAGE_SCRIPT)):
        return html
    css = (FOLDER / 'skin.css').read_text(encoding='utf-8')
    scripts = ''.join(
        f'<script>\n{(FOLDER / name).read_text(encoding="utf-8")}</script>\n'
        for name in ('words.js', 'i18n.js', 'robot.js')
    )
    html = re.sub(
        r'<style>.*?</style>', lambda _: f'<style>\n{css}</style>', html,
        count=1, flags=re.DOTALL,
    )
    html = html.replace(PLAIN_HEADING, HEADING, 1)
    html = html.replace(STATE_PILL, LANG_SWITCH + STATE_PILL, 1)
    return html.replace(PAGE_SCRIPT, scripts + PAGE_SCRIPT, 1)


def asset(path):
    """
    Return ``(bytes, content_type)`` for ``/skin/<name>``, or None.

    Only files of the known types inside this folder are served.
    """
    prefix = '/skin/'
    if not path.startswith(prefix):
        return None
    target = (FOLDER / path[len(prefix):]).resolve()
    kind = CONTENT_TYPES.get(target.suffix)
    if kind is None or FOLDER not in target.parents or not target.is_file():
        return None
    return target.read_bytes(), kind
