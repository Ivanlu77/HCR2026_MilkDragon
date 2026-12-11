"""
The console's page: five workspaces in one browser page.

``debug_console`` serves ``index.html`` at ``/`` and everything else in
this folder under ``/app/``. The page is plain HTML, CSS and JavaScript
modules: there is no build step, so a file edited here is what the
browser gets at the next reload.

* ``index.html``: the frame (the rail of workspaces, the top bar with the
  two stop buttons) and one empty ``<section>`` per workspace.
* ``app.css``: the look, light or dark with the system.
* ``js/main.js``: polls ``/api/state`` and hands each reply to the
  workspaces; ``js/run.js``, ``tasks.js``, ``map.js``, ``manual.js``,
  ``policy.js`` and ``system.js`` are the workspaces. ``camera.js`` (a
  camera picture), ``drive.js`` (driving by hand, shown in Map and
  Manual) and ``tools.js`` (a command-line tool run from the page) are
  used by several of them.

The fonts and the translations of the backend's own messages come from
``console_skin`` (``/skin/``). The page before this one is still served
at ``/classic``. No ROS imports.
"""

from pathlib import Path

FOLDER = Path(__file__).resolve().parent
CONTENT_TYPES = {
    '.css': 'text/css; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.svg': 'image/svg+xml',
}


def page():
    """Return the page's HTML."""
    return (FOLDER / 'index.html').read_text(encoding='utf-8')


def asset(path):
    """
    Return ``(bytes, content_type)`` for ``/app/<name>``, or None.

    Only files of the known types inside this folder are served.
    """
    prefix = '/app/'
    if not path.startswith(prefix):
        return None
    target = (FOLDER / path[len(prefix):]).resolve()
    kind = CONTENT_TYPES.get(target.suffix)
    if kind is None or FOLDER not in target.parents or not target.is_file():
        return None
    return target.read_bytes(), kind
