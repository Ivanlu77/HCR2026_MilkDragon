from pathlib import Path
import re

from mlkdrg_control import console_app, console_skin

FOLDER = Path(console_app.__file__).resolve().parent


def test_page_and_everything_it_loads_are_served():
    page = console_app.page()
    loaded = re.findall(r'(?:src|href)="(/(?:app|skin)/[^"]+)"', page)
    assert '/app/js/main.js' in loaded and '/app/app.css' in loaded
    for path in loaded:
        found = console_app.asset(path) or console_skin.asset(path)
        assert found is not None, path
        body, content_type = found
        assert body and content_type
    # Nothing comes from another site: the robot's network has no internet.
    assert not re.findall(r'(?:src|href)="https?://', page)
    assert 'url(http' not in (FOLDER / 'app.css').read_text(encoding='utf-8')


def test_every_module_a_script_imports_exists():
    scripts = sorted((FOLDER / 'js').glob('*.js'))
    assert scripts
    for script in scripts:
        text = script.read_text(encoding='utf-8')
        for name in re.findall(r"from '\./([\w.]+)'", text):
            assert (FOLDER / 'js' / name).is_file(), f'{script.name}: {name}'


def test_each_workspace_has_its_section_and_its_tab():
    page = console_app.page()
    main = (FOLDER / 'js' / 'main.js').read_text(encoding='utf-8')
    for name in ('run', 'tasks', 'map', 'manual', 'policy', 'jetson', 'debug',
                 'system'):
        assert f'id="view-{name}"' in page
        assert f'data-view="{name}"' in page
        assert f"import * as {name} from './{name}.js'" in main


def test_both_stop_buttons_are_in_the_frame_not_in_a_workspace():
    page = console_app.page()
    header = page[page.index('<header>'):page.index('</header>')]
    assert 'id="stop"' in header and 'id="estop"' in header
    main = (FOLDER / 'js' / 'main.js').read_text(encoding='utf-8')
    assert "post('/api/stop')" in main
    assert "post('/api/estop', {on: true})" in main


def test_only_page_files_are_served():
    for name in ('/app/../debug_console.py', '/app/__init__.py',
                 '/app/index.html', '/app/missing.js', '/other'):
        assert console_app.asset(name) is None


def test_every_script_parses_as_a_module(tmp_path):
    """One syntax error (a name declared twice) blanks the whole page."""
    import shutil
    import subprocess

    import pytest
    node = shutil.which('node')
    if node is None:
        pytest.skip('node is not installed')
    for script in sorted((FOLDER / 'js').glob('*.js')):
        copy = tmp_path / (script.stem + '.mjs')    # checked as a module
        copy.write_text(script.read_text(encoding='utf-8'), encoding='utf-8')
        done = subprocess.run([node, '--check', str(copy)],
                              capture_output=True, text=True)
        assert done.returncode == 0, f'{script.name}: {done.stderr}'
