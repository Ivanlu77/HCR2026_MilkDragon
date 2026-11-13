from pathlib import Path

from mlkdrg_control import console_skin

PAGE = Path(console_skin.__file__).resolve().parent.parent / 'debug_console.html'


def test_skin_fits_the_console_page():
    plain = PAGE.read_text(encoding='utf-8')
    skinned = console_skin.apply(plain)
    assert skinned != plain
    assert console_skin.HEADING in skinned
    assert console_skin.PLAIN_HEADING not in skinned
    assert 'id="lang"' in skinned
    assert 'robot-panel' in skinned
    # One style block, and it is the skin's.
    assert skinned.count('</style>') == 1
    assert "font-family: 'Rajdhani'" in skinned
    # The page's own script is still there, after the skin's.
    assert skinned.index('robot-panel') < skinned.rindex(
        console_skin.PAGE_SCRIPT
    )


def test_page_the_skin_does_not_fit_is_left_alone():
    page = '<html><style>a{}</style><h1>Something else</h1></html>'
    assert console_skin.apply(page) == page


def test_everything_the_skin_loads_is_served_from_the_package():
    for name in ('/skin/three.min.js', '/skin/model.bin',
                 '/skin/fonts/inter-latin.woff2',
                 '/skin/fonts/rajdhani-600.woff2'):
        body, content_type = console_skin.asset(name)
        assert body and content_type
    skinned = console_skin.apply(PAGE.read_text(encoding='utf-8'))
    for outside in ('fonts.googleapis.com', 'cdnjs.cloudflare.com'):
        assert outside not in skinned


def test_only_skin_files_are_served():
    for name in ('/skin/../debug_console.py', '/skin/__init__.py',
                 '/skin/build_model.py', '/skin/missing.js', '/other'):
        assert console_skin.asset(name) is None
