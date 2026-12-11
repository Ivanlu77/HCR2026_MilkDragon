"""Install a model trained with the Colab notebook for object_locator.

    ros2 run object_locator install_model ~/Downloads/mug_oak.tar.xz
    ros2 run object_locator install_model --list
    ros2 run object_locator install_model --use mug_oak.tar.xz
    ros2 run object_locator install_model --default

Models are copied into the repository's identification/models/ folder;
commit them there to share them. The installed model is used the next time
object_locator starts with its default model setting (auto). Restart the
node after installing.
"""

import argparse
import sys

from object_locator import models


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Install or choose the object_locator detection model.'
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('file', nargs='?',
                       help='NN Archive (.tar.xz) or a .zip containing one')
    group.add_argument('--list', action='store_true',
                       help='show installed models')
    group.add_argument('--use', metavar='NAME',
                       help='switch to an already installed model')
    group.add_argument('--default', action='store_true',
                       help=f'go back to {models.DEFAULT_ZOO_MODEL} '
                            '(80 everyday object classes)')
    args = parser.parse_args(argv)

    try:
        if args.list:
            current = models.current_model()
            names = models.installed_models()
            if not names:
                print(f'No custom models in {models.MODELS_DIR}')
            for name in names:
                mark = '*' if current and current.name == name else ' '
                print(f'{mark} {name}')
            if current is None:
                print(f'Active: {models.DEFAULT_ZOO_MODEL} (default)')
            return 0
        if args.default:
            models.clear_current()
            print(f'Active: {models.DEFAULT_ZOO_MODEL} (default). '
                  'Restart object_locator to use it.')
            return 0
        if args.use:
            models.set_current(args.use)
            print(f'Active: {args.use}. Restart object_locator to use it.')
            return 0

        installed, classes = models.install(args.file)
    except ValueError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1

    print(f'Installed {installed}')
    if classes:
        print('Classes: ' + ', '.join(classes))
        print('\nRestart object_locator, then for example:')
        print(f'  ros2 run object_locator locate_object {classes[0]}')
    else:
        print('Warning: the archive lists no class names.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
