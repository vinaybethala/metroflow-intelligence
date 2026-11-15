#!/usr/bin/env python
import os
import sys

# Ensure C-extension DLLs load properly on Windows
_libs_path = os.path.join(sys.prefix, 'lib', 'site-packages', 'scipy', '.libs')
if os.path.exists(_libs_path):
    os.environ['PATH'] = _libs_path + os.pathsep + os.environ.get('PATH', '')

_orig_chdir = os.chdir
def _safe_chdir(path):
    try:
        return _orig_chdir(path)
    except (PermissionError, OSError):
        pass
os.chdir = _safe_chdir

if __name__ == '__main__':
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Metro.settings')
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Couldn't import Django. Are you sure it's installed and "
            "available on your PYTHONPATH environment variable? Did you "
            "forget to activate a virtual environment?"
        ) from exc
    execute_from_command_line(sys.argv)
