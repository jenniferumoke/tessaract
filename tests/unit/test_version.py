from importlib.metadata import version

import tessaract


def test_version_is_the_installed_package_version():
    assert tessaract.__version__ == version("tessaract")
