"""Read library versions without importing model libraries."""

from importlib.metadata import version


def dependency_versions(packages):
    versions = {}
    for package in packages:
        versions[package] = version(package)
    return versions
