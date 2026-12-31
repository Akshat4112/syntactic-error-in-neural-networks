"""Report a small, maintained transitive dependency subset after install.

This checks installed distribution metadata, not dependency security or the
full reproducibility lock. Historical W&B export metadata is never loaded.
"""
import argparse
import importlib.metadata
import json
import sys


def verify(profile):
    if sys.version_info[:2] not in ((3, 10), (3, 11)):
        raise ValueError("supported profile requires Python 3.10 or 3.11")
    versions = {
        "aiohttp": "3.14.5",
        "pyarrow": "16.1.0",
        "Werkzeug": "3.1.9",
        "urllib3": "2.8.1",
        "Pillow": "12.3.0" if sys.version_info[:2] == (3, 10) else "13.0.0",
        "mpmath": "1.3.0",
    }
    if profile not in ("ml", "notebook", "demo"):
        raise ValueError("unsupported installed maintenance profile")
    required = set(versions) if profile != "demo" else {"Pillow", "mpmath"}
    observed = {}
    for name, expected in versions.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name in required:
                raise ValueError(f"{name} missing from installed {profile} profile") from None
            observed[name] = None
        else:
            if actual != expected:
                raise ValueError(f"{name} version differs from tested maintained constraint")
            observed[name] = actual
    # In the clean supported profiles, GitPython is not a consumer. This does
    # not claim anything about the optional historical archive profile.
    try:
        importlib.metadata.version("GitPython")
    except importlib.metadata.PackageNotFoundError:
        pass
    else:
        raise ValueError("GitPython unexpectedly present in supported profile")
    return {"profile": profile, "python": sys.version.split()[0], "versions": observed,
            "gitpython_installed": False, "complete_environment_lock": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("ml", "demo", "notebook"))
    report = verify(parser.parse_args().profile)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
