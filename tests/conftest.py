import os
import sys

import matplotlib
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Headless backend for every test (CI runners have no display).
matplotlib.use("Agg")


#: Opt-in switches for the test suite itself (live Crossref tests, mandatory TeX);
#: every other ``PAPERFACTORY_*`` variable is product configuration and is removed.
TEST_SWITCHES = ("PAPERFACTORY_ONLINE_TESTS", "PAPERFACTORY_REQUIRE_TEX")


@pytest.fixture(autouse=True)
def _isolate_runs_dir(tmp_path_factory, monkeypatch):
    """Isolate every test from the user's PaperFactory environment.

    Any ``PAPERFACTORY_*`` variable set in the developer's shell (a custom
    guidelines folder, a runs folder, a cache folder, a User-Agent ...) except the
    :data:`TEST_SWITCHES` is removed, so the suite
    always sees exactly the 15 bundled journals; pipeline runs and the Crossref
    cache go to fresh temporary folders.
    """
    for name in [n for n in os.environ if n.upper().startswith("PAPERFACTORY_")]:
        if name not in TEST_SWITCHES:
            monkeypatch.delenv(name, raising=False)
    # Keep pipeline runs created by tests out of the repository's outputs/ folder.
    monkeypatch.setenv("PAPERFACTORY_RUNS_DIR", str(tmp_path_factory.mktemp("runs")))
    # Crossref lookups made by tests must not touch the user's ~/.cache.
    monkeypatch.setenv("PAPERFACTORY_CACHE_DIR", str(tmp_path_factory.mktemp("crossref-cache")))


@pytest.fixture(scope="session")
def figs(tmp_path_factory):
    """Eight real (tiny) PNG figure files: the figure gate counts existing files only."""
    from _paper_fixtures import figure_files

    return figure_files(tmp_path_factory.mktemp("figures"), 8)
