import logging
import shutil

from conftest import ROOT
from jobdigest import cli, pipeline


def test_verbose_never_enables_sdk_request_logging(monkeypatch, tmp_path):
    shutil.copytree(ROOT / "config", tmp_path / "config")
    monkeypatch.chdir(tmp_path)                       # no real .env is loaded from here
    seen = {}
    monkeypatch.setattr(pipeline, "run", lambda *a, **kw: seen.update(kw) or {"status": "ok"})
    assert cli.main(["run", "--dry-run", "--no-llm", "-v"]) == 0
    assert seen["use_llm"] is False
    assert logging.getLogger("anthropic").getEffectiveLevel() == logging.WARNING
    assert logging.getLogger("httpx").getEffectiveLevel() == logging.WARNING
