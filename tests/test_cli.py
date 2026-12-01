"""Tests for the CLI setup."""

import logging

from sup7.cli import setup_logging


def test_httpx_request_urls_are_not_logged():
    # the Workers AI URL carries the Cloudflare account id
    setup_logging(verbose=False)
    assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)


def test_version_flag_prints_the_package_version(capsys, monkeypatch):
    import pytest

    import sup7
    from sup7.cli import main

    monkeypatch.setattr("sys.argv", ["sup7", "--version"])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"sup7 {sup7.__version__}"
