"""Run against a trusted, dedicated Studio with only the documented SAM profile."""

import os
from pathlib import Path
import json
import httpx
from playwright.sync_api import sync_playwright

root = Path(os.environ["AXICON_WORKSPACE"]).resolve()
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
    page = browser.new_page()
    page.goto("http://127.0.0.1:7860")
    page.get_by_role("button", name="Ship this model", exact=True).click()
    page.get_by_text("Service live", exact=True).or_(
        page.get_by_text("Release blocked", exact=True)
    ).first.wait_for(timeout=900000)
    assert page.get_by_text("Service live", exact=True).is_visible()
    link = page.get_by_role("link", name="Dashboard").first.get_attribute("href")
    run = max((root / "shipments").glob("road-mask-*"), key=lambda f: f.stat().st_mtime)
    info = json.loads((run / "status.json").read_text())
    assert link == info["url"] + "/dashboard"
    assert info["report"]["matched"] == 1 and info["report"]["passed"]
    assert (run / "operational/.gitlab-ci.yml").is_file()
    for stage in ["integration", "production"]:
        assert (run / f"operational/integrations/{stage}.json").is_file()
        assert (run / f"review/{stage}/manifests/{stage}.yaml").is_file()
    with httpx.Client(base_url=info["url"], trust_env=False, timeout=180) as client:
        assert client.get("/dashboard/status").json()["ready"]
        got = (
            client.post(
                "/v1/predict", json=json.loads((run / "request.json").read_text())
            )
            .raise_for_status()
            .json()
        )
        ref = json.loads((run / "fixtures/suite.json").read_text())[0]
        assert got["masks"][0]["mask"] == ref["expected"]["masks"][0]["mask"]
    page.get_by_role("button", name="Stop preview", exact=True).click()
    page.get_by_text("Preview stopped", exact=True).wait_for()
    try:
        httpx.get(link, timeout=2, trust_env=False)
    except httpx.ConnectError:
        pass
    else:
        raise RuntimeError("Server did not stop")
    print(info["report"])
    browser.close()
