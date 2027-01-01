"""Keep the entry points usable without a research repo, weights or a cluster."""

import json
from pathlib import Path
import re
import subprocess
import sys
from xml.etree import ElementTree
import pytest
from axicon import Config, Request
from axicon.cli import main
from axicon.guide import sections
from axicon.organization import Answers

ROOT = Path(__file__).resolve().parents[1]


def test_guides_outside_service(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "axicon.yaml").write_text("invalid: [")
    pages = sections()
    assert set(pages) == set(
        "index start migrate model pixels video verify release debug".split()
    )
    for topic in pages:
        monkeypatch.setattr(sys, "argv", ["axicon", "guide", topic])
        main()
        assert capsys.readouterr().out.strip() == pages[topic]
        assert len(pages[topic].split()) < 360
    for key, model in [("request", Request), ("config", Config), ("answers", Answers)]:
        monkeypatch.setattr(sys, "argv", ["axicon", "guide", "--schema", key])
        main()
        assert json.loads(capsys.readouterr().out) == model.model_json_schema()
    monkeypatch.setattr(sys, "argv", ["axicon", "guide", "unknown"])
    with pytest.raises(SystemExit, match="2"):
        main()


def test_doc_navigation():
    for doc in [
        "AGENTS.md",
        "README.md",
        "docs/trace.md",
        "docs/runtime.md",
        "docs/studio.md",
        "examples/launch/README.md",
    ]:
        path = ROOT / doc
        for ref in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if "://" in ref:
                continue
            file, _, anchor = ref.partition("#")
            target = path.parent / file if file else path
            assert target.exists(), (doc, ref)
            if anchor:
                titles = re.findall(r"^#+ (.+)$", target.read_text(), re.M)
                assert anchor in [t.lower().replace(" ", "-") for t in titles], (
                    doc,
                    ref,
                )
    for img in ("traffic", "axicon", "launch"):
        ElementTree.parse(ROOT / f"docs/assets/{img}.svg")


def test_walkthrough(tmp_path):
    def run(*args):
        return subprocess.run(
            ["axicon", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
            timeout=45,
        ).stdout

    run("init", "demo")
    tmp_path = tmp_path / "demo"
    assert (tmp_path / "CLAUDE.md").read_text().strip() == "@AGENTS.md"
    assert "axicon guide model" in (tmp_path / "AGENTS.md").read_text()
    assert "Warmup OK" in run("validate")
    sample = json.loads(run("benchmark", "-n", "8"))["sample"]
    assert sample["status"] == "ok"
    assert sample["mean"] == pytest.approx(32827.51, abs=0.02)
    code = re.findall(
        r"~~~python\n(.*?)~~~", (ROOT / "docs/trace.md").read_text(), re.S
    )[1]
    (tmp_path / "algorithm.py").write_text(code)
    body = json.loads((tmp_path / "request.json").read_text())
    body["window"].update(x=100, y=100)
    (tmp_path / "request.json").write_text(json.dumps(body))
    sample = json.loads(run("benchmark", "-n", "2"))["sample"]
    assert sample["valid_pixels"] == 784
    assert sample["mean"] == pytest.approx(32263.829, abs=0.01)


def test_launch_example(tmp_path, monkeypatch):
    import shutil

    pytest.importorskip("cv2")
    pytest.importorskip("av")
    demo = ROOT / "examples/launch"
    for name in ["algorithm.py", "axicon.yaml", "scene.py"]:
        shutil.copyfile(demo / name, tmp_path / name)
    monkeypatch.setenv("CAMERA_1", str(tmp_path / "traffic.mp4"))
    for args in [
        [sys.executable, "scene.py"],
        ["axicon", "video", "--output", "boxes.jsonl"],
    ]:
        subprocess.run(args, cwd=tmp_path, timeout=60, check=True)
    rows = [
        json.loads(line) for line in (tmp_path / "boxes.jsonl").read_text().splitlines()
    ]
    assert [r["index"] for r in rows] == list(range(180))
    for row in rows:
        boxes = row["result"]["boxes"]
        assert boxes
        assert all(0 <= x < r <= 720 and 0 <= y < b <= 720 for x, y, r, b in boxes)
        # A roof enclosed by its vehicle must not produce a second box.
        for x, y, r, b in boxes:
            assert (
                sum(a <= x and c <= y and e >= r and f >= b for a, c, e, f in boxes)
                == 1
            )


def test_claude_install(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["axicon", "install-skill", "--claude"])
    main()
    target = tmp_path / ".claude/skills/research-to-axicon/SKILL.md"
    assert target.read_bytes() == (ROOT / "axicon/SKILL.md").read_bytes()
    target.write_text("local changes")
    with pytest.raises(FileExistsError):
        main()
    assert target.read_text() == "local changes"
