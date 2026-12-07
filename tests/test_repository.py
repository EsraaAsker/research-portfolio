"""Structural tests for the archived project workflows."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = sorted((ROOT / "projects").iterdir())


def python_files():
    return sorted(p for p in ROOT.rglob("*.py") if ".git" not in p.parts)


def test_every_script_parses():
    found = python_files()
    assert len(found) >= 10, "expected the project scripts"
    for path in found:
        ast.parse(path.read_text(), filename=str(path))


HOME_NEEDLE = "/" + "home/"
USER_NEEDLE = "/" + "Users/"


def test_no_script_hardcodes_a_home_directory():
    for path in python_files():
        if path.parent.name == "tests":
            continue
        text = path.read_text()
        assert HOME_NEEDLE not in text, f"{path.relative_to(ROOT)} hardcodes a home path"
        assert USER_NEEDLE not in text, f"{path.relative_to(ROOT)} hardcodes a home path"


def test_notebooks_are_valid_and_have_cells():
    notebooks = sorted(ROOT.rglob("*.ipynb"))
    assert notebooks, "the single-IMU project ships a notebook"
    for path in notebooks:
        data = json.loads(path.read_text())
        assert data.get("cells"), f"{path.relative_to(ROOT)} has no cells"


def test_every_project_directory_carries_code():
    assert len(PROJECTS) == 4
    for project in PROJECTS:
        files = [p for p in project.rglob("*") if p.is_file()]
        assert any(p.suffix == ".py" for p in files), project.name


def test_writeups_exist_for_the_projects():
    writeups = [p for p in ROOT.rglob("*") if p.suffix in {".md", ".ipynb"}]
    assert len(writeups) >= 4, "the root README, the dataset note and the project reports"


def test_readme_lists_the_projects_and_the_related_repositories():
    text = (ROOT / "README.md").read_text()
    for number in range(1, 6):
        assert f"{number}. **" in text
    assert "https://github.com/EsraaAsker/" in text
