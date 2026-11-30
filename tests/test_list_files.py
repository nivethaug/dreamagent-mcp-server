"""dreamagent_list_files: source files only, full paths, no silent cut."""
import pytest

from conftest import _mods


def f(name, size=1):
    return {"type": "file", "name": name, "path": name, "size": size}


def d(name, *children):
    # like the API: a nested node's path is relative to its own parent
    return {"type": "folder", "name": name, "path": name, "children": list(children)}


def listing(monkeypatch, tree, **kw):
    server = _mods()[0]

    class Fake:
        def list_files(self, project_id):
            return tree
    monkeypatch.setattr(server, "client", lambda: Fake())
    fn = getattr(server.dreamagent_list_files, "fn", server.dreamagent_list_files)
    return fn(7, **kw)


TREE = [d("frontend", d("dist", f("bundle.js")),
          d("node_modules", *[d(f"pkg{i}", f("index.js")) for i in range(600)]),
          d("src", d("pages", f("Home.tsx", 42))), f("package.json")),
        d("telegram", f("main.py"), d("__pycache__", f("main.pyc")))]


def test_packages_and_output_never_crowd_out_the_source(live, monkeypatch):
    text = listing(monkeypatch, TREE)
    assert "pkg0" not in text and "bundle.js" not in text and "main.pyc" not in text
    assert "telegram/main.py" in text and "(3)" in text.splitlines()[0]
    assert "frontend/node_modules" in text.splitlines()[-1]      # said, not silent


def test_paths_are_relative_to_the_project(live, monkeypatch):
    assert "frontend/src/pages/Home.tsx (42B)" in listing(monkeypatch, TREE).splitlines()


def test_a_folder_narrows_the_list(live, monkeypatch):
    text = listing(monkeypatch, TREE, folder="/frontend/src/")
    assert "Home.tsx" in text and "main.py" not in text
    server = _mods()[0]
    with pytest.raises(server.ToolError, match="No source files under 'nope'"):
        listing(monkeypatch, TREE, folder="nope")


def test_a_long_list_says_it_was_cut(live, monkeypatch):
    text = listing(monkeypatch, [f(f"{i}.ts") for i in range(501)])
    assert "showing 500 of 501" in text
    assert "cut" not in listing(monkeypatch, [f(f"{i}.ts") for i in range(500)])


def test_an_empty_project(live, monkeypatch):
    assert listing(monkeypatch, []) == "No files found."
