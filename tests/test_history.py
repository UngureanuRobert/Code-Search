"""Reading history: patches, attribution to definitions, and the text a commit is searched by."""

from __future__ import annotations

import difflib
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from codesearch.analysis import analyze
from codesearch.evaluation import Question, evaluate_history, render_ranks
from codesearch.gitrepo import GitError, GitRepo
from codesearch.history import (
    CommitRecord,
    clean_body,
    commit_document,
    mentioned_numbers,
    parse_patch,
    read_history,
    touched_definitions,
)
from codesearch.search import CommitHit, fuse_ranks
from conftest import RepoBuilder

OLD = "1" * 40
NEW = "2" * 40
NONE = "0" * 40

SHOP = """\
LIMIT = 10


class Shop:
    rate = 2

    def pay(self, amount):
        return amount * self.rate

    def refund(self, amount):
        return -amount


def helper():
    return LIMIT
"""


def test_a_patch_gives_the_changed_lines_of_each_side() -> None:
    patch = f"""\
diff --git a/pkg/a.py b/pkg/a.py
index {OLD}..{NEW} 100644
--- a/pkg/a.py
+++ b/pkg/a.py
@@ -3 +3,2 @@ def f():
-    return 1
+    x = 2
+    return x
@@ -10,2 +11,0 @@ def g():
-    a
-    b
@@ -20,0 +20,3 @@
+
+def h():
+    pass
"""
    (change,) = parse_patch(patch)

    assert (change.path, change.old_blob, change.new_blob) == ("pkg/a.py", OLD, NEW)
    assert change.old_lines == [3, 10, 11]
    assert change.new_lines == [3, 4, 21, 22]  # line 20 is blank, and blank lines do not count


def test_created_deleted_renamed_and_binary_files() -> None:
    patch = f"""\
diff --git a/new.py b/new.py
new file mode 100644
index {NONE}..{NEW}
--- /dev/null
+++ b/new.py
@@ -0,0 +1,2 @@
+a = 1
+b = 2
diff --git a/old.py b/old.py
deleted file mode 100644
index {OLD}..{NONE}
--- a/old.py
+++ /dev/null
@@ -1 +0,0 @@
-a = 1
diff --git a/x.py b/y.py
similarity index 100%
rename from x.py
rename to y.py
diff --git a/logo.png b/logo.png
index {OLD}..{NEW} 100644
Binary files a/logo.png and b/logo.png differ
"""
    created, deleted, renamed, binary = parse_patch(patch)

    assert (created.path, created.old_blob, created.new_blob) == ("new.py", None, NEW)
    assert (created.old_lines, created.new_lines) == ([], [1, 2])
    assert (deleted.path, deleted.old_blob, deleted.new_blob) == ("old.py", OLD, None)
    assert (deleted.old_lines, deleted.new_lines) == ([1], [])
    assert (renamed.path, renamed.old_lines, renamed.new_lines) == ("y.py", [], [])
    assert (binary.path, binary.old_lines, binary.new_lines) == ("logo.png", [], [])


def test_changed_lines_that_look_like_file_headers_are_not_read_as_headers() -> None:
    # Removing the SQL comment `-- a/not-a-path` puts `--- a/not-a-path` in the patch.
    patch = f"""\
diff --git a/q.sql b/q.sql
index {OLD}..{NEW} 100644
--- a/q.sql
+++ b/q.sql
@@ -1,2 +1,2 @@
--- a/not-a-path
-select 1
+++ b/not-a-path
+select 2
"""
    (change,) = parse_patch(patch)

    assert change.path == "q.sql"
    assert (change.old_lines, change.new_lines) == ([1, 2], [1, 2])


def test_a_file_whose_path_git_has_to_quote_is_left_out() -> None:
    patch = f"""\
diff --git "a/we\\"ird.py" "b/we\\"ird.py"
index {OLD}..{NEW} 100644
--- "a/we\\"ird.py"
+++ "b/we\\"ird.py"
@@ -1 +1 @@
-a = 1
+a = 2
diff --git a/fine.py b/fine.py
index {OLD}..{NEW} 100644
--- a/fine.py
+++ b/fine.py
@@ -1 +1 @@
-a = 1
+a = 2
"""
    assert [change.path for change in parse_patch(patch)] == ["fine.py"]


# Lines chosen to look like every piece of patch syntax the parser reacts to.
TRICKY_LINES = st.sampled_from(
    [
        "",
        "    ",
        "x = 1",
        "    return x",
        "-- a/not-a-header",
        "++ b/not-a-header",
        "- a list item",
        "+ a list item",
        "@@ -1 +1 @@",
        "diff --git a/z b/z",
        "index 123..456",
        "rename to elsewhere",
        "--- a/dir/file0.py",
        "+++ b/dir/file0.py",
        "\\ No newline at end of file",
        "\tindented\twith tabs",
        "a form\x0cfeed",
        "a lone carriage\rreturn",
        "ends with one\r",
    ]
)
CONTENTS = st.lists(TRICKY_LINES, max_size=25)


def as_patch(path: str, old: list[str], new: list[str]) -> str:
    """The patch git would print for ``old`` -> ``new``, built without git."""
    header = [
        f"diff --git a/{path} b/{path}",
        f"index {OLD}..{NEW} 100644",
        f"--- a/{path}",
        f"+++ b/{path}",
    ]
    hunks = list(difflib.unified_diff(old, new, n=0, lineterm=""))[2:]  # without difflib's header
    return "\n".join(header + hunks) + "\n"


def changed_lines(old: list[str], new: list[str]) -> tuple[list[int], list[int]]:
    """The non-blank lines that differ, worked out from the sequences and not from a patch."""
    removed: list[int] = []
    added: list[int] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new).get_opcodes():
        if tag != "equal":
            removed += [n + 1 for n in range(i1, i2) if old[n].strip()]
            added += [n + 1 for n in range(j1, j2) if new[n].strip()]
    return removed, added


@settings(max_examples=300, deadline=None)
@given(st.lists(st.tuples(CONTENTS, CONTENTS), min_size=1, max_size=3))
def test_any_patch_is_read_back_as_exactly_the_lines_that_changed(
    files: list[tuple[list[str], list[str]]],
) -> None:
    paths = [f"dir/file{number}.py" for number in range(len(files))]
    patch = "".join(as_patch(path, old, new) for path, (old, new) in zip(paths, files, strict=True))

    changes = parse_patch(patch)

    assert [change.path for change in changes] == paths
    for change, (old, new) in zip(changes, files, strict=True):
        assert (change.old_lines, change.new_lines) == changed_lines(old, new)


def test_a_line_belongs_to_the_innermost_definition_around_it() -> None:
    symbols = analyze(SHOP.encode(), "python").symbols

    assert touched_definitions(symbols, [8]) == ["Shop.pay"]
    assert touched_definitions(symbols, [5]) == ["Shop.rate"]
    assert touched_definitions(symbols, [4]) == ["Shop"]
    assert touched_definitions(symbols, [1, 15, 11]) == ["LIMIT", "helper", "Shop.refund"]
    assert touched_definitions(symbols, [2, 99]) == []
    assert touched_definitions(symbols, []) == []


def test_nested_definitions_and_decorators_own_their_lines() -> None:
    source = b"""\
import functools


def outer():
    def inner():
        return 1

    class Local:
        def method(self):
            return 2

    return inner


class Shop:
    @functools.cache
    def price(self):
        return 3
"""
    symbols = analyze(source, "python").symbols

    assert touched_definitions(symbols, [6]) == ["outer.inner"]
    assert touched_definitions(symbols, [10]) == ["outer.Local.method"]
    assert touched_definitions(symbols, [8]) == ["outer.Local"]
    assert touched_definitions(symbols, [12]) == ["outer"]
    assert touched_definitions(symbols, [16]) == ["Shop.price"]  # the decorator is part of it
    assert touched_definitions(symbols, [1]) == []


def test_history_is_read_parents_first_with_what_each_commit_changed(repo: RepoBuilder) -> None:
    charged = SHOP.replace("amount * self.rate", "amount * self.rate + 1")
    without_refund = charged.replace(
        "    def refund(self, amount):\n        return -amount\n\n\n", "\n"
    )
    first = repo.commit({"pkg/shop.py": SHOP, "README.md": "# Shop\n"}, "Add the shop")
    second = repo.commit({"pkg/shop.py": charged}, "Charge a fee (#7)\n\nAsked for in #3.")
    third = repo.commit(
        {"pkg/shop.py": without_refund, "README.md": "# Shop\n\nNo refunds.\n"}, "Drop refunds"
    )

    records = list(read_history(GitRepo(repo.root), "HEAD"))

    assert [record.sha for record in records] == [first, second, third]
    assert [record.subject for record in records] == [
        "Add the shop",
        "Charge a fee (#7)",
        "Drop refunds",
    ]
    assert records[1].body == "Asked for in #3."
    assert [record.pr_number for record in records] == [None, 7, None]
    assert records[0].author == "Test"
    assert records[0].authored_at.tzinfo is not None
    assert dict(records[0].files) == {
        "README.md": (),
        "pkg/shop.py": ("LIMIT", "Shop", "Shop.rate", "Shop.pay", "Shop.refund", "helper"),
    }
    assert records[1].files == (("pkg/shop.py", ("Shop.pay",)),)
    # The method no longer exists after the commit: it is found in the old content.
    assert dict(records[2].files) == {"README.md": (), "pkg/shop.py": ("Shop.refund",)}


def test_only_commits_that_are_new_are_read(repo: RepoBuilder) -> None:
    first = repo.commit({"a.py": "def f():\n    return 1\n"}, "one")
    second = repo.commit({"a.py": "def f():\n    return 2\n"}, "two")
    third = repo.commit({"a.py": "def f():\n    return 3\n"}, "three")
    git = GitRepo(repo.root)

    assert [r.sha for r in read_history(git, "HEAD", since=first)] == [second, third]
    assert [r.sha for r in read_history(git, "HEAD", known=frozenset({first, second}))] == [third]
    assert list(read_history(git, "HEAD", since=third)) == []
    with pytest.raises(GitError, match="unknown revision"):
        list(read_history(git, "HEAD", since="0" * 40))


def test_a_merged_branch_is_read_parents_first_and_the_merge_adds_no_changes(
    repo: RepoBuilder,
) -> None:
    two = "def f():\n    return 1\n\n\ndef g():\n    return 1\n"
    base = repo.commit({"a.py": two}, "base")
    repo.git("checkout", "--quiet", "-b", "feature")
    feature = repo.commit({"a.py": two.replace("def f():\n    return 1", "def f():\n    return 2")})
    repo.git("checkout", "--quiet", "main")
    main = repo.commit({"b.py": "def h():\n    return 1\n"}, "add h")
    repo.git(
        "merge", "--quiet", "--no-ff", "-m", "Merge pull request #12 from me/feature", "feature"
    )
    merge = repo.git("rev-parse", "HEAD").strip()
    git = GitRepo(repo.root)

    records = {record.sha: record for record in read_history(git, "HEAD")}
    order = list(records)

    assert set(order) == {base, feature, main, merge}
    assert order[0] == base
    assert order[-1] == merge
    assert records[feature].files == (("a.py", ("f",)),)
    assert records[main].files == (("b.py", ("h",)),)
    # What the merge brought in belongs to the commits it merged.
    assert records[merge].files == ()
    assert records[merge].pr_number == 12
    # Reading on from one side of the merge yields the other side and the merge itself.
    assert [r.sha for r in read_history(git, "HEAD", since=main)] == [feature, merge]
    assert git.is_ancestor(base, merge)
    assert git.is_ancestor(merge, merge)
    assert not git.is_ancestor(feature, main)
    assert git.reachable(main) == {base, main}


def test_a_renamed_and_edited_file_is_reported_under_its_new_path(repo: RepoBuilder) -> None:
    repo.commit({"shop.py": SHOP}, "add")
    repo.commit(
        {"shop.py": None, "pkg/store.py": SHOP.replace("amount * self.rate", "amount + 1")},
        "move and edit",
    )

    moved = list(read_history(GitRepo(repo.root), "HEAD"))[-1]

    # One entry, under the new name, with only what the edit changed: git matched the two files.
    assert moved.files == (("pkg/store.py", ("Shop.pay",)),)


def test_line_endings_a_missing_final_newline_and_an_unusual_path(repo: RepoBuilder) -> None:
    path = "pkg/café module.py"  # not ASCII, and with a space
    source = (
        "def a():\r\n    return 1\r\n\r\n\r\ndef b():\r\n    return 1"  # CRLF, no final newline
    )
    repo.commit({path: source}, "add")
    repo.commit({path: source[:-1] + "2"}, "edit the last line")

    added, edited = read_history(GitRepo(repo.root), "HEAD")

    assert added.files == ((path, ("a", "b")),)
    assert edited.files == ((path, ("b",)),)


def test_files_that_cannot_be_analysed_are_recorded_without_definitions(repo: RepoBuilder) -> None:
    repo.commit(
        {
            "broken.py": "def f(:\n    return ((\n",
            "blob.py": b"x = 1\n\x00\x01\x02",
            "notes.txt": "hello\n",
            "ok.py": "def f():\n    return 1\n",
        },
        "odd files",
    )

    (record,) = read_history(GitRepo(repo.root), "HEAD")
    files = dict(record.files)

    assert set(files) == {"broken.py", "blob.py", "notes.txt", "ok.py"}
    assert files["blob.py"] == ()
    assert files["notes.txt"] == ()
    assert files["ok.py"] == ("f",)


def test_a_change_of_blank_lines_only_touches_no_definition(repo: RepoBuilder) -> None:
    repo.commit({"a.py": "def f():\n    return 1\n"}, "add")
    repo.commit({"a.py": "def f():\n\n    return 1\n\n\n"}, "space it out")

    spaced = list(read_history(GitRepo(repo.root), "HEAD"))[-1]

    assert spaced.files == (("a.py", ()),)


def test_a_definition_that_only_moved_is_not_counted_as_changed(repo: RepoBuilder) -> None:
    def function(name: str) -> str:
        return f"def {name}():\n    value = '{name}'\n    return value\n"

    def module(*names: str) -> str:
        return "\n\n".join(function(name) for name in names)

    repo.commit({"a.py": module("first", "second", "third")}, "add")
    repo.commit({"a.py": module("second", "first", "third")}, "swap two")
    # Found by the random test below: with `kept` between a removed and an added
    # function, git reports `kept` itself as removed and added back.
    repo.commit({"b.py": module("kept", "removed")}, "add another file")
    repo.commit({"b.py": module("added", "kept")}, "replace the neighbour of a function")
    # The same name, but not the same text: that is a change.
    repo.commit({"a.py": module("first", "second", "third").replace("'third'", "3")}, "edit")

    _, swapped, _, replaced, edited = read_history(GitRepo(repo.root), "HEAD")

    assert swapped.files == (("a.py", ()),)
    assert dict(replaced.files) == {"b.py": ("removed", "added")}
    assert set(dict(edited.files)["a.py"]) == {"third"}


def module_source(methods: dict[str, int], functions: dict[str, int]) -> str:
    """A class and some functions. Every non-blank line is unique to its definition."""
    parts = ['class K:\n    kind = "k"\n']
    parts += [
        f'\n    def {name}(self):\n        return "{name} v{version}"\n'
        for name, version in methods.items()
    ]
    parts += [
        f'\n\ndef {name}():\n    return "{name} v{version}"\n'
        for name, version in functions.items()
    ]
    return "".join(parts)


def inserted(items: dict[str, int], index: int, name: str) -> dict[str, int]:
    pairs = list(items.items())
    pairs.insert(index, (name, 0))
    return dict(pairs)


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=st.data())
def test_random_edits_are_attributed_to_exactly_the_definitions_edited(
    data: st.DataObject, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Random commits to a real repository, checked against what each commit was built to change."""
    root: Path = tmp_path_factory.mktemp("random-history")
    repo = RepoBuilder(root)
    groups: dict[str, dict[str, int]] = {"method": {"m0": 0, "m1": 0}, "function": {"f0": 0}}
    repo.commit({"mod.py": module_source(groups["method"], groups["function"])}, "start")
    expected: list[set[str]] = []
    fresh = 0

    for step in range(data.draw(st.integers(1, 4), label="commits")):
        changed: set[str] = set()
        for _ in range(data.draw(st.integers(1, 3), label="edits in the commit")):
            kind = data.draw(st.sampled_from(["method", "function"]), label="kind")
            group = groups[kind]
            # A definition is edited at most once per commit, so the answer stays unambiguous.
            free = [name for name in group if qualified(kind, name) not in changed]
            action = data.draw(st.sampled_from(["edit", "add", "remove"]), label="action")
            if action == "add" or not free:
                fresh += 1
                name = f"{kind[0]}new{fresh}"
                index = data.draw(st.integers(0, len(group)), label="where")
                groups[kind] = inserted(group, index, name)
            else:
                name = data.draw(st.sampled_from(free), label="which")
                if action == "edit":
                    group[name] += 1
                else:
                    del group[name]
            changed.add(qualified(kind, name))
        repo.commit({"mod.py": module_source(groups["method"], groups["function"])}, f"step {step}")
        expected.append(changed)

    records = list(read_history(GitRepo(root), "HEAD"))[1:]

    assert [set(dict(record.files)["mod.py"]) for record in records] == expected


def qualified(kind: str, name: str) -> str:
    return f"K.{name}" if kind == "method" else name


@pytest.mark.parametrize(
    ("subject", "number"),
    [
        ("Fix the timeout (#12)", 12),
        ("Fix the timeout (#12)  ", 12),
        ("Backport (#7) to the old branch (#12)", 12),
        ("Merge pull request #34 from someone/branch", 34),
        ("Fix #5 in the parser", None),
        ("Mention (#5) in the middle", None),
        ('Revert "Fix the timeout (#12)"', None),
    ],
)
def test_the_pull_request_number_comes_from_the_subject_line(
    subject: str, number: int | None
) -> None:
    record = CommitRecord("a" * 40, "Test", datetime.now(UTC), subject, "", ())

    assert record.pr_number == number


def test_template_boilerplate_is_removed_from_a_description() -> None:
    text = (
        "<!-- Thanks for contributing! -->\r\n# Summary\r\n\r\nFixes the timeout.\r\n\r\n\r\n\r\n"
        "- [x] I added tests\r\n- [ ] I updated the docs\r\n"
    )

    assert clean_body(text) == "# Summary\n\nFixes the timeout."
    assert clean_body("<!-- a\nmultiline\ncomment -->") == ""
    assert clean_body("- a plain list item\n* another") == "- a plain list item\n* another"
    assert clean_body("x" * 5000, limit=10) == "x" * 10


def test_issue_numbers_are_found_as_hashes_and_as_links_to_the_same_repository() -> None:
    text = (
        "Closes #12, refs #7 and #12. See encode/httpcore#648, &#35; and "
        "https://github.com/acme/demo/issues/40 but not "
        "https://github.com/other/repo/pull/41 or page.html#3"
    )

    assert mentioned_numbers(text, ("acme", "demo")) == [12, 7, 40]
    assert mentioned_numbers(text) == [12, 7]
    assert mentioned_numbers("(#9)\n#10: title\ncolour #fff, heading ## 2, C#3") == [9, 10]


def test_a_commit_document_leads_with_the_short_lines() -> None:
    document = commit_document(
        "Add socket options (#2716)",
        "* first try\n* fix lint",
        {"httpx/_transports/default.py": ["HTTPTransport.__init__"], "docs/advanced.md": []},
        pr_title="Add socket options",
        pr_body="<!-- template -->\nLets callers set TCP keepalive.\n- [x] tests",
        issues=["Allow TCP keepalive"],
    )

    assert document.splitlines() == [
        "commit: Add socket options (#2716)",  # the pull request has the same title: not repeated
        "issue: Allow TCP keepalive",
        "changed: HTTPTransport.__init__",
        "files: httpx/_transports/default.py, docs/advanced.md",
        "Lets callers set TCP keepalive.",
        "* first try",
        "* fix lint",
    ]
    renamed = commit_document("Add socket options (#2716)", "", {}, pr_title="Support SO_KEEPALIVE")
    assert renamed.splitlines() == [
        "commit: Add socket options (#2716)",
        "pull request: Support SO_KEEPALIVE",
    ]


def test_a_commit_document_stays_short_however_much_a_commit_changed() -> None:
    files = {f"pkg/module{n}.py": [f"function{n}_{m}" for m in range(5)] for n in range(40)}
    document = commit_document(
        "Reformat everything", "y" * 9000, files, pr_body="z" * 9000, issues=["t"] * 30
    )
    lines = document.splitlines()

    assert sum(line.startswith("issue: ") for line in lines) == 5
    assert lines[6].count(",") == 14  # "changed:" names fifteen definitions
    assert lines[7].count(",") == 9  # "files:" names ten files
    assert len(document) < 3200


def test_rank_fusion_prefers_what_several_lists_agree_on() -> None:
    ranked = fuse_ranks([["a", "b", "c"], ["b", "d"]])

    assert [key for key, _ in ranked] == ["b", "a", "d", "c"]
    assert fuse_ranks([]) == []
    assert fuse_ranks([[], ["a"]]) == [("a", 1 / 61)]


def test_history_search_is_scored_by_the_rank_of_a_commit_that_made_the_change() -> None:
    questions = [
        Question("q1", "fixed", "what fixed it", ("#7",)),
        Question("q2", "added", "what added it", ("abc",)),
    ]
    targets = {"q1": frozenset({"s1"}), "q2": frozenset({"s2"})}

    def search(text: str) -> list[CommitHit]:
        return [CommitHit("s9", 0.9), CommitHit("s1", 0.5)]

    result = evaluate_history(questions, targets, {"fake": search})["fake"]

    assert result.recall == {1: 0.0, 5: 0.5, 10: 0.5}
    assert result.mrr == 0.25
    assert result.recall_by_category == {"fixed": 1.0, "added": 0.0}
    assert result.ranks == {"q1": 2, "q2": None}
    assert render_ranks(questions, {"fake": result}).splitlines() == [
        '{"id": "q1", "category": "fixed", "ranks": {"fake": 2}}',
        '{"id": "q2", "category": "added", "ranks": {"fake": null}}',
    ]


def corpus_repositories() -> list[Path]:
    """Real histories to read: this project's own, plus any named in the environment."""
    roots = [Path(__file__).resolve().parents[1]]
    extra = os.environ.get("CODESEARCH_HISTORY_CORPUS", "")
    return roots + [Path(root) for root in extra.split(os.pathsep) if root]


@pytest.mark.parametrize("root", corpus_repositories(), ids=lambda root: root.name)
def test_the_files_of_every_commit_match_what_git_itself_reports(root: Path) -> None:
    """On a real history, the patch parser must name the same files as `git log --name-only`."""
    try:
        git = GitRepo(root)
        git.resolve("HEAD")
    except GitError:
        pytest.skip(f"{root} is not a git repository with commits")
    listing = subprocess.run(
        [
            *("git", "-c", "core.quotepath=false", "-C", str(root)),
            *("log", "--topo-order", "--reverse", "--find-renames", "--name-only"),
            *("--format=%x1e%H", "HEAD", "--"),
        ],
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8", errors="replace")
    expected: dict[str, set[str]] = {}
    for entry in listing.split("\x1e")[1:]:
        sha, *names = entry.split("\n")
        expected[sha] = {name for name in names if name}

    records = list(read_history(git, "HEAD"))

    assert [record.sha for record in records] == list(expected)
    for record in records:
        if any(name.startswith('"') for name in expected[record.sha]):
            continue  # a path git has to quote; such files are left out on purpose
        assert {path for path, _ in record.files} == expected[record.sha], record.sha
        for _, touched in record.files:
            assert len(set(touched)) == len(touched), record.sha
