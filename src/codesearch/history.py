"""Repository history: commits, the definitions they changed, pull requests and issues.

Commits come from git itself. For every commit, the patch says which lines of
which files changed. Each changed file is parsed as it was before and after the
commit, and the lines are mapped to the functions and classes that contain
them. That turns "which commits changed this function?" into a table lookup.

Pull requests and issues come from the GitHub API. A commit is linked to its
pull request through the ``(#123)`` that GitHub puts in the subject line when
it merges one.

Like the index, the history is brought up to date rather than rebuilt: only
commits that are not stored yet are read, and only commits whose searchable
text changed are embedded. It only grows, with one exception: when a branch is
rewritten, the commits that are no longer part of it are dropped.

What is not here: the content of the patches. A commit is found through its
message, its pull request and the names of what it changed, so a change whose
message does not describe it ("Add missing argument") is hard to find by asking
what it did.
"""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from qdrant_client import QdrantClient, models
from sqlalchemy import Engine

from codesearch import github, store
from codesearch.analysis import analyze
from codesearch.domain import Symbol
from codesearch.gitrepo import BlobReader, GitError, GitRepo
from codesearch.indexer import DENSE, SPARSE, Progress, ensure_collection, refresh_term_counts
from codesearch.languages import MARKDOWN, detect_language
from codesearch.lexical import document_vector, tokenize
from codesearch.models import Embedder

_DIFF = re.compile(r"^diff --git a/(.+) b/\1$")
_INDEX = re.compile(r"^index ([0-9a-f]+)\.\.([0-9a-f]+)")
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_SQUASHED = re.compile(r"\(#(\d+)\)\s*$")
_MERGED = re.compile(r"^Merge pull request #(\d+)\b")
# `#123` in prose. Not `owner/repo#123` (another repository), not `&#123;`, not a URL fragment.
_MENTION = re.compile(r"(?<![\w/&#])#(\d+)\b")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_TASK_LINE = re.compile(r"^[ \t]*[-*] \[[ xX]\].*$", re.MULTILINE)

_MAX_FILE_BYTES = 1_000_000
_CACHED_FILES = 4096
_COMMIT_BATCH = 200
_EMBED_BATCH = 32
# How much of a commit goes into its searchable text.
_BODY_LIMIT = 1200
_MAX_PATHS = 10
_MAX_NAMES = 15
_MAX_ISSUES = 5
_MAX_TOUCHED = 200
_NAMESPACE = uuid.UUID("9d1c5a7e-52b3-4f0e-8a4b-2f6d1c0b7e33")
_FILTER_FIELDS = (
    ("repo", models.PayloadSchemaType.KEYWORD),
    ("touched", models.PayloadSchemaType.KEYWORD),
)


@dataclass(slots=True)
class FileChange:
    """What a commit did to one file."""

    path: str = ""
    old_blob: str | None = None
    """The content before the commit; None if the commit created the file."""
    new_blob: str | None = None
    """The content after the commit; None if the commit deleted the file."""
    old_lines: list[int] = field(default_factory=list)
    """Lines the commit removed or replaced, numbered as in the old content."""
    new_lines: list[int] = field(default_factory=list)
    """Lines the commit added or put in their place, numbered as in the new content.

    Blank lines are in neither list. The empty line that comes and goes with a
    method lies inside its class, and would make every added or removed method
    look like an edit to the class itself.
    """


@dataclass(frozen=True, slots=True)
class CommitRecord:
    sha: str
    author: str
    authored_at: datetime
    subject: str
    body: str
    files: tuple[tuple[str, tuple[str, ...]], ...]
    """Every file the commit changed, with the definitions it changed in it."""

    @property
    def pr_number(self) -> int | None:
        """The pull request the commit was merged from, as its subject line states it."""
        match = _SQUASHED.search(self.subject) or _MERGED.match(self.subject)
        return int(match.group(1)) if match else None


@dataclass(frozen=True, slots=True)
class HistoryReport:
    head_sha: str
    commits: int
    """Commits stored after this run."""
    added: int
    """Of those, the ones read in this run."""
    issues: int
    """Issues and pull requests stored after this run."""
    fetched: int
    github: str
    """How reading from GitHub went: "synced", or why it was skipped or stopped."""
    written: int
    """Commits whose searchable text was new or changed, and so was indexed."""
    embedded: int
    seconds: float


def parse_patch(patch: str) -> list[FileChange]:
    """Read a patch made with ``--unified=0 --full-index`` into per-file changes.

    A file whose path git has to quote (it contains a quote, a backslash or a
    control character) is left out.
    """
    changes: list[FileChange] = []
    current: FileChange | None = None
    old_line = new_line = old_left = new_left = 0
    # Not splitlines(): a form feed or a lone carriage return inside a line of
    # code would be taken for a line break.
    for line in patch.split("\n"):
        # The lines of a hunk are counted off first. A removed line that reads
        # `-- a/x` appears in the patch as `--- a/x`, exactly like a file header.
        if current is not None and old_left and line.startswith("-"):
            if line[1:].strip():
                current.old_lines.append(old_line)
            old_line, old_left = old_line + 1, old_left - 1
        elif current is not None and new_left and line.startswith("+"):
            if line[1:].strip():
                current.new_lines.append(new_line)
            new_line, new_left = new_line + 1, new_left - 1
        elif line.startswith("diff --git "):
            same_path = _DIFF.match(line)
            current = FileChange(path=same_path.group(1) if same_path else "")
            changes.append(current)
            old_left = new_left = 0
        elif current is None:
            continue
        elif match := _INDEX.match(line):
            current.old_blob, current.new_blob = (
                None if set(blob) == {"0"} else blob for blob in match.groups()
            )
        elif line.startswith("rename to "):
            current.path = line[len("rename to ") :]
        elif line.startswith("+++ b/"):
            current.path = line[len("+++ b/") :].rstrip("\t")
        elif line.startswith("--- a/") and not current.path:
            current.path = line[len("--- a/") :].rstrip("\t")
        elif match := _HUNK.match(line):
            # `@@ -first,count +first,count @@`; a missing count means one line.
            old_line, old_left, new_line, new_left = (
                int(number) if number is not None else 1 for number in match.groups()
            )
    return [change for change in changes if change.path]


def touched_definitions(symbols: Sequence[Symbol], lines: Sequence[int]) -> list[str]:
    """Qualified names of the definitions that own ``lines``.

    Every line belongs to the innermost definition around it. A change inside
    a method is a change to the method, not to its class: otherwise every edit
    in a large class would count as a change to the class itself.
    """
    if not lines:
        return []
    last = max(lines)
    owner: list[str | None] = [None] * (last + 1)
    # Outer definitions are written first, so the ones inside them overwrite them.
    for symbol in sorted(symbols, key=lambda s: (s.span.start_line, -s.span.end_line)):
        for line in range(symbol.span.start_line, min(symbol.span.end_line, last) + 1):
            owner[line] = symbol.qualname
    touched: dict[str, None] = {}
    for line in lines:
        name = owner[line]
        if name is not None:
            touched.setdefault(name)
    return list(touched)


def read_history(
    git: GitRepo, rev: str, since: str | None = None, known: frozenset[str] = frozenset()
) -> Iterator[CommitRecord]:
    """The commits reachable from ``rev``, parents first, with what each one changed.

    Commits reachable from ``since``, or whose hash is in ``known``, are left out.
    """
    cache: dict[str, _Version] = {}
    with git.blobs() as blobs:
        for entry in git.log_patches(rev, since):
            if entry.sha in known:
                continue
            files = []
            for change in parse_patch(entry.patch):
                names: list[str] = []
                language = detect_language(change.path)
                if language is not None and language != MARKDOWN:
                    # Both sides count. Lines that were only removed exist in the old
                    # content alone, and so does a definition that was deleted outright.
                    sides = [
                        (_version(blobs, blob, language, cache), lines)
                        for blob, lines in (
                            (change.old_blob, change.old_lines),
                            (change.new_blob, change.new_lines),
                        )
                        if blob is not None
                    ]
                    for version, lines in sides:
                        names += touched_definitions(version.symbols, lines)
                    if len(sides) == 2:
                        # A patch shows a definition that only moved as removed in one
                        # place and added in another, and git may show it that way even
                        # when it is its neighbours that came and went. Its text is the
                        # same before and after, so the commit did not change it.
                        (old, _), (new, _) = sides
                        names = [
                            name for name in names if old.texts.get(name) != new.texts.get(name)
                        ]
                files.append((change.path, tuple(dict.fromkeys(names))))
            yield CommitRecord(
                sha=entry.sha,
                author=entry.author,
                authored_at=datetime.fromisoformat(entry.date),
                subject=entry.subject,
                body=entry.body,
                files=tuple(files),
            )


@dataclass(frozen=True, slots=True)
class _Version:
    """The definitions in one version of a file."""

    symbols: tuple[Symbol, ...]
    texts: Mapping[str, tuple[int, ...]]
    """Per qualified name, a hash of the source of each definition that has that name."""


def _version(
    blobs: BlobReader, blob_sha: str, language: str, cache: dict[str, _Version]
) -> _Version:
    # The content after one commit is the content before the next commit to the
    # same file, so nearly every file is asked for twice.
    if blob_sha not in cache:
        if len(cache) >= _CACHED_FILES:
            for stale in list(cache)[: _CACHED_FILES // 2]:
                del cache[stale]
        try:
            source = blobs.read(blob_sha)
        except GitError:
            source = b""  # a shallow or partial clone does not have every old file
        binary = b"\0" in source or len(source) > _MAX_FILE_BYTES
        symbols = () if binary else analyze(source, language).symbols
        texts: dict[str, tuple[int, ...]] = {}
        for symbol in symbols:
            text = source[symbol.span.start_byte : symbol.span.end_byte]
            texts[symbol.qualname] = (*texts.get(symbol.qualname, ()), hash(text))
        cache[blob_sha] = _Version(symbols, texts)
    return cache[blob_sha]


def clean_body(text: str, limit: int = _BODY_LIMIT) -> str:
    """A commit message or a description without what templates leave in it.

    Pull request templates add instructions in HTML comments and a checklist
    that reads the same in every pull request; neither says anything about
    the change.
    """
    text = _HTML_COMMENT.sub("", text.replace("\r\n", "\n"))
    text = _TASK_LINE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()[:limit]


def mentioned_numbers(text: str, repository: tuple[str, str] | None = None) -> list[int]:
    """Issue and pull request numbers a text refers to, as ``#123`` or as a link."""
    numbers = [int(number) for number in _MENTION.findall(text)]
    if repository is not None:
        owner, name = (re.escape(part) for part in repository)
        link = rf"github\.com/{owner}/{name}/(?:issues|pull)/(\d+)"
        numbers += [int(number) for number in re.findall(link, text)]
    return list(dict.fromkeys(numbers))


def commit_document(
    subject: str,
    body: str,
    files: Mapping[str, Sequence[str]],
    *,
    pr_title: str | None = None,
    pr_body: str | None = None,
    issues: Sequence[str] = (),
) -> str:
    """What is embedded and keyword-indexed for a commit.

    The short, dense lines come first: the reranker reads only the beginning
    of a long text.
    """
    lines = [f"commit: {subject}"]
    if pr_title and pr_title.strip() != _SQUASHED.sub("", subject).strip():
        lines.append(f"pull request: {pr_title.strip()}")
    lines += [f"issue: {title.strip()}" for title in issues[:_MAX_ISSUES]]
    names = list(dict.fromkeys(name for touched in files.values() for name in touched))
    if names:
        lines.append("changed: " + ", ".join(names[:_MAX_NAMES]))
    if files:
        lines.append("files: " + ", ".join(list(files)[:_MAX_PATHS]))
    for text in (pr_body or "", body):
        cleaned = clean_body(text)
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def update_history(
    repo_path: Path,
    rev: str,
    repo_name: str,
    *,
    embedder: Embedder,
    engine: Engine,
    qdrant: QdrantClient,
    collection: str,
    use_github: bool = True,
    token: str | None = None,
    full: bool = False,
    echo: Callable[[str], None] = lambda message: None,
    get: github.Get = github.http_get,
    wait_for_lock: bool = False,
    progress: Progress | None = None,
) -> HistoryReport:
    """Bring the stored history of ``repo_name`` up to ``rev``.

    Reads the commits that are not stored yet, the issues and pull requests
    that changed on GitHub since the last run, and indexes for search every
    commit whose text is new or different. ``full`` reads all commits again.
    ``progress`` is told each stage as it goes, with how far along it is.

    One process at a time does this for a repository; see `index_repository`.
    """
    with store.repo_lock(engine, f"history:{repo_name}", wait=wait_for_lock):
        return _update(
            repo_path,
            rev,
            repo_name,
            embedder,
            engine,
            qdrant,
            collection,
            use_github,
            token,
            full,
            echo,
            get,
            progress or _quiet,
        )


def _quiet(stage: str, done: int, total: int | None) -> None:
    return None


def point_id(repo_name: str, sha: str) -> str:
    """The id of a commit's point in the search index: the same commit, the same point."""
    return str(uuid.uuid5(_NAMESPACE, f"{repo_name}:{sha}"))


def _update(
    repo_path: Path,
    rev: str,
    repo_name: str,
    embedder: Embedder,
    engine: Engine,
    qdrant: QdrantClient,
    collection: str,
    use_github: bool,
    token: str | None,
    full: bool,
    echo: Callable[[str], None],
    get: github.Get,
    progress: Progress,
) -> HistoryReport:
    started = time.perf_counter()
    git = GitRepo(repo_path)
    head = git.resolve(rev)
    ensure_collection(qdrant, collection, embedder.dimension, _FILTER_FIELDS)
    of_repo = models.Filter(
        must=[models.FieldCondition(key="repo", match=models.MatchValue(value=repo_name))]
    )

    with engine.connect() as connection:
        state = store.history_state(connection, repo_name)
    since = None
    if state is not None and not full:
        since = _common_point(git, state.head_sha, head)
        if since is None:
            # The branch was rewritten (a force push, a rebase): the commit the last
            # run stopped at is not in this history. Whatever is stored but no
            # longer reachable never happened, as far as this history goes.
            _drop_unreachable(git, head, repo_name, engine, qdrant, collection)
    if full or (state is not None and state.embedding_model != embedder.name):
        with engine.begin() as connection:
            if full:
                store.delete_commits(connection, repo_name)
            else:
                store.clear_search_texts(connection, repo_name)
        qdrant.delete(collection, points_selector=models.FilterSelector(filter=of_repo))

    added = _read_commits(git, head, since, repo_name, embedder.name, engine, echo, progress)

    repository = github.repository_of(git.remote_url())
    if not use_github:
        outcome, fetched = "skipped", 0
    elif repository is None:
        outcome, fetched = "the origin of the repository is not on GitHub", 0
    else:
        progress("downloading issues and pull requests", 0, None)
        outcome, fetched = _sync_issues(repository, repo_name, token, engine, echo, get, progress)

    written, embedded = _index_commits(
        repo_name, repository, embedder, engine, qdrant, collection, echo, progress
    )
    with engine.connect() as connection:
        commits = len(store.commit_shas(connection, repo_name))
        issues = store.count_issues(connection, repo_name)
    return HistoryReport(
        head_sha=head,
        commits=commits,
        added=added,
        issues=issues,
        fetched=fetched,
        github=outcome,
        written=written,
        embedded=embedded,
        seconds=time.perf_counter() - started,
    )


def _common_point(git: GitRepo, stored_head: str, head: str) -> str | None:
    """The stored head, if the new head continues from it or lies behind it; else None."""
    try:
        stored = git.resolve(stored_head)
    except GitError:
        return None  # the commit no longer exists in the repository
    related = git.is_ancestor(stored, head) or git.is_ancestor(head, stored)
    return stored if related else None


def _drop_unreachable(
    git: GitRepo,
    head: str,
    repo_name: str,
    engine: Engine,
    qdrant: QdrantClient,
    collection: str,
) -> None:
    with engine.connect() as connection:
        orphans = sorted(store.commit_shas(connection, repo_name) - git.reachable(head))
    if not orphans:
        return
    with engine.begin() as connection:
        store.delete_commit_shas(connection, repo_name, orphans)
    qdrant.delete(
        collection,
        points_selector=models.PointIdsList(points=[point_id(repo_name, sha) for sha in orphans]),
    )


def _read_commits(
    git: GitRepo,
    head: str,
    since: str | None,
    repo_name: str,
    model: str,
    engine: Engine,
    echo: Callable[[str], None],
    progress: Progress = _quiet,
) -> int:
    with engine.connect() as connection:
        known = store.commit_shas(connection, repo_name)
        first = position = store.next_commit_position(connection, repo_name)
    # Commits stored by a run that stopped are in the count, and passed over quickly.
    total = git.count_commits(head, since)
    progress("reading commits", 0, total)
    commits: list[store.Row] = []
    changes: list[store.Row] = []

    def flush() -> None:
        # Stored a batch at a time: an interrupted run keeps what it has read,
        # and the next one passes over those commits.
        with engine.begin() as connection:
            store.add_commits(connection, commits, changes)
        commits.clear()
        changes.clear()

    for record in read_history(git, head, since, known):
        key = {"repo": repo_name, "sha": record.sha}
        commits.append(
            {
                **key,
                "position": position,
                "authored_at": record.authored_at,
                "author": record.author,
                "subject": record.subject,
                "body": record.body,
                "pr_number": record.pr_number,
            }
        )
        for path, names in record.files:
            changes.append({**key, "path": path, "qualname": None})
            changes.extend({**key, "path": path, "qualname": name} for name in names)
        position += 1
        if len(commits) == _COMMIT_BATCH:
            flush()
            echo(f"read {position - first} commits")
        if (position - first) % 25 == 0:
            progress("reading commits", min(position - first, total), total)
    flush()
    progress("reading commits", total, total)
    with engine.begin() as connection:
        store.save_history_head(connection, repo_name, head, model)
    return position - first


def _sync_issues(
    repository: tuple[str, str],
    repo_name: str,
    token: str | None,
    engine: Engine,
    echo: Callable[[str], None],
    get: github.Get,
    progress: Progress = _quiet,
) -> tuple[str, int]:
    """Download what changed on GitHub; returns how it went and how many items arrived."""
    with engine.connect() as connection:
        since = store.latest_issue_update(connection, repo_name)
    fetched = 0
    try:
        for page in github.issue_pages(*repository, since=since, token=token, get=get):
            # Stored a page at a time, in the order of their last update: if the
            # download stops, the next run continues from the latest one stored.
            with engine.begin() as connection:
                store.upsert_issues(connection, repo_name, page)
            fetched += len(page)
            echo(f"fetched {fetched} issues and pull requests")
            progress("downloading issues and pull requests", fetched, None)
    except github.GitHubError as error:
        return f"stopped early ({error}); run again to continue", fetched
    return "synced", fetched


def _index_commits(
    repo_name: str,
    repository: tuple[str, str] | None,
    embedder: Embedder,
    engine: Engine,
    qdrant: QdrantClient,
    collection: str,
    echo: Callable[[str], None],
    progress: Progress = _quiet,
) -> tuple[int, int]:
    """Write to the search index every commit whose text is new or changed."""
    with engine.connect() as connection:
        commits = store.load_commits(connection, repo_name)
        changes = store.load_commit_changes(connection, repo_name)
        titles = store.issue_titles(connection, repo_name)

    documents: dict[str, str] = {}
    links: list[store.Row] = []
    for commit in commits:
        sha, own = commit["sha"], commit["pr_number"]
        # A pull request's text arrives after its commit, and can be edited
        # later, so the text and the links are derived again on every run.
        # The number of a merge says where it came from, which may be a fork: it mentions nothing.
        subject = _MERGED.sub("", commit["subject"])
        if commit["number_from_elsewhere"]:  # nor does `(#3)` on a commit made long after #3
            subject = _SQUASHED.sub("", subject)
        prose = f"{subject}\n{commit['body']}\n{commit['pr_body'] or ''}"
        mentioned = [
            number
            for number in mentioned_numbers(prose, repository)
            if number != own and number in titles
        ]
        documents[sha] = commit_document(
            commit["subject"],
            commit["body"],
            changes.get(sha, {}),
            pr_title=commit["pr_title"],
            pr_body=commit["pr_body"],
            issues=[titles[number] for number in mentioned],
        )
        numbers = ([own] if own is not None else []) + mentioned
        links.extend({"sha": sha, "number": number} for number in numbers)

    stale = [
        commit["sha"] for commit in commits if commit["search_text"] != documents[commit["sha"]]
    ]
    hashes = {sha: hashlib.sha256(documents[sha].encode()).hexdigest() for sha in stale}
    with engine.connect() as connection:
        known = store.known_embeddings(connection, embedder.name, list(hashes.values()))
    text_by_hash = {hashes[sha]: documents[sha] for sha in stale}
    # Shortest first: texts of similar length in a batch waste the least padding.
    missing = sorted(
        (key for key in text_by_hash if key not in known), key=lambda key: len(text_by_hash[key])
    )
    for start in range(0, len(missing), _EMBED_BATCH):
        progress("embedding commits", start, len(missing))
        batch = missing[start : start + _EMBED_BATCH]
        fresh = dict(
            zip(batch, embedder.embed_documents([text_by_hash[key] for key in batch]), strict=True)
        )
        with engine.begin() as connection:
            store.save_embeddings(connection, embedder.name, fresh)
        echo(f"embedded {min(start + _EMBED_BATCH, len(missing))}/{len(missing)} commits")

    pr_numbers = {commit["sha"]: commit["pr_number"] for commit in commits}
    for start in range(0, len(stale), _EMBED_BATCH):
        progress("writing the search index", start, len(stale))
        batch = stale[start : start + _EMBED_BATCH]
        # A batch at a time: the vectors of a long history do not fit in memory at once.
        with engine.connect() as connection:
            vectors = store.load_embeddings(
                connection, embedder.name, [hashes[sha] for sha in batch]
            )
        points = []
        for sha in batch:
            indices, values = document_vector(tokenize(documents[sha], versions=True))
            touched = [name for names in changes.get(sha, {}).values() for name in names]
            points.append(
                models.PointStruct(
                    id=point_id(repo_name, sha),
                    vector={
                        DENSE: vectors[hashes[sha]],
                        SPARSE: models.SparseVector(indices=indices, values=values),
                    },
                    payload={
                        "repo": repo_name,
                        "sha": sha,
                        "pr_number": pr_numbers[sha],
                        "touched": touched[:_MAX_TOUCHED],
                    },
                )
            )
        qdrant.upsert(collection, points=points)
        # Recorded only once the points are in: a run that stops here repeats this batch.
        with engine.begin() as connection:
            store.save_search_texts(connection, repo_name, {sha: documents[sha] for sha in batch})

    with engine.begin() as connection:
        store.replace_commit_issues(connection, repo_name, links)
    # On every run, like the texts above: one that stopped may have changed points already.
    refresh_term_counts(engine, qdrant, collection, "history", repo_name)
    return len(stale), len(missing)
