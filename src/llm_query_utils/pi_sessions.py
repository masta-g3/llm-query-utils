"""Idempotent import of interactive Pi JSONL usage into the shared usage table."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from uuid import UUID, uuid5

from .pi_logging import (
    CONNECT_TIMEOUT, STATEMENT_TIMEOUT_MS, Profile, RecordError,
    _default_connect, _utc_timestamp, record_values,
)
from .usage_db import insert_usage_rows

NAMESPACE = UUID('b575e9f7-f47e-5421-9037-31d414469cfa')
DENY_REPOS = {'llmpedia_workflows'}
BATCH_SIZE = 500


class ProjectResolver:
    def __init__(self, home: Path | None = None):
        self.home = home or Path.home()
        self.profiles: dict[str, str] = {}
        self.cache: dict[str, str] = {}
        for root, dirs, _files in os.walk(self.home / 'Code'):
            dirs[:] = [d for d in dirs if d not in {
                '.git', '.venv', 'node_modules', 'agent-work', '.memory', '.pi',
            }]
            profile = Path(root) / '.pi/usage-logging.json'
            if profile.is_file():
                raw = json.loads(profile.read_text())
                self.profiles[Path(root).name] = raw['project_id']

    def repo_for(self, cwd: str) -> str:
        path = Path(cwd)
        if path.parent.name == '.memory':
            path = path.parent.parent
        parts = path.parts
        for prefix in (self.home / '.local/share/agent-worktrees',):
            if path.is_relative_to(prefix):
                rest = path.relative_to(prefix).parts
                if len(rest) >= 2:
                    return rest[1]
        for i in range(len(parts) - 3):
            if parts[i:i+2] == ('agent-work', 'worktrees'):
                return parts[i+3]
        hub = self.home / '.pi/agent/pi-agent-hub'
        if path.is_relative_to(hub / 'workspaces'):
            return 'pi-agent-hub-workspace'
        if path.is_relative_to(hub / 'worktrees'):
            rest = path.relative_to(hub / 'worktrees').parts
            if len(rest) >= 2:
                return rest[0]
        code = self.home / 'Code'
        if path.is_relative_to(code):
            current = code
            for part in path.relative_to(code).parts:
                current = current / part
                if (current / '.git').exists():
                    return current.name
            return 'no-repo'
        if path in {self.home, self.home / 'Logs'}:
            return 'no-repo'
        if not path.is_relative_to(self.home) and any(path.is_relative_to(prefix) for prefix in (
            '/tmp', '/private/tmp', '/var/folders', '/private/var/folders',
        )):
            return 'scratch'
        return path.name

    def project_for(self, cwd: str) -> str:
        if cwd not in self.cache:
            repo = self.repo_for(cwd)
            self.cache[cwd] = self.profiles.get(repo, repo)
        return self.cache[cwd]


def _entries(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                entry = json.loads(line)
                if not isinstance(entry, dict):
                    raise ValueError('entry must be an object')
            except ValueError as exc:
                print(f'llm-usage: malformed {path}:{number}: {exc}', file=sys.stderr)
                continue
            yield number, entry


def _kb_pipeline_task(message: dict[str, Any]) -> bool:
    content = message.get('content', [])
    text = content if isinstance(content, str) else '\n'.join(
        part.get('text', '') for part in content if isinstance(part, dict)
    )
    return bool(
        re.match(r'\s*<file name="[^"\n]*/pi-tmux-subagents/jobs/[^/"\n]+/task\.md">\s*Task:', text)
        and re.search(r'^- Agent: kb-\S+[ \t]*$', text, re.MULTILINE)
    )


def session_rows(
    path: Path, destination: str, automated: set[str], since: datetime,
    resolver: ProjectResolver,
) -> Iterator[tuple[Any, ...]]:
    entries = _entries(path)
    first = next(entries, None)
    if first is None or first[0] != 1 or first[1].get('type') != 'session':
        print(f'llm-usage: invalid session header: {path}', file=sys.stderr)
        return
    header = first[1]
    sid, cwd = header['id'], header['cwd']
    if sid in automated or resolver.repo_for(cwd) in DENY_REPOS:
        return
    project = resolver.project_for(cwd)
    if project in DENY_REPOS:
        return
    cutoff = max(since, _utc_timestamp(header['timestamp'])) if header.get('parentSession') else since
    first_user = True
    for number, entry in entries:
        if (entry.get('type') == 'custom' and entry.get('customType') == 'llm-usage'
                and isinstance(entry.get('data'), dict) and entry['data'].get('session_id') == sid):
            return  # Ownership is by position, not by the marker's wall clock.
        message = entry.get('message')
        if entry.get('type') == 'message' and isinstance(message, dict) and message.get('role') == 'user' and first_user:
            first_user = False
            if _kb_pipeline_task(message):
                return
        if (entry.get('type') != 'message' or not isinstance(message, dict)
                or message.get('role') != 'assistant' or not isinstance(message.get('usage'), dict)):
            continue
        try:
            timestamp = _utc_timestamp(entry['timestamp'])
            if timestamp < cutoff:
                continue
            record = {
                'id': str(uuid5(NAMESPACE, f"{sid}/{entry['id']}")),
                'tstp': entry['timestamp'], 'model_name': f"{message['provider']}/{message['model']}",
                'process_id': 'interactive', 'session_id': sid, 'usage': message['usage'],
                'event_kind': 'response', 'attribution': 'response_model',
                'requested_model': message['model'], 'destination': destination,
            }
            yield record_values(record, destination, project)
        except (KeyError, RecordError) as exc:
            print(f'llm-usage: malformed usage {path}:{number}: {exc}', file=sys.stderr)


def pending_sessions(root: Path) -> set[str]:
    result = set()
    for path in root.glob('*/*.json'):
        try:
            raw = json.loads(path.read_text())
        except FileNotFoundError:
            continue  # A committed uploader removed this record; the DB query follows.
        # Invalid pending data must stop the import, not risk double counting it.
        result.add(raw['session_id'])
    return result


def state_path(profile: Profile) -> Path:
    return Path.home() / '.local/state/llm-query-utils' / f'pi-sessions-{profile.destination}.json'


@dataclass(frozen=True)
class ImportResult:
    projects: dict[str, dict[str, Any]]
    inserted: int


def import_sessions(
    profile: Profile, since: datetime | None, *, dry_run: bool = False,
    connect: Callable[..., Any] | None = None, now: datetime | None = None,
    batch_size: int = BATCH_SIZE,
) -> ImportResult:
    started = now or datetime.now(timezone.utc)
    state = state_path(profile)
    explicit_since = since is not None
    watermark = json.loads(state.read_text())['watermark'] if state.exists() else None
    scan_since = (datetime.fromisoformat(watermark) - timedelta(hours=2)).timestamp() if watermark and not explicit_since else None
    since = since if explicit_since else (started - timedelta(days=90)).replace(tzinfo=None)
    paths = sorted(p for p in (Path.home()/'.pi/agent/sessions').glob('*/*.jsonl')
                   if p.stat().st_mtime >= (scan_since if scan_since is not None else since.replace(tzinfo=timezone.utc).timestamp()))
    candidates = set()
    for path in paths:
        with path.open() as stream:
            try:
                header = json.loads(stream.readline())
            except ValueError:
                continue  # session_rows reports the malformed header with its path.
        if isinstance(header, dict) and header.get('type') == 'session':
            candidates.add(header['id'])
    automated = pending_sessions(Path.home()/'.local/state/llm-query-utils/pi')
    connection = (connect or _default_connect)(
        **profile.database, connect_timeout=CONNECT_TIMEOUT,
        options=f'-c statement_timeout={STATEMENT_TIMEOUT_MS}',
    )
    projects: dict[str, dict[str, Any]] = {}
    project_sessions: dict[str, set[str]] = {}
    seen = set()
    inserted = 0
    batch = []
    try:
        connection.set_session(readonly=dry_run)
        ids = sorted(candidates)
        with connection.cursor() as cursor:
            for offset in range(0, len(ids), BATCH_SIZE):
                cursor.execute(
                    'SELECT DISTINCT session_id FROM papers.token_usage_logs '
                    "WHERE session_id = ANY(%s) AND process_id IS DISTINCT FROM 'interactive'",
                    (ids[offset:offset+BATCH_SIZE],),
                )
                automated.update(row[0] for row in cursor.fetchall())
        resolver = ProjectResolver()
        for path in paths:
            for row in session_rows(path, profile.destination, automated, since, resolver):
                if row[0] in seen:
                    continue
                seen.add(row[0])
                project = row[13]
                totals = projects.setdefault(project, {'sessions': 0, 'rows': 0, 'tokens': 0,
                                                        'verified_cost': None, 'unverified': 0})
                project_sessions.setdefault(project, set()).add(row[4])
                totals['rows'] += 1
                totals['tokens'] += sum(row[i] or 0 for i in (5, 6, 9, 10))
                if row[15] is None:
                    totals['unverified'] += 1
                else:
                    totals['verified_cost'] = (totals['verified_cost'] or 0) + row[15]
                if not dry_run:
                    batch.append(row)
                    if len(batch) >= batch_size:
                        inserted += insert_usage_rows(connection, batch)
                        connection.commit()
                        batch = []
        if not dry_run:
            if batch:
                inserted += insert_usage_rows(connection, batch)
            connection.commit()
            state.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            temporary = state.with_suffix('.tmp')
            temporary.write_text(json.dumps({'watermark': started.isoformat()}) + '\n')
            temporary.replace(state)
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    for project, totals in projects.items():
        totals['sessions'] = len(project_sessions[project])
    return ImportResult(projects, inserted)


def print_result(result: ImportResult, *, dry_run: bool) -> None:
    print('project\tsessions\trows\ttokens\tverified_cost\tunverified')
    totals = {'sessions': 0, 'rows': 0, 'tokens': 0, 'verified_cost': None, 'unverified': 0}
    for project, values in sorted(result.projects.items()):
        cost = 'unknown' if values['verified_cost'] is None else f"{values['verified_cost']:.6f}"
        print(f"{project}\t{values['sessions']}\t{values['rows']}\t{values['tokens']}\t{cost}\t{values['unverified']}")
        for key in totals:
            if key == 'verified_cost':
                if values[key] is not None:
                    totals[key] = (totals[key] or 0) + values[key]
            else:
                totals[key] += values[key]
    cost = 'unknown' if totals['verified_cost'] is None else f"{totals['verified_cost']:.6f}"
    print(f"TOTAL\t{totals['sessions']}\t{totals['rows']}\t{totals['tokens']}\t{cost}\t{totals['unverified']}")
    print(f"{'Dry run; no rows or watermark written' if dry_run else 'Inserted: ' + str(result.inserted)}")
