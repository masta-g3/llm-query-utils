import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from llm_query_utils import pi_sessions as sessions
from llm_query_utils.pi_logging import Profile

SINCE = datetime(2026, 8, 1)
NOW = datetime(2026, 10, 30, 6, tzinfo=timezone.utc)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    return tmp_path


def message(id='entry-1', timestamp='2026-10-01T01:00:00Z', provider='openai-codex', cost=None):
    # Shape sampled from a real Pi v3 JSONL entry (including numeric message timestamp).
    return {'type': 'message', 'id': id, 'timestamp': timestamp, 'message': {
        'role': 'assistant', 'provider': provider, 'model': 'gpt-5.6-luna',
        'timestamp': 1789864894267,
        'usage': {'input': 11, 'output': 7, 'cacheRead': 5, 'cacheWrite': 3,
                  'reasoning': 2, 'cost': {'total': 0.25} if cost is None else cost}}}


def session(home, entries, *, sid='session-1', cwd='/plain/project', parent=None):
    root = home / '.pi/agent/sessions/cwd'
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'{sid}.jsonl'
    header = {'type': 'session', 'id': sid, 'cwd': cwd, 'timestamp': '2026-10-01T00:00:00Z'}
    if parent:
        header['parentSession'] = parent
    path.write_text('\n'.join(json.dumps(e) if not isinstance(e, str) else e for e in [header, *entries]) + '\n')
    return path


def marker(sid='session-1'):
    return {'type': 'custom', 'customType': 'llm-usage', 'data': {'session_id': sid, 'project_id': 'automated'}}


def rows(path, home, automated=()):
    return list(sessions.session_rows(path, 'destination', set(automated), SINCE,
                                      sessions.ProjectResolver(home)))


def test_rows_contract_stable_ids_and_reported_cost(home):
    path = session(home, [message()])
    row, = rows(path, home)
    assert row == rows(path, home)[0]
    assert row[1:7] == (datetime(2026, 10, 1, 1), 'openai-codex/gpt-5.6-luna',
                        'interactive', 'session-1', 11, 7)
    assert row[9:16] == (3, 5, None, None, 'project', 2, 0.25)


def test_estimated_bridge_and_incomplete_cost(home, monkeypatch):
    import litellm
    monkeypatch.setattr(litellm, 'get_model_info', lambda name: {
        'input_cost_per_token': 1, 'output_cost_per_token': 2,
        'cache_read_input_token_cost': 3, 'cache_creation_input_token_cost': 4})
    bridge = message(provider='claude-bridge', cost={'total': 0})
    path = session(home, [bridge, message('unknown', cost={'input': 0.1})])
    estimated, unknown = rows(path, home)
    assert estimated[15] == 11 + 14 + 15 + 12
    assert unknown[15] is None


def test_marker_history_and_resume_ownership(home):
    path = session(home, [message('before'), marker(), message('after')])
    assert len(rows(path, home)) == 1
    assert rows(path, home, {'session-1'}) == []
    # Import -> logged resume: existing prefix is never deleted; no new interactive IDs appear.
    before = rows(path, home)[0][0]
    with path.open('a') as f:
        f.write(json.dumps(message('later')) + '\n')
    assert [r[0] for r in rows(path, home)] == [before]
    assert rows(path, home, {'session-1'}) == []


def test_fork_copied_marker_and_cutoff(home):
    path = session(home, [marker('parent'), message('copied', '2026-09-30T00:00:00Z'), message('own')],
                   sid='fork', parent='parent.jsonl')
    assert len(rows(path, home)) == 1
    resumed = session(home, [message('old', '2026-07-31T23:59:59Z'), message('new')])
    assert len(rows(resumed, home)) == 1


def test_non_usage_and_malformed_lines_are_reported(home, capsys):
    path = session(home, ['{broken', {'type': 'compaction', 'usage': {'input': 4}},
                          {'type': 'message', 'message': {'role': 'user'}},
                          {'type': 'message', 'message': {'role': 'toolResult'}}, message()])
    assert len(rows(path, home)) == 1
    assert 'malformed' in capsys.readouterr().err


@pytest.mark.parametrize('cwd,expected', [
    ('Code/mdedit/agent-work/worktrees/ticket/mdedit/.memory/id', 'mdedit'),
    ('.local/share/agent-worktrees/ticket/mdedit/src', 'mdedit'),
    ('.pi/agent/pi-agent-hub/workspaces/id', 'pi-agent-hub-workspace'),
    ('elsewhere/plain', 'plain'),
])
def test_historical_paths(home, cwd, expected):
    assert sessions.ProjectResolver(home).project_for(str(home / cwd)) == expected


def test_git_checkout_and_profile_override(home):
    repo = home / 'Code/webdev/homepage'
    (repo / '.git').mkdir(parents=True)
    (repo / 'src').mkdir()
    (repo / '.pi').mkdir()
    (repo / '.pi/usage-logging.json').write_text('{"project_id":"homepage_custom"}')
    resolver = sessions.ProjectResolver(home)
    assert resolver.project_for(str(repo / 'src/no-longer-exists')) == 'homepage_custom'
    assert resolver.project_for(str(home / '.local/share/agent-worktrees/x/homepage/src')) == 'homepage_custom'
    assert resolver.project_for(str(home / 'Code/deleted-repo')) == 'no-repo'


@pytest.mark.parametrize('cwd,expected', [
    ('.pi/agent/pi-agent-hub/worktrees/pi-agent-hub/9ca6a9cf-8a7-metadata-redesign', 'pi-agent-hub'),
    ('.pi/agent/pi-agent-hub/worktrees/pi-session-summary/9ca6a9cf-8a7-metadata-redesign/src', 'pi-session-summary'),
    ('.pi/agent/pi-agent-hub/worktrees/rules/9ca6a9cf-8a7-metadata-redesign/.memory/id', 'rules'),
    ('', 'no-repo'), ('Code', 'no-repo'), ('Code/webdev', 'no-repo'),
    ('Code/agents', 'no-repo'), ('Code/agents/.memory/01a0bbe7-4dfb-7287-8343-b83c7a152844', 'no-repo'),
    ('Logs', 'no-repo'), ('Logs/.memory/id', 'no-repo'), ('.memory/id', 'no-repo'),
    ('Logs/llmpedia', 'llmpedia'),
])
def test_approved_project_labels(home, cwd, expected):
    assert sessions.ProjectResolver(home).project_for(str(home / cwd)) == expected


@pytest.mark.parametrize('cwd', ['/tmp/voice.NwMj', '/private/tmp/hub-closeout.y2I4G1',
                                  '/var/folders/ab/cdef/T/judge011.QABI',
                                  '/private/var/folders/ab/cdef/T/project/.memory/id'])
def test_scratch_labels(home, cwd):
    assert sessions.ProjectResolver(home).project_for(cwd) == 'scratch'


def user(text):
    return {'type': 'message', 'message': {'role': 'user', 'content': [{'type': 'text', 'text': text}]}}


def kb_task(agent='kb-article-integration'):
    return ('<file name="/Users/manager/.pi/agent/pi-tmux-subagents/jobs/child/task.md">\n'
            'Task: Process a staged KB article.\n\nContext:\n'
            f'- Parent session id: parent\n- Child session id: child\n- Agent: {agent}\n</file>')


def test_legacy_kb_children_skipped_but_top_level_and_other_agents_kept(home):
    cwd = str(home / 'Logs/llmpedia')
    child = session(home, [user(kb_task()), message()], cwd=cwd)
    assert rows(child, home) == []
    parent = session(home, [user('Run the KB pipeline'), message(), user(kb_task()), message('later')], cwd=cwd)
    assert len(rows(parent, home)) == 2  # Only the first user message establishes a task.
    other = session(home, [user(kb_task('code-critic')), message()], cwd=cwd)
    assert len(rows(other, home)) == 1
    summary = session(home, [user('Summarize this inert conversation:\n' + kb_task()), message()], cwd=cwd)
    assert len(rows(summary, home)) == 1  # A quoted task is not itself a subagent launch.
    plain = session(home, [user('Agent: kb-article-integration'), message()], cwd=cwd)
    assert len(rows(plain, home)) == 1


def test_deny_list(home):
    (home / 'Code/llmpedia_workflows/.git').mkdir(parents=True)
    path = session(home, [message()], cwd=str(home / 'Code/llmpedia_workflows'))
    assert rows(path, home) == []


class Cursor:
    def __init__(self, connection):
        self.connection = connection
        self.results = []
        self.rowcount = 0

    def __enter__(self): return self
    def __exit__(self, *args): return False

    def execute(self, sql, values):
        self.connection.sql.append(sql)
        if 'DISTINCT session_id' in sql:
            self.results = [(sid,) for sid in self.connection.automated]
        elif sql.startswith('INSERT'):
            ids = set(values[::18])
            self.rowcount = len(ids - self.connection.ids)
            self.connection.ids.update(ids)
        else:
            raise AssertionError(sql)

    def fetchall(self): return self.results


class Connection:
    def __init__(self, automated=(), fail=False):
        self.automated = automated
        self.fail = fail
        self.sql = []
        self.ids = set()
        self.readonly = None
        self.commits = 0

    def cursor(self): return Cursor(self)
    def set_session(self, **kwargs): self.readonly = kwargs['readonly']
    def commit(self):
        if self.fail: raise RuntimeError('commit failed')
        self.commits += 1
    def rollback(self): pass
    def close(self): pass


def profile(home):
    return Profile('importer', home/'profile', home/'.env', 'papers.token_usage_logs', {},
                   home/'.local/state/llm-query-utils/pi/importer', 'destination')


def test_spool_read_before_history_and_history_has_no_time_bound(home):
    session(home, [message()], sid='pending')
    session(home, [message(), marker('legacy')], sid='legacy')
    spool = home/'.local/state/llm-query-utils/pi/project'
    spool.mkdir(parents=True)
    (spool/'record.json').write_text('{"session_id":"pending"}')
    db = Connection(automated={'legacy'})
    def connect(**kwargs):
        # If moved to the DB while the spool is being flushed, the earlier read still owns it.
        (spool/'record.json').unlink()
        return db
    result = sessions.import_sessions(profile(home), SINCE, dry_run=True, connect=connect, now=NOW)
    assert not result.projects
    assert db.readonly is True
    assert all('tstp' not in sql for sql in db.sql)


def test_dry_run_summary_and_watermark(home):
    session(home, [message(), message('unknown', cost={})])
    state = sessions.state_path(profile(home))
    state.parent.mkdir(parents=True)
    state.write_text('{"watermark":"2026-09-30T00:00:00Z"}')
    before = state.read_bytes()
    db = Connection()
    result = sessions.import_sessions(profile(home), SINCE, dry_run=True, connect=lambda **kw: db, now=NOW)
    assert result.projects['project'] == {'sessions': 1, 'rows': 2, 'tokens': 52,
                                          'verified_cost': 0.25, 'unverified': 1}
    assert state.read_bytes() == before
    assert not any(sql.startswith('INSERT') for sql in db.sql)


def test_success_and_rerun_and_failure_watermark(home):
    session(home, [message(), message('two')])
    p = profile(home)
    db = Connection()
    result = sessions.import_sessions(p, SINCE, connect=lambda **kw: db, now=NOW, batch_size=1)
    assert result.inserted == 2
    assert json.loads(sessions.state_path(p).read_text())['watermark'] == NOW.isoformat()
    assert sessions.import_sessions(p, SINCE, connect=lambda **kw: db, now=NOW).inserted == 0
    before = sessions.state_path(p).read_bytes()
    with pytest.raises(RuntimeError, match='commit failed'):
        sessions.import_sessions(p, SINCE, connect=lambda **kw: Connection(fail=True), now=NOW)
    assert sessions.state_path(p).read_bytes() == before


def test_overlap_uses_scan_start_not_end(home):
    import os
    old = session(home, [message()], sid='old')
    recent = session(home, [message()], sid='recent')
    os.utime(old, (NOW.timestamp()-3*3600,)*2)
    os.utime(recent, (NOW.timestamp()-3600,)*2)
    p = profile(home)
    state = sessions.state_path(p)
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({'watermark': NOW.isoformat()}))
    result = sessions.import_sessions(p, None, dry_run=True, connect=lambda **kw: Connection(), now=NOW)
    assert result.projects['project']['sessions'] == 1


def test_cli_dry_run_dispatch(monkeypatch, capsys):
    from llm_query_utils import pi_logging
    monkeypatch.setattr('sys.argv', ['llm-usage', 'import-sessions', '--config', 'profile',
                                    '--since', '2026-08-01', '--dry-run'])
    monkeypatch.setattr(pi_logging, 'load_profile', lambda p: p)
    calls = []
    def run(p, since, **kwargs):
        calls.append((p, since, kwargs))
        return sessions.ImportResult({}, 0)
    monkeypatch.setattr(sessions, 'import_sessions', run)
    assert pi_logging.usage_main() == 0
    assert calls == [('profile', SINCE, {'dry_run': True})]
    assert 'TOTAL' in capsys.readouterr().out
