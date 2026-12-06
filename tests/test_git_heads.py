"""Git receipts with independent review/main repos and a linked worktree."""
import os
import shutil
import subprocess
import time

import pytest

from collectors.git_heads import GitHeads

pytestmark = pytest.mark.skipif(shutil.which('git') is None, reason='git not installed')
ENV = dict(os.environ, GIT_AUTHOR_NAME='t', GIT_AUTHOR_EMAIL='t@example.invalid',
           GIT_COMMITTER_NAME='t', GIT_COMMITTER_EMAIL='t@example.invalid', GIT_CONFIG_GLOBAL='/dev/null')


def git(path, *args):
    return subprocess.run(['git', '-C', str(path), *args], check=True, capture_output=True, text=True,
                          env=ENV).stdout.strip()


def commit(path, message):
    (path / 'f.txt').write_text(message + str(time.time_ns()))
    git(path, 'add', '-A')
    git(path, 'commit', '-qm', message)
    return git(path, 'rev-parse', 'HEAD')


@pytest.fixture
def repos(tmp_path):
    root = tmp_path / 'repos'
    review, main = root / 'review', root / 'main'
    for repo in (review, main):
        repo.mkdir(parents=True)
        git(repo, 'init', '-q', '-b', 'review' if repo is review else 'main')
        commit(repo, 'init')
    (root / 'worktrees').mkdir()
    git(review, 'worktree', 'add', '-q', '-b', 'wt/alpha', str(root / 'worktrees/alpha'))
    return root


def test_quiet_startup_one_receipt_per_advance(repos):
    heads = GitHeads(repos, interval=0, background=False)
    assert heads.poll(1) == []                                   # quiet baseline
    wt, review, main = repos / 'worktrees/alpha', repos / 'review', repos / 'main'
    sha = commit(wt, 'Terrain streaming step 1')
    [receipt] = heads.poll(2)
    assert (receipt['text'], receipt['level'], receipt['ref']) == (
        'Committed on alpha · Terrain streaming step 1', 'ok', 'wt/alpha')
    assert receipt['new'] == sha and len(receipt['old']) == 40 and receipt['agent_id'] is None
    assert heads.poll(3) == []                                   # repeated polls: nothing new
    # The same commit later observed on a different ref is its own landing.
    git(review, 'merge', '-q', '--ff-only', 'wt/alpha')
    [landed] = heads.poll(4)
    assert landed['text'] == 'Landed on review · Terrain streaming step 1' and landed['new'] == sha
    # Several commits between samples: say how many, name the tip.
    commit(main, 'one')
    commit(main, 'two')
    [both] = heads.poll(5)
    assert both['text'] == 'Landed on main · 2 commits, tip: two' and both['count'] == 2


def test_reset_switch_disappearance_and_rediscovery(repos):
    heads = GitHeads(repos, interval=0, background=False)
    main, wt = repos / 'main', repos / 'worktrees/alpha'
    first = git(main, 'rev-parse', 'HEAD')
    commit(main, 'later')
    heads.poll(1)
    git(main, 'reset', '-q', '--hard', first)                    # backward reset: not a landing
    [reset] = heads.poll(2)
    assert (reset['level'], reset['outcome']) == ('warn', 'Reset on main')
    git(wt, 'checkout', '-q', '-b', 'other')                     # a branch switch re-baselines quietly
    commit(wt, 'on other')
    assert heads.poll(3) == []
    commit(wt, 'second on other')
    assert [r['text'] for r in heads.poll(4)] == ['Committed on alpha · second on other']
    shutil.move(str(wt), str(repos / 'moved-away'))
    heads.discovered = float('-inf')
    assert heads.poll(5) == []
    shutil.move(str(repos / 'moved-away'), str(wt))
    heads.discovered = float('-inf')
    assert heads.poll(6) == []                                   # rediscovered: quiet baseline


def test_failed_probe_keeps_baseline_and_never_blocks(repos):
    calls = []

    def flaky(path, *args, timeout=3):
        calls.append(args[0])
        raise RuntimeError(128)

    heads = GitHeads(repos, interval=0, background=False)
    heads.poll(1)
    baseline = dict(heads.state)
    commit(repos / 'main', 'x')
    heads.git = flaky
    assert heads.poll(2) == [] and heads.state[str(repos / 'main')] == baseline[str(repos / 'main')]
    # Background mode: poll() returns at once even if git hangs.
    slow = GitHeads(repos, interval=0, background=True, git=lambda *a, **k: time.sleep(2) or '')
    start = time.monotonic()
    assert slow.poll(1) == []
    assert time.monotonic() - start < 0.2
