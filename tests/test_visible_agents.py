from brain import visible_agents


def row(aid, state='done', t=9900, **kw):
    return dict(id=aid, family='gpt', state=state, lane_id='/lane', last_evidence=t, **kw)


def test_terminal_rollouts_and_dead_pids_never_become_map_nodes():
    rows = [row('codex-old'), row('codex-new', t=9950),
            row('claude:pid:1', state='dead'), row('claude:pid:2', state='dead'),
            row('active', state='working', t=1), row('helper', state='working', parent='active'),
            row('waiting', state='waiting', t=1), row('expired', state='quiet', t=8200),
            row('stale', state='working', stale=True), row('recent', state='quiet')]
    visible = {a['id']: a for a in visible_agents(rows, 10000)}
    assert set(visible) == {'helper', 'expired', 'recent'}
    assert visible['expired']['state'] == 'dormant'
    assert visible['helper']['parent'] is None


def test_recent_boundary_and_removed_parent():
    rows = [row('recent', state='quiet', t=8201, parent='done'), row('done')]
    assert visible_agents(rows, 10000)[0]['parent'] is None
    assert visible_agents(rows, 10001)[0]['state'] == 'dormant'
    assert visible_agents(rows, 15401) == []
    assert rows[0]['parent'] == 'done'


def test_dormancy_fades_then_expires_without_poll_activity():
    agent = row('a', state='waiting', t=100)
    assert visible_agents([agent], 1899)[0]['state'] == 'waiting'
    assert visible_agents([agent], 1900)[0]['decay_opacity'] == 1
    assert 0 < visible_agents([agent], 5000)[0]['decay_opacity'] < 1
    assert visible_agents([agent], 7300) == []
    agent['needs_you'] = True
    assert visible_agents([agent], 10000)[0]['id'] == 'a'
