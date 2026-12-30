import glob
import itertools

import numpy as np
import pytest

from baselines.auction import CBBAPolicy, make_policy
from baselines.auction.cbba import NONE, CBBAAgent, consensus_masks
from baselines.auction.common import manhattan, scan_waypoints, step_towards
from sim.comms import Channel
from sim.weed_env import MOVES, STAY, WeedEnv, WeedEnvConfig

METHODS = ["independent_nearest", "sequential_auction", "cbba"]
CHANNELS = [
    ("bernoulli", {"p": 0.0}),
    ("bernoulli", {"p": 0.1}),
    ("bernoulli", {"p": 0.25}),
    ("bernoulli", {"p": 0.5}),
    ("gilbert_elliott", {"mean_loss": 0.25}),
    ("gilbert_elliott", {"mean_loss": 0.5}),
]
GRIDS = sorted(glob.glob("data/grids_64/*.npy"))


def make_env(seed=0, **overrides):
    settings = dict(
        grid_size=16, weed_density=0.15, max_steps=600, drone_battery=600, robot_battery=600
    )
    settings.update(overrides)
    env = WeedEnv(WeedEnvConfig(**settings))
    env.reset(seed=seed)
    return env


def run(env, policy, on_step=None):
    policy.reset(env)
    infos = {}
    while env.agents:
        actions = policy.act()
        if on_step is not None:
            on_step(env, policy, actions)
        *_, infos = env.step(actions)
    return infos["robot_0"]["episode"]


# ---------------------------------------------------------------- ortak parçalar
@pytest.mark.parametrize("target", [(0, 0), (5, 5), (2, 7), (9, 4)])
def test_step_towards_reaches_target_on_a_shortest_path(target):
    position, steps = (4, 4), 0
    while position != target:
        position = tuple(int(v) for v in np.array(position) + MOVES[step_towards(position, target)])
        steps += 1
    assert steps == manhattan((4, 4), target)
    assert step_towards(target, target) == STAY


@pytest.mark.parametrize("rows,width,radius", [((0, 32), 64, 2), ((32, 64), 64, 2), ((0, 7), 9, 1), ((3, 5), 6, 2)])
def test_scan_route_covers_the_whole_band(rows, width, radius):
    points = scan_waypoints(rows, width, radius, start=(rows[1] - 1, width - 1))
    seen = np.zeros((rows[1] + radius, width), dtype=bool)
    position = points[0]
    for target in points:
        while True:
            r, c = position
            seen[max(0, r - radius) : r + radius + 1, max(0, c - radius) : c + radius + 1] = True
            if position == target:
                break
            position = tuple(int(v) for v in np.array(position) + MOVES[step_towards(position, target)])
    assert seen[rows[0] : rows[1]].all()


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError):
        make_policy("hungarian")


# ---------------------------------------------------------------- üç yöntem birlikte
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("channel,params", CHANNELS)
def test_all_weeds_are_sprayed_in_every_channel(method, channel, params):
    env = make_env(seed=1, channel=channel, channel_params=params)
    episode = run(env, make_policy(method))
    assert episode["weed_sprayed_ratio"] == 1.0
    # Kusursuz dedektörde ot olmayan hücre ilaçlanmaz
    assert episode["unnecessary_sprays"] == 0


@pytest.mark.parametrize("method", METHODS)
def test_actions_respect_masks_and_battery(method):
    env = make_env(seed=2, robot_battery=30, drone_battery=40, max_steps=100)

    def check(env, policy, actions):
        masks = env.action_masks()
        for agent, action in actions.items():
            index = env.possible_agents.index(agent)
            assert masks[index, action] == 1 or env.battery[index] < 1

    run(env, make_policy(method), check)


@pytest.mark.parametrize("method", METHODS)
def test_same_seed_gives_the_same_episode(method):
    def play(seed):
        env = make_env(seed=seed, channel="gilbert_elliott", channel_params={"mean_loss": 0.5})
        history = []
        run(env, make_policy(method), lambda e, p, a: history.append(tuple(a.values())))
        return history

    assert play(4) == play(4)
    assert play(4) != play(5)


@pytest.mark.parametrize("method", METHODS)
def test_robots_do_nothing_when_no_report_arrives(method):
    """Politikalar gerçek haritaya bakmaz: haber gelmezse robot hedef bilmez."""
    env = make_env(seed=0, channel="bernoulli", channel_params={"p": 1.0}, max_steps=60)

    def check(env, policy, actions):
        assert all(actions[robot] == STAY for robot in env.robots)

    assert run(env, make_policy(method), check)["weeds_sprayed"] == 0


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("method", ["sequential_auction", "cbba"])
def test_runs_on_every_real_field_with_burst_loss(method, grid):
    env = WeedEnv(
        WeedEnvConfig(grid_path=grid, channel="gilbert_elliott", channel_params={"mean_loss": 0.5})
    )
    env.reset(seed=42)
    episode = run(env, make_policy(method))
    assert episode["weeds_sprayed"] > 0
    assert episode["unnecessary_sprays"] == 0


# ---------------------------------------------------------------- sıralı açık artırma
def sequential_setup(**overrides):
    env = make_env(weed_density=0.0, **overrides)
    env.positions[:] = [(0, 0), (15, 15), (5, 0), (5, 10)]
    policy = make_policy("sequential_auction")
    policy.reset(env)
    return env, policy


def test_cheaper_robot_bids_lower():
    _, policy = sequential_setup()
    assert policy.bid(0, (5, 2)) < policy.bid(1, (5, 2))
    assert policy.bid(1, (5, 9)) < policy.bid(0, (5, 9))


def test_low_battery_raises_the_bid_and_can_forbid_it():
    env, policy = sequential_setup()
    full = policy.bid(0, (5, 5))
    env.battery[2] = 60
    assert policy.bid(0, (5, 5)) == pytest.approx(full * 10)
    env.battery[2] = 5  # 5 hareket + 1 ilaçlama gerekiyor
    assert policy.bid(0, (5, 5)) is None


def test_queue_limit_and_duplicates_block_bids():
    _, policy = sequential_setup()
    policy.queues[0] = [(5, 1)]
    assert policy.bid(0, (5, 1)) is None
    policy.max_queue = 5
    policy.queues[0] = [(5, c) for c in range(1, 6)]
    assert policy.bid(0, (5, 8)) is None


def test_item_goes_to_the_nearest_robot():
    env, policy = sequential_setup()
    env.drone_weed[0, 5, 8] = True
    assert policy.robot_targets() == [None, (5, 8)]
    assert policy.auctioneers[0].awarded[(5, 8)][0] == 1


class DropAwards(Channel):
    """Yalnızca ilk ``n`` atama mesajını kaybeder."""

    def __init__(self, n):
        super().__init__()
        self.left = n

    def _loss_mask(self, messages):
        lost = []
        for message in messages:
            is_award = isinstance(message.payload, tuple) and len(message.payload) == 2
            lost.append(is_award and self.left > 0)
            self.left -= lost[-1]
        return np.array(lost)


def test_lost_award_is_noticed_and_reopened():
    env, policy = sequential_setup()
    env.channel = DropAwards(1)
    env.drone_weed[0, 5, 8] = True
    assert policy.robot_targets() == [None, None]  # atama kayboldu
    # Sonraki durum mesajı işi göstermiyor: ot yeniden açılıp atanmalı
    targets = [policy.robot_targets() for _ in range(2)]
    assert targets[-1] == [None, (5, 8)]


def test_award_is_inserted_where_it_costs_least():
    _, policy = sequential_setup()
    policy.queues[0] = [(5, 2), (5, 8)]
    total, place = policy._cheapest_insertion(0, (5, 5))
    assert (total, place) == (8 + 3, 1)  # 8 hareket + 3 ilaçlama
    assert policy.bid(0, (5, 5)) == pytest.approx(1.0)  # yol üstünde: yalnızca ilaçlama


def test_two_drones_do_not_assign_the_same_weed_twice():
    env, policy = sequential_setup()
    env.drone_weed[:, 5, 8] = True
    for _ in range(4):
        policy.robot_targets()
    assert sum((5, 8) in queue for queue in policy.queues) == 1


# ---------------------------------------------------------------- CBBA: karar tablosu
def table_action(i, k, z_k, z_i, y_k, y_i, s_k, s_i):
    """Choi et al. (2009) Tablo I, satır satır (alıcı i, gönderen k)."""
    higher = y_k > y_i or (y_k == y_i and z_k < z_i)
    newer = lambda m: s_k[m] > s_i[m]  # noqa: E731
    if z_k == k:
        if z_i == i:
            return "update" if higher else "leave"
        if z_i in (k, NONE):
            return "update"
        return "update" if newer(z_i) or higher else "leave"
    if z_k == i:
        if z_i in (i, NONE):
            return "leave"
        if z_i == k:
            return "reset"
        return "reset" if newer(z_i) else "leave"
    if z_k == NONE:
        if z_i in (i, NONE):
            return "leave"
        if z_i == k:
            return "update"
        return "update" if newer(z_i) else "leave"
    m = z_k
    if z_i == i:
        return "update" if newer(m) and higher else "leave"
    if z_i == k:
        return "update" if newer(m) else "reset"
    if z_i in (m, NONE):
        return "update" if newer(m) else "leave"
    n = z_i
    if newer(m) and (newer(n) or higher):
        return "update"
    if newer(n) and s_i[m] > s_k[m]:
        return "reset"
    return "leave"


def test_consensus_rules_match_the_table_for_every_combination():
    i, k = 0, 1
    checked = 0
    for z_k, z_i, (y_k, y_i), dm, dn in itertools.product(
        (NONE, 0, 1, 2, 3), (NONE, 0, 1, 2, 3), ((1, 2), (2, 1), (1, 1)), (-1, 0, 1), (-1, 0, 1)
    ):
        s_i = np.array([5, 5, 5, 5])
        s_k = s_i + np.array([0, 0, dm, dn])
        update, reset = consensus_masks(
            i, k,
            np.array([[float(y_i)]]), np.array([[z_i]]), s_i,
            np.array([[float(y_k)]]), np.array([[z_k]]), s_k,
        )
        got = "update" if update[0, 0] else "reset" if reset[0, 0] else "leave"
        assert not (update & reset).any()
        assert got == table_action(i, k, z_k, z_i, y_k, y_i, s_k, s_i), (z_k, z_i, y_k, y_i, dm, dn)
        checked += 1
    assert checked == 5 * 5 * 3 * 9


# ---------------------------------------------------------------- CBBA: paket kurma
def path_value(position, path, step, discount):
    value, time = 0.0, step
    for cell in path:
        time += manhattan(position, cell) + 1
        value += discount**time
        position = cell
    return value


def test_marginal_gain_equals_brute_force():
    rng = np.random.default_rng(0)
    agent = CBBAAgent(0, 2, (20, 20), max_bundle=5, discount=0.9)
    for n in range(5):
        points = rng.permutation(400)[: n + 9]
        cells = np.stack(np.unravel_index(points, (20, 20)), axis=1)
        agent.path = [tuple(int(v) for v in cell) for cell in cells[:n]]
        gains, slots, costs = agent._marginal_gains((3, 3), cells[n:], step=7)
        base = path_value((3, 3), agent.path, 7, 0.9)
        for gain, slot, cost, cell in zip(gains, slots, costs, cells[n:]):
            options = []
            for place in range(n + 1):
                path = agent.path[:place] + [tuple(cell)] + agent.path[place:]
                options.append(path_value((3, 3), path, 7, 0.9) - base)
            assert gain == pytest.approx(max(options))
            path = [(3, 3), *agent.path[:slot], tuple(cell), *agent.path[slot:]]
            travel = sum(manhattan(a, b) for a, b in zip(path, path[1:]))
            assert cost == pytest.approx(travel + n + 1)


def test_bundle_is_limited_known_and_within_battery():
    known = np.random.default_rng(1).random((20, 20)) < 0.2
    agent = CBBAAgent(0, 2, (20, 20), max_bundle=6, discount=0.95)
    agent.build_bundle((10, 10), battery=500, known=known, step=0)
    assert len(agent.path) == len(set(agent.path)) == 6
    assert all(known[cell] for cell in agent.path)
    assert (agent.winners == 0).sum() == 6

    agent.build_bundle((10, 10), battery=7, known=known, step=0)
    stops = [(10, 10), *agent.path]
    assert sum(manhattan(a, b) + 1 for a, b in zip(stops, stops[1:])) <= 7


def exchange(agents, step):
    messages = [agent.message() for agent in agents]
    for agent in agents:
        for message in messages:
            if message.sender != agent.index:
                agent.receive(message, step)


@pytest.mark.parametrize("n_robots", [2, 3, 4])
@pytest.mark.parametrize("seed", range(5))
def test_static_problem_converges_to_conflict_free_assignment(n_robots, seed):
    """İki robot aynı otu almaz ve herkes kazananlar üzerinde anlaşır."""
    rng = np.random.default_rng(seed)
    known = rng.random((24, 24)) < 0.1
    positions = [tuple(int(v) for v in rng.integers(0, 24, 2)) for _ in range(n_robots)]
    agents = [CBBAAgent(j, n_robots, (24, 24), 5, 0.95) for j in range(n_robots)]
    for step in range(20):
        for agent, position in zip(agents, positions):
            agent.build_bundle(position, 500, known, step=0)
        exchange(agents, step)
    cells = [cell for agent in agents for cell in agent.path]
    assert len(cells) == len(set(cells)) == 5 * n_robots
    for agent in agents[1:]:
        np.testing.assert_array_equal(agent.winners, agents[0].winners)


def test_nearer_robot_wins_a_contested_weed():
    known = np.zeros((10, 10), dtype=bool)
    known[5, 5] = True
    far, near = (CBBAAgent(j, 2, (10, 10), 3, 0.95) for j in range(2))
    far.build_bundle((0, 0), 100, known, 0)
    near.build_bundle((5, 4), 100, known, 0)
    assert far.path == near.path == [(5, 5)]  # haberleşmeden önce çakışma
    exchange([far, near], 0)
    assert far.path == [] and near.path == [(5, 5)]
    assert far.winners[5, 5] == near.winners[5, 5] == 1


def test_losing_a_weed_releases_the_later_ones():
    known = np.zeros((1, 12), dtype=bool)
    known[0, [2, 4, 6]] = True
    first, second = (CBBAAgent(j, 2, (1, 12), 3, 0.95) for j in range(2))
    first.build_bundle((0, 0), 100, known, 0)
    assert first.path == [(0, 2), (0, 4), (0, 6)]
    only_middle = np.zeros_like(known)
    only_middle[0, 4] = True
    second.build_bundle((0, 4), 100, only_middle, 0)
    first.receive(second.message(), 0)
    assert first.path == [(0, 2)]
    assert first.winners[0, 6] == NONE


# ---------------------------------------------------------------- CBBA: bölüm içinde
def test_two_robots_never_share_a_target_with_perfect_communication():
    def check(env, policy, actions):
        paths = [set(robot.path) for robot in policy.robots]
        assert not paths[0] & paths[1]

    for seed in range(3):
        run(make_env(seed=seed), CBBAPolicy(), check)


class NoRobotLinks(Channel):
    """Raporlar ulaşır, robotlar arası mesajların tamamı kaybolur."""

    def _loss_mask(self, messages):
        return np.array([m.sender.startswith("robot") for m in messages])


def test_without_robot_messages_conflicts_appear_but_work_continues():
    env = make_env(seed=3)
    env.channel = NoRobotLinks()
    conflicts = []
    episode = run(
        env,
        CBBAPolicy(),
        lambda e, p, a: conflicts.append(bool(set(p.robots[0].path) & set(p.robots[1].path))),
    )
    assert any(conflicts)
    assert episode["weed_sprayed_ratio"] == 1.0


@pytest.mark.parametrize("n_robots", [1, 2, 4])
def test_cbba_messages_go_through_the_env_channel(n_robots):
    env = make_env(seed=0, n_robots=n_robots, max_steps=20)
    episode = run(env, CBBAPolicy())
    reports = 2 * n_robots * (episode["steps"] + 1)
    bids = n_robots * (n_robots - 1) * episode["steps"]
    assert episode["messages_sent"] == reports + bids


def test_cbba_beats_uncoordinated_robots_on_average():
    def steps(method):
        return np.mean([run(make_env(seed=s), make_policy(method))["steps"] for s in range(5)])

    assert steps("cbba") < steps("independent_nearest")


def test_invalid_parameters_are_rejected():
    for params in ({"max_bundle": 0}, {"discount": 1.0}):
        with pytest.raises(ValueError):
            CBBAPolicy(**params)
    with pytest.raises(ValueError):
        make_policy("sequential_auction", max_queue=0)
