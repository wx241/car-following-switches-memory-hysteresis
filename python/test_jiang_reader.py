"""The tests of jiang_reader.py, on made-up platoons only. Run with
    python -I test_jiang_reader.py
"""
import csv
import hashlib
import math
import pathlib
import struct
import sys
import tempfile
import types
import unittest

import numpy as np
import scipy.stats

sys.dont_write_bytecode = True
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
import jiang_reader as reader  # noqa: E402

DELAY = 10
REST = 6.0


def path_points(length=1500.0, shift=60.0, radius=16.0, back=250.0, start_turn=False):
    """A road that bends sideways by shift metres, then a half circle, then the way back beside it, as points 0.05 m
    apart: their arc length, X and Y. With start_turn a half circle comes before the road as well."""
    y = np.arange(0.0, length, 0.05)
    x = shift / (1.0 + np.exp(-(y - 0.55 * length) / 40.0))
    turn = np.linspace(0.0, math.pi, 400)
    xs = [x, x[-1] + radius * (1 - np.cos(turn))]
    ys = [y, y[-1] + radius * np.sin(turn)]
    down = np.arange(y[-1], y[-1] - back, -0.05)
    xs.append(np.interp(down, y, x) + 2 * radius)
    ys.append(down)
    if start_turn:
        xs = [x[0] - radius * (1 + np.cos(turn))] + xs
        ys = [y[0] - radius * np.sin(turn)] + ys
    X, Y = np.concatenate(xs), np.concatenate(ys)
    arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(X), np.diff(Y)))]
    keep = np.r_[True, np.diff(arc) > 0]
    return arc[keep], X[keep], Y[keep]


def platoon(set_number=1, number=2, reverse=False, noise=0.0, speed=12.0, stop=None, start_turn=False, seed=1):
    """A made-up run. The first car stands for 30 s, drives at a steady speed with one dip, turns and stops. Each car
    repeats the car ahead 1 s later and 6 m behind it. Returns the run and the arc length of every car."""
    arc, px, py = path_points(start_turn=start_turn)
    n_drive = int((arc[-1] - reader.CARS * REST) / speed * 10) + 900
    t = np.arange(300 + n_drive + 60 + reader.CARS * DELAY)
    v = speed * np.clip((t - 300) / 100.0, 0, 1)
    v -= 5.0 * np.exp(-((t - 900) / 60.0) ** 2)
    lead = np.cumsum(v * 0.1) + reader.CARS * REST
    end = arc[-1] - 1.0
    lead = np.minimum(lead, end)
    # The first car brakes at 1.5 m/s^2 to its stop.
    near = np.flatnonzero(lead > end - speed ** 2 / 3.0)
    if len(near):
        k = near[0]
        u = np.arange(len(t) - k) * 0.1
        w = np.minimum(u, speed / 1.5)
        lead[k:] = lead[k] + speed * w - 0.75 * w ** 2
    places = np.column_stack([np.r_[np.full(j * DELAY, lead[0]), lead[:len(lead) - j * DELAY]] - j * REST
                              for j in range(reader.CARS)])
    X, Y = np.interp(places, arc, px), np.interp(places, arc, py)
    if reverse:
        Y = -Y
    V = np.abs(np.gradient(places, 0.1, axis=0)) * 3.6
    rng = np.random.default_rng(seed)
    X, Y = X + rng.normal(0, noise, X.shape) + 5000.0, Y + rng.normal(0, noise, Y.shape) - 9000.0
    frame = np.arange(len(t)) + 700
    return reader.Run(set_number, number, reader.ORDER[set_number], frame, X, Y, Y.copy(), V), places


def sheet_rows(run):
    header = ["time", "count"] + [f"{c}#{q}" for c in run.cars for q in "XYSV"]
    rows = [header]
    for k in range(len(run.frame)):
        row = [0.5, float(run.frame[k])]
        for j in range(len(run.cars)):
            row += [("" if np.isnan(z[k, j]) else float(z[k, j])) for z in (run.X, run.Y, run.S, run.V)]
        rows.append(row)
    return rows


class Sheets(unittest.TestCase):
    def test_a_sheet_gives_back_its_run(self):
        run, _ = platoon()
        run.X[40, 3] = run.Y[40, 3] = np.nan
        back = reader.run_of_rows(sheet_rows(run), 1, 2)
        for name in ("frame", "X", "Y", "S", "V"):
            np.testing.assert_array_equal(getattr(back, name), getattr(run, name))

    def test_bad_sheets_are_refused(self):
        rows = sheet_rows(platoon()[0])[:20]
        swapped = [list(rows[0])] + rows[1:]
        swapped[0][2:6], swapped[0][6:10] = rows[0][6:10], rows[0][2:6]
        skipped = rows[:10] + rows[11:]
        half = [list(r) for r in rows]
        half[5][2] = ""
        text = [list(r) for r in rows]
        text[5][2] = "abc"
        for bad, message in ((swapped, "header"), (skipped, "counter"), (half, "one coordinate"), (text, "number")):
            with self.assertRaisesRegex(reader.Refusal, message):
                reader.run_of_rows(bad, 1, 2)
        with self.assertRaisesRegex(reader.Refusal, "header"):
            reader.run_of_rows(rows, 2, 2)

    def test_the_orders_hold_every_car_once(self):
        for order in reader.ORDER.values():
            self.assertEqual(sorted(order), list(range(1, 26)))
        self.assertEqual([len(s) for s in reader.SET_SPEEDS.values()], [12, 24])


class Places(unittest.TestCase):
    def test_spacing_and_speed_follow_the_bent_road(self):
        for reverse, start_turn in ((False, False), (True, False), (False, True)):
            run, places = platoon(reverse=reverse, start_turn=start_turn)
            placed = reader.place_run(run)
            episodes, _ = reader.episodes_of(placed)
            self.assertEqual(len(episodes), reader.CARS - 1)
            self.assertEqual(placed.direction, -1 if reverse else 1)
            for e in episodes:
                xl, xf, vl, vf = e.columns()
                true = places[e.first:e.last, [e.position - 1, e.position]]
                # The end of a turn before the road is up to 30 degrees off it, over some 8 m.
                clear = true[:, 1] > (16.0 * math.pi + 2.0 if start_turn else 0.0)
                off = np.abs((xl - xf) - (true[:, 0] - true[:, 1]))
                self.assertLess(np.max(off[clear]), 0.02)
                self.assertLess(np.max(off), 0.6)
                speed = (places[e.first + 1:e.last + 1, e.position] - places[e.first - 1:e.last - 1, e.position]) / 0.2
                self.assertLess(np.max(np.abs(vf - speed)[clear]), 0.03)
                self.assertEqual(e.ended_by, reader.FATES[reader.OFF_ROAD])

    def test_the_road_ends_100_m_before_the_turn(self):
        run, places = platoon()
        arc, _, _ = path_points()
        turn = arc[np.argmax(path_points()[2])] - 16.0 * math.pi / 2
        placed = reader.place_run(run)
        last = places[:, 0][placed.kept_road[:, 0]].max()
        # The turn counts from 30 degrees on, which a circle of 16 m reaches after 8.4 m.
        self.assertLess(abs(last - (turn + 8.4 - 100.0)), 3.0)

    def test_a_car_that_starts_in_the_turn_joins_after_it(self):
        run, places = platoon(start_turn=True)
        placed = reader.place_run(run)
        # The half circle is 16 pi m long, and its last 30 degrees are 8.4 m.
        for car in range(reader.CARS):
            first = places[placed.kept_road[:, car], car].min()
            self.assertGreater(first, 16.0 * math.pi - 8.4 - 2.5)
        self.assertGreater((places[0] < 16.0 * math.pi - 8.4).sum(), 3)

    def test_the_episode_starts_10_s_before_the_leader_moves(self):
        run, places = platoon()
        episodes, _ = reader.episodes_of(reader.place_run(run))
        for e in episodes:
            speed = np.gradient(places[:, e.position - 1], 0.1)
            moves = np.flatnonzero(speed > reader.STANDING_SPEED)[0]
            self.assertLessEqual(abs(e.first - 1 - (moves - 100)), 1)

    def test_noise_reaches_the_speed_at_its_gain(self):
        run, _ = platoon(noise=0.003)
        clean, _ = platoon()
        for window, gain in ((3, 7.07), (5, 3.16), (11, 0.95)):
            a, b = reader.place_run(run, window), reader.place_run(clean, window)
            both = a.kept_road & b.kept_road & ~np.isnan(a.speed) & ~np.isnan(b.speed)
            self.assertAlmostEqual(np.std((a.speed - b.speed)[both]) / (gain * 0.003), 1.0, delta=0.05)


class Faults(unittest.TestCase):
    def cut(self, change):
        run, _ = platoon()
        change(run)
        placed = reader.place_run(run)
        episodes, fates = reader.episodes_of(placed)
        return placed, [e for e in episodes if e.position in (5, 6)], fates

    def test_a_missing_fix_ends_an_episode(self):
        def change(run):
            run.X[800, 5] = run.Y[800, 5] = np.nan
        _, found, fates = self.cut(change)
        self.assertEqual([(e.position, e.last) for e in found if e.last < 810], [(5, 799), (6, 799)])
        self.assertEqual([e.first for e in found if e.first > 790], [802, 802])
        self.assertEqual(int(np.sum(fates == reader.NO_FIX)), 2)
        self.assertEqual(found[0].ended_by, "a missing fix")

    def test_a_step_ends_an_episode_and_a_small_one_does_not(self):
        for size, cuts in ((0.05, False), (0.2, True), (5.0, True)):
            def change(run, size=size):
                run.Y[800:, 5] += size
            _, found, fates = self.cut(change)
            self.assertEqual(len(found), 4 if cuts else 2, size)
            self.assertEqual(bool(np.any(fates == reader.FAULTY)), cuts)
            if cuts:
                self.assertEqual([e.last for e in found if e.last < 810], [798, 798])

    def test_a_step_backwards_is_not_a_turn(self):
        def change(run):
            run.Y[700:, 5] -= 40.0
        placed, found, _ = self.cut(change)
        self.assertEqual(len(found), 4)

    def test_a_smooth_return_of_a_receiver_is_a_fault(self):
        # The receiver returns to its place over 1.5 s with no jump that the second difference sees.
        def change(run):
            run.Y[:, 5] += 3.0 * np.clip((815 - np.arange(len(run.frame))) / 15.0, 0.0, 1.0)
        _, found, fates = self.cut(change)
        self.assertTrue(np.all(fates[802:813, 5] == reader.FAULTY))
        self.assertGreaterEqual(min(e.first for e in found if e.first > 700), 814)

        # The recorded speed of car 17 is late, so this rule must not read it.
        def late(run):
            run.V[:, run.cars.index(17)] = 0.0
        run, _ = platoon()
        late(run)
        self.assertFalse(reader.speed_fault(run).any())

    def test_the_largest_departure_from_the_recorded_speed(self):
        # A steady speed far from the dip and the turn.
        run, _ = platoon()
        run.V[600:610, 5] += 0.9 * 3.6
        run.V[620:630, 5] += 1.1 * 3.6
        run.V[640:650, 5] = np.nan
        found = np.flatnonzero(reader.speed_fault(run)[:, 5])
        np.testing.assert_array_equal(found, np.arange(620, 630))

    def test_a_receiver_that_wanders_at_rest_is_marked_and_not_taken_for_a_turn(self):
        def change(run):
            t = np.arange(len(run.frame))
            run.X[:, 5] += np.where(t < 280, 6.0 * np.sin(t / 80.0) ** 2, 6.0 * np.sin(280 / 80.0) ** 2
                                    * np.clip((3000 - t) / 2700.0, 0.0, 1.0))
            run.V[:280, 5] = 0.0
        placed, found, fates = self.cut(change)
        self.assertGreater(placed.wander[5], 5.0)
        self.assertLess(placed.wander[4], 0.01)
        # The pairs still start 10 s before the leader first moves.
        plain = {e.position: e.first for e in self.cut(lambda run: None)[1]}
        self.assertEqual({e.position: e.first for e in found if e.first < 700}, plain)
        self.assertFalse(np.any(fates[:200, 4:6] == reader.OFF_ROAD))
        rows = reader.table_rows(found, {}, {n: {e.pair: 4.0 for e in found} for n in reader.LENGTHS}, "whole",
                                 "nominal")
        # The receiver belongs to the follower of one pair and to the leader of the other.
        self.assertEqual({e.position for e in found}, {5, 6})
        for row in rows:
            self.assertEqual(float(row["largest_wander"]), float(f"{placed.wander[5]:.5f}"))

    def test_a_car_without_a_recorded_speed_is_judged_by_its_positions(self):
        # A slow drift at rest is found, and it is neither a turn nor the first move.
        def drift(run):
            t = np.arange(len(run.frame))
            run.X[:, 5] += 2.0 * np.clip((250 - t) / 250.0, 0.0, 1.0)
            run.V[:, 5] = np.nan
        plain = {e.position: e.first for e in self.cut(lambda run: None)[1]}
        def silent(run):
            run.V[:, 5] = np.nan
        self.assertEqual({e.position: e.first for e in self.cut(silent)[1]}, plain)
        placed, found, fates = self.cut(drift)
        self.assertGreater(placed.wander[5], 1.5)
        self.assertLess(placed.wander[4], 0.01)
        self.assertEqual({e.position: e.first for e in found}, plain)
        self.assertFalse(np.any(fates[:200, 4:6] == reader.OFF_ROAD))

        # After a jump its positions cannot be checked, so the car counts as one without a record.
        def jump(run):
            run.Y[800:, 5] += 5.0
            run.V[:, 5] = np.nan
        placed, found, fates = self.cut(jump)
        self.assertEqual(found, [])
        self.assertTrue(np.all(fates[:, 4:6] == reader.NO_RECORD))

    def test_the_wander_leaves_out_later_rests_and_short_ones(self):
        run, _ = platoon()
        run.V[:] = 40.0
        run.V[100:180, 3] = 0.0
        run.X[100:180, 3] += np.linspace(0.0, 9.0, 80)
        self.assertEqual(reader.wander(run, 3, 5000), 0.0)
        run.V[100:220, 3] = 0.0
        self.assertGreater(reader.wander(run, 3, 5000), 5.0)
        self.assertEqual(reader.wander(run, 3, 100), 0.0)
        # A shift in either direction counts, and one in the last 5 s of a rest does not.
        for axis in ("X", "Y"):
            run, _ = platoon()
            run.V[:] = 40.0
            run.V[100:250, 3] = 0.0
            places = getattr(run, axis)
            places[:, 3] = 0.0
            places[210:, 3] = 9.0
            self.assertLess(reader.wander(run, 3, 5000), 0.01)
            places[150:, 3] = 9.0
            self.assertGreater(reader.wander(run, 3, 5000), 8.9)

    def test_a_creep_before_the_stand_is_not_the_first_move(self):
        # The leader and the follower roll 4 m into place long before the first car departs.
        def change(run):
            roll = 4.0 * np.clip((np.arange(len(run.frame)) - 20) / 70.0, 0.0, 1.0) - 4.0
            for car in (4, 5):
                run.Y[:, car] += roll
                run.V[20:90, car] = 4.0 / 7.0 * 3.6
        plain = {e.position: (e.first, e.leader_moves) for e in self.cut(lambda run: None)[1]}
        placed, found, _ = self.cut(change)
        self.assertEqual({e.position: (e.first, e.leader_moves) for e in found}, plain)
        spells = [s for s in reader.standing_spells(placed) if s.position == 5]
        self.assertEqual([s.at_start for s in spells], [False] * (len(spells) - 1) + [True])

    def test_a_car_without_a_record_forms_no_pair(self):
        def change(run):
            run.X[:, 5] = run.Y[:, 5] = np.nan
        _, found, fates = self.cut(change)
        self.assertEqual(found, [])
        self.assertTrue(np.all(fates[:, 4:6] == reader.NO_RECORD))

    def test_a_missing_end_of_the_last_car_leaves_the_road_whole(self):
        def change(run):
            run.X[700:, 20:] = run.Y[700:, 20:] = np.nan
        placed, found, _ = self.cut(change)
        self.assertEqual(len(found), 2)
        self.assertLess(np.nanmax(np.where(placed.kept_road, placed.away, 0.0)), 0.2)

    def test_every_frame_has_one_fate(self):
        def change(run):
            run.X[800, 5] = run.Y[800, 5] = np.nan
            run.Y[900:, 9] += 1.0
        run, _ = platoon()
        change(run)
        result = reader.compute([run], 4.0)
        kept = sum(e.last - e.first for e in result.episodes)
        self.assertEqual(kept, int(np.sum(result.fates[0] == reader.KEPT)))
        self.assertTrue(np.all((result.fates[0] >= 0) & (result.fates[0] < len(reader.FATES))))


class Marks(unittest.TestCase):
    def test_the_marks_are_the_first_rise_and_the_last_fall_through_the_median(self):
        speed = np.array([0, 0, 4, 9, 10, 12, 8, 11, 13, 10, 5, 0, 0], float)
        # The median of the nine speeds above 0.2 m/s is 10. A fall ends at the last frame at or above it.
        self.assertEqual(reader.cruise_marks(speed, np.ones(13, bool)), (4, 9, 10.0))
        self.assertIsNone(reader.cruise_marks(speed[:6], np.ones(6, bool)))
        self.assertIsNone(reader.cruise_marks(np.zeros(6), np.ones(6, bool)))

    def test_the_departure_follows_the_last_stand_before_the_drive(self):
        speed = np.r_[np.zeros(20), np.full(30, 0.8), np.zeros(200), np.full(80, 1.0), np.full(500, 12.0), np.zeros(50)]
        self.assertEqual(reader.departure_of(speed), 250)
        self.assertEqual(reader.departure_of(speed[250:]), 0)
        self.assertEqual(reader.first_move(speed, 250), 250)
        self.assertEqual(reader.first_move(speed, 0), 250)
        speed[20:80] = 0.8
        self.assertEqual(reader.first_move(speed, 0), 20)
        self.assertEqual(reader.first_move(speed, reader.departure_of(speed)), 250)


class Lengths(unittest.TestCase):
    def test_standing_spacing_and_the_longest_length(self):
        run, _ = platoon()
        run.Y[:, 7] += 1.0
        result = reader.compute([run], 4.0)
        pair = (run.cars[7], run.cars[8])
        self.assertAlmostEqual(result.smallest[pair], 7.0, places=3)
        self.assertAlmostEqual(result.lengths["pair-longest"][pair], 6.5, places=3)
        self.assertEqual([result.lengths[n][pair] for n in reader.LENGTHS[:3]], [4.0, 3.5, 4.5])


class SpacingTests(unittest.TestCase):
    def runs(self, change):
        out = []
        for i, number in enumerate(range(2, 12)):
            run, _ = platoon(number=number, reverse=i % 2 == 1)
            change(run, i, np.random.default_rng([7, i]))
            out.append(run)
        return reader.compute(out, 4.0)

    def test_an_error_fixed_to_the_earth_shows_in_the_sign(self):
        # The receiver of the car in place 7 errs by 0.4 m to the north in every run.
        def change(run, i, rng):
            run.Y[:, 6] += 0.4
        result = self.runs(change)
        signs = reader.alternating_sign(result.spells)
        cars = result.placed[0].run.cars
        self.assertAlmostEqual(signs[(1, (cars[6], cars[7]))][0], 0.4, places=3)
        self.assertAlmostEqual(signs[(1, (cars[5], cars[6]))][0], -0.4, places=3)
        self.assertAlmostEqual(signs[(1, (cars[1], cars[2]))][0], 0.0, places=3)

    def test_errors_of_single_receivers_show_in_the_covariance(self):
        def change(run, i, rng):
            run.Y += rng.normal(0.0, 0.3, reader.CARS)
        value, low, high, count = reader.shared_receivers(self.runs(change).spells)
        self.assertEqual(count, 10 * 23)
        self.assertLess(low, -0.09)
        self.assertGreater(high, -0.09)
        self.assertLess(high, 0.0)

    def spells(self, spacings):
        """Standing spells at the start with the spacings given by set, direction, run, place and pair."""
        return [reader.Spell(types.SimpleNamespace(run=types.SimpleNamespace(set=s, number=n, cars=tuple(range(1, 26))),
                                                   direction=d), p, 0, 60, x, x, True)
                for (s, d, n, p), x in spacings.items()]

    def test_the_statistics_of_the_sign_and_of_the_covariance(self):
        rng = np.random.default_rng(5)
        table = {(1, 1 if n % 2 else -1, n, p): float(x) for n, line in enumerate(rng.normal(6.0, 1.0, (9, 6)), 1)
                 for p, x in enumerate(line, 1)}
        # The standard error is that of half a difference of means with one variance in both directions.
        north, south = ([table[1, d, n, 2] for n in range(1, 10) if (1 if n % 2 else -1) == d] for d in (1, -1))
        test = scipy.stats.ttest_ind(north, south)
        half, error, *counts = reader.alternating_sign(self.spells(table))[(1, (2, 3))]
        self.assertAlmostEqual(half, (np.mean(north) - np.mean(south)) / 2)
        self.assertAlmostEqual(half / error, test.statistic)
        self.assertEqual(counts, [5, 4])
        for apart in (1, 2):
            products = []
            for direction in (1, -1):
                runs = [n for n in range(1, 10) if (1 if n % 2 else -1) == direction]
                for p in range(1, 7 - apart):
                    a, b = ([table[1, direction, n, q] for n in runs] for q in (p, p + apart))
                    products.append((np.cov(a, b)[0, 1], len(runs)))
            value, _, _, count = reader.shared_receivers(self.spells(table), apart)
            self.assertAlmostEqual(value, np.average([v for v, _ in products], weights=[n for _, n in products]))
            self.assertEqual(count, 9 * (6 - apart))

    def test_the_direction_of_travel_does_not_reach_the_covariance(self):
        def change(run, i, rng):
            for car in range(0, reader.CARS, 2):
                run.Y[:, car] += 0.4
        value, low, high, _ = reader.shared_receivers(self.runs(change).spells)
        self.assertLess(abs(value) + abs(low) + abs(high), 1e-6)

    def test_a_slow_drift_of_a_receiver_shows_against_the_recorded_speed(self):
        run, _ = platoon()
        clean = reader.compute([run], 4.0).episodes
        self.assertLess(max(reader.integrated_speed(e)[1] for e in clean if reader.integrated_speed(e)), 0.05)
        run, _ = platoon()
        t = np.arange(len(run.frame))
        run.Y[:, 9] += 1.0 / (1.0 + np.exp(-(t - 1000) / 8.0))
        moved = {e.position: reader.integrated_speed(e) for e in reader.compute([run], 4.0).episodes}
        self.assertGreater(moved[9][1], 0.3)
        self.assertGreater(moved[10][1], 0.3)
        self.assertLess(moved[5][1], 0.05)
        lagging = run.cars.index(17)
        self.assertIsNone(moved[lagging])


class Files(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runs = [platoon(number=2)[0], platoon(set_number=2, number=2, reverse=True)[0]]
        runs[0].X[1000, 5] = runs[0].Y[1000, 5] = np.nan
        cls.result = reader.compute(runs, 4.0)

    def files(self, part, name):
        r = self.result
        return reader.folder_files(r.episodes, r.smallest, r.lengths, part, name, 3)

    def frames(self, data):
        return reader.HEADER.unpack_from(data), np.frombuffer(data, reader.FRAME, offset=reader.HEADER.size)

    def test_the_bytes_of_an_episode(self):
        frames = np.zeros(2, dtype=reader.FRAME)
        frames[0] = (5, 10.0, 1.0, 0.0, 1.5, 6.0, 0.5)
        frames[1] = (6, 10.1, 1.0, 0.15, 1.5, 5.95, 0.5)
        expected = (struct.pack("<6i2f", 3, 2, 1, 14, 5, 2, 4.0, 4.0) + struct.pack("<i6f", 5, 10, 1, 0, 1.5, 6, .5)
                    + struct.pack("<i6f", 6, 10.1, 1, .15, 1.5, 5.95, .5))
        self.assertEqual(reader.episode_bytes(3, 2, 1, 14, frames, 4.0), expected)
        self.assertEqual(len(expected), 32 + 2 * 28)

    def test_the_length_sets_hold_the_same_episodes(self):
        sets = {name: self.files("whole", name) for name in reader.LENGTHS}
        self.assertEqual(len({tuple(f) for f in sets.values()}), 1)
        for file in sets["nominal"]:
            if not file.endswith(".bin"):
                continue
            header, frames = self.frames(sets["nominal"][file])
            for name, step in (("minus-half-metre", 0.5), ("plus-half-metre", -0.5)):
                other_header, other = self.frames(sets[name][file])
                self.assertEqual(header[:6], other_header[:6])
                for field in reader.FRAME.names:
                    if field != "s_obs":
                        np.testing.assert_array_equal(frames[field], other[field])
                self.assertLess(np.max(np.abs(other["s_obs"] - frames["s_obs"] - step)), 1e-5)
            self.assertEqual(frames["x_follower"][0], 0.0)

    def test_a_cruise_file_is_a_piece_of_its_episode(self):
        whole, cruise = self.files("whole", "nominal"), self.files("cruise", "nominal")
        names = [n for n in cruise if n.endswith(".bin")]
        self.assertTrue(names)
        for name in names:
            _, piece = self.frames(cruise[name])
            _, frames = self.frames(whole[name])
            first = int(piece["frame_id"][0] - frames["frame_id"][0])
            self.assertGreaterEqual(first, 0)
            np.testing.assert_array_equal(piece, frames[first:first + len(piece)])
        # The second run is one of three speeds and has no marks.
        lanes = {self.frames(cruise[n])[0][3] for n in names}
        self.assertEqual(lanes, {2})

    def test_the_table_matches_the_files(self):
        files = self.files("whole", "nominal")
        rows = list(csv.DictReader(files[reader.TABLE_FILE].decode().splitlines()))
        self.assertEqual(len(rows), len(files) - 1)
        for row in rows:
            header, frames = self.frames(files[f"episode_{int(row['episode_id']):04d}.bin"])
            self.assertEqual([int(row[k]) for k in ("episode_id", "follower_id", "leader_id", "lane", "start_frame",
                                                    "n_frames")], list(header[:6]))
            self.assertAlmostEqual(float(row["first_gap_nominal"]), frames["s_obs"][0], places=4)
            self.assertAlmostEqual(float(row["mean_spacing"]), frames["s_obs"].astype(float).mean(), places=3)
            self.assertEqual(int(row["three_speed_run"]), int(header[3] == 14))
        self.assertEqual({int(r["lane"]) for r in rows}, {2, 14})

    def test_a_folder_is_written_with_its_checksums(self):
        files = self.files("whole", "nominal")
        with tempfile.TemporaryDirectory() as root:
            folder = pathlib.Path(root) / "a"
            reader.write_folder(folder, files)
            lines = (folder / reader.SUMS_FILE).read_text().splitlines()
            self.assertEqual(len(lines), len(files))
            for line in lines:
                digest, name = line.split("  ")
                self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), digest)
            with self.assertRaises(OSError):
                reader.write_folder(folder, files)

    def test_the_checks_see_a_changed_frame(self):
        e = self.result.episodes[0]
        frames = reader.frames_of(e, 4.0)
        reader.check_frames(frames, 4.0, 3, "it")
        for field, message in (("s_obs", "gap"), ("dv_obs", "difference"), ("v_follower", "difference|slope"),
                               ("frame_id", "consecutive")):
            bad = frames.copy()
            bad[field][50] += 1
            with self.assertRaisesRegex(reader.CheckFailed, message):
                reader.check_frames(bad, 4.0, 3, "it")

    def test_the_report_is_made(self):
        r = self.result
        lines = reader.report_lines(r.placed, r.episodes, r.fates, r.spells, r.smallest, r.nominal, 3)
        "\n".join(lines).encode("ascii")
        # Every pair stands 6 m apart, so no gap is zero or less at 5.5 m.
        self.assertIn(f"  5.5 m: 0, 0, of {len(r.episodes)}", lines)

    def test_the_report_gives_the_covariance_at_each_distance(self):
        rng, runs = np.random.default_rng(6), [platoon(number=n)[0] for n in (2, 4, 6)]
        for run in runs:
            run.Y += rng.normal(0.0, 0.4, reader.CARS)
        r = reader.compute(runs, 4.0)
        lines = reader.report_lines(r.placed, r.episodes, r.fates, r.spells, r.smallest, r.nominal, 3)
        for apart in range(1, 5):
            value = reader.shared_receivers(r.spells, apart)[0]
            line = next(line for line in lines if line.startswith(f"  {apart} apart: "))
            self.assertTrue(line.startswith(f"  {apart} apart: {value:+.3f} m^2"), line)
        self.assertEqual(len({f"{reader.shared_receivers(r.spells, apart)[0]:+.3f}" for apart in (1, 2)}), 2)

    def test_a_folder_that_appears_before_the_writing_is_kept(self):
        with tempfile.TemporaryDirectory() as root:
            args = types.SimpleNamespace(out_root=root, window=3)
            self.assertEqual(reader.write_all(args, self.result, b""), 3)
            self.assertEqual(list(pathlib.Path(root).iterdir()), [])

    def test_an_output_that_exists_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            (pathlib.Path(root) / "platoon-25-cruise-nominal").mkdir()
            self.assertEqual(reader.main(["--data-dir", root, "--nominal-length", "4", "--out-root", root]), 2)
            arguments = ["--data-dir", root, "--nominal-length", "4", "--out-root", root]
            self.assertEqual(reader.main(arguments), 2)
            self.assertEqual(reader.main(["--data-dir", root, "--nominal-length", "4", "--check-only", "--report",
                                          str(pathlib.Path(root) / "r.txt")]), 2)


if __name__ == "__main__":
    unittest.main()
