"""A GPU with its own memory (x86 hosts). Everything is simulated: no driver call, no process started."""
import os
import random
import subprocess
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from gpuqueue import backend, daemon
from gpuqueue.backend import atomic_json
from gpuqueue.policy import fits, gpu_memory_fits, host_defaults, job_to_stop
from tests.test_crash_gates import CrashGateBase, FakeBackend, FakeTelemetry, request


class Card(FakeTelemetry):
    """A 24 GiB card in a 64 GiB host. held: {cgroup: GiB}; other: GiB in use by no listed process."""
    separate_memory = True
    total_gb, available_gb = 64, 60
    size, other, ok, complete = 24.0, 0.0, True, True

    def __init__(self):
        super().__init__()
        self.held = {}

    def sample(self, groups):
        result = dict(super().sample(groups), total_gb=self.total_gb, available_gb=self.available_gb)
        if not self.ok:
            return dict(result, gpu_ok=False, gpu_error="nvidia-smi failed")
        pids = {pid: group for pid, group in enumerate(self.held, 1000)}
        return dict(result, gpu_pids=pids, gpu_pid_gb={pid: self.held[g] for pid, g in pids.items()},
                    gpu_usable_gb=self.size, gpu_unlisted_gb=self.other, gpu_unlisted_low_gb=self.other,
                    gpu_memory_complete=self.complete)


class OwnCgroupBackend(FakeBackend):
    def start(self, job):
        super().start(job)
        self.units[job["id"]]["ControlGroup"] = "/job-" + job["id"]


class SeparateBase(CrashGateBase):
    def setUp(self):
        super().setUp()
        for p in (patch("gpuqueue.daemon.Telemetry", Card), patch("gpuqueue.daemon.Systemd", OwnCgroupBackend)):
            p.start()
            self.patches.append(p)

    def gpu(self, s, name, gpu_gb, **more):
        return s.handle(request(**dict(dict(name=name, gpu=10, gb=1, cpus=1, gpu_gb=gpu_gb), **more)))

    def outgrown_long_ago(self, s, job):
        s.store.update(s.store.get(job["id"]), gpu_peak_mono=time.monotonic() - 61)

    def hold(self, s, job, gb):
        s.telemetry.held["/job-" + job["id"]] = gb


class SizeHint(SeparateBase):
    def past(self, s, peaks, state="succeeded"):
        for peak in peaks:
            job = self.gpu(s, "train", 20)
            s.store.update(s.store.get(job["id"]), state=state, gpu_peak_gb=peak)

    def test_suggests_a_size_only_after_enough_good_runs(self):
        s = self.scheduler()
        self.past(s, [6, 6.2, 6.1, 5.9])
        self.past(s, [1] * 9, state="failed")
        self.assertNotIn("size_hint", self.gpu(s, "train", 20))
        self.past(s, [6])
        job = self.gpu(s, "train", 20)
        self.assertEqual(job["size_hint"], dict(gpu_gb=7.5, runs=5, highest_gb=6.2))
        self.assertEqual(s.store.get(job["id"])["gpu_gb"], 20)  # a suggestion: the declaration stands
        self.assertNotIn("size_hint", self.gpu(s, "train", 8))
        self.assertNotIn("size_hint", self.gpu(s, "other", 20, argv=["other"]))


class SmallMachine(SeparateBase):
    def test_reserves_scale_with_the_machine(self):
        self.assertEqual([host_defaults(True, 64, n)["reserve_cpus"] for n in (2, 4, 16, 128)], [0.25, 0.5, 2, 2])
        self.assertEqual(host_defaults(True, 64, 8)["max_jobs"], 16)
        for spark in (host_defaults(False, 120, 20), host_defaults(False, 120, 2)):
            self.assertEqual((spark["reserve_cpus"], spark["max_jobs"], spark["reserve_gb"]), (2.0, 4, 12.0))

    def test_a_two_core_machine_works_and_the_default_cpu_limit_fits_it(self):
        real = Card.sample
        with patch.object(Card, "sample", lambda c, groups: dict(real(c, groups), cpus=2)), \
                patch.object(Card, "host", lambda c: dict(total_gb=16, available_gb=14, cpus=2, cpu_busy_percent=0), create=True):
            s = self.scheduler()
            job = self.gpu(s, "a", 5, cpus=None)
            self.assertEqual(job["cpus"], 1.75)

    def test_ten_small_jobs_share_a_big_card(self):
        s = self.scheduler()
        jobs = [self.gpu(s, f"j{i}", 2, cpus=0.5) for i in range(10)]
        for _ in range(12):
            self.tick(s)
        self.assertEqual({s.store.get(j["id"])["state"] for j in jobs}, {"running"})


class ForgottenContext(SeparateBase):
    def start(self, s, *sizes, **more):
        jobs = [self.gpu(s, f"j{i}", gb, **more) for i, gb in enumerate(sizes)]
        for _ in range(len(sizes) + 1):
            self.tick(s)
        return [s.store.get(j["id"])["state"] for j in jobs].count("running")

    def test_four_jobs_that_declare_the_whole_card_do_not_all_start(self):
        self.assertEqual(self.start(self.scheduler(), *[23.5 / 4] * 4), 3)

    def test_a_job_may_still_have_the_whole_card(self):
        self.assertEqual(self.start(self.scheduler(), 23.5), 1)

    def test_proven_sizes_cost_nothing_extra(self):
        for runs, peak, together in ((5, 5.5, 4), (4, 5.5, 3), (5, 5.7, 3)):
            s = self.scheduler()
            s.store.db.execute("DELETE FROM jobs")
            for _ in range(runs):
                done = self.gpu(s, "same", 23.5 / 4)
                s.store.update(s.store.get(done["id"]), state="succeeded", gpu_peak_gb=peak)
            self.assertEqual(self.start(s, *[23.5 / 4] * 4), together, (runs, peak))

    def test_outside_use_eats_the_reserve_first(self):
        job = lambda gb: dict(gpu=1, gpu_gb=gb, gpu_context_gb=0.35)
        for outside, most in ((0, 13.15), (0.4, 12.9), (1, 12.3)):  # beside a 10 GiB job; two contexts of 0.35
            self.assertTrue(gpu_memory_fits(job(most - 0.01), [job(10)], 24, outside, 0.5), outside)
            self.assertFalse(gpu_memory_fits(job(most + 0.01), [job(10)], 24, outside, 0.5), outside)
        self.assertTrue(gpu_memory_fits(job(23), [], 24, 1, 0.5))  # alone


    def test_what_a_job_holds_now_counts_even_before_it_is_its_recorded_peak(self):
        held = dict(gpu=1, gpu_gb=9.65, gpu_peak_gb=10, gpu_seen_gb=10.04)
        self.assertFalse(gpu_memory_fits(dict(gpu=1, gpu_gb=13.48), [held], 24, 0, 0.5))
        self.assertTrue(gpu_memory_fits(dict(gpu=1, gpu_gb=13.45), [held], 24, 0, 0.5))

    def test_paper_and_gate_agree(self):
        rng = random.Random(8)
        for _ in range(20000):
            jobs = [dict(id=i, gpu=1, gb=0, cpus=0, isolation="shared", state="running", gpu_gb=rng.uniform(1, 9),
                         gpu_context_gb=rng.choice([0, 0.35]), gpu_peak_gb=rng.choice([None, rng.uniform(1, 12)]),
                         gpu_seen_gb=rng.choice([None, rng.uniform(1, 12)]))
                    for i in range(rng.randint(1, 5))]
            job, active, out = dict(jobs[0], gpu_peak_gb=None, gpu_seen_gb=None), jobs[1:], rng.choice([0, 0.3, 2])
            paper = dict(gpu_gb=24 - max(0.5, out), gpu_covered=max(0, 0.5 - out))
            self.assertEqual(fits(job, active, paper, 16), gpu_memory_fits(job, active, 24, out, 0.5))


class StopTheTaker(SeparateBase):
    """24 GiB card: a job over its declaration is stopped only when others would miss what they declared."""
    def run_jobs(self, *declared, **more):
        s = self.scheduler()
        jobs = [self.gpu(s, f"j{i}", gb, **more) for i, gb in enumerate(declared)]
        for _ in declared:
            self.tick(s)
        self.assertEqual({s.store.get(j["id"])["state"] for j in jobs}, {"running"})
        return s, jobs

    def states(self, s, jobs):
        for _ in range(3):
            self.tick(s)
        return [s.store.get(j["id"])["state"] for j in jobs]

    def test_the_taker_is_stopped_before_the_honest_job_runs_out(self):
        s, (taker, honest) = self.run_jobs(5, 12)
        self.hold(s, taker, 14); self.hold(s, honest, 2)  # 8 free, 10 still promised
        self.assertEqual(self.states(s, (taker, honest)), ["failed", "running"])
        done = s.store.get(taker["id"])
        self.assertEqual(done["exit_code"], 125)
        self.assertRegex(done["reason"], "held 14.0 GiB .* declared 5, .* 2.0 GiB short .* --gpu-gb 15")
        self.assertNotIn("cancelled_by", done)

    def test_nobody_is_stopped_while_the_others_have_their_room(self):
        s, jobs = self.run_jobs(5, 12)
        self.hold(s, jobs[0], 11.9); self.hold(s, jobs[1], 2)
        self.assertEqual(self.states(s, jobs), ["running", "running"])

    def test_nobody_is_stopped_when_the_others_have_taken_theirs(self):
        s, jobs = self.run_jobs(5, 12)
        self.hold(s, jobs[0], 12); self.hold(s, jobs[1], 12)
        self.assertEqual(self.states(s, jobs), ["running", "running"])

    def test_a_job_alone_may_take_the_card(self):
        s, jobs = self.run_jobs(5)
        self.hold(s, jobs[0], 24)
        self.assertEqual(self.states(s, jobs), ["running"])

    def test_a_little_over_is_an_honest_mistake_and_an_outside_program_is_nobodys_fault(self):
        s, jobs = self.run_jobs(5, 12)
        self.hold(s, jobs[0], 5.7); self.hold(s, jobs[1], 2)
        s.telemetry.other = 12
        self.assertEqual(self.states(s, jobs), ["running", "running"])

    def test_only_the_worst_goes_and_the_rest_is_looked_at_again(self):
        s, jobs = self.run_jobs(4, 4, 10)
        self.hold(s, jobs[0], 7); self.hold(s, jobs[1], 9); self.hold(s, jobs[2], 1)
        self.tick(s); self.tick(s)
        self.assertEqual([s.store.get(j["id"])["state"] for j in jobs], ["running", "stopping", "running"])
        del s.telemetry.held["/job-" + jobs[1]["id"]]
        self.assertEqual(self.states(s, jobs), ["running", "failed", "running"])

    def test_a_job_without_gpu_that_takes_the_card_goes(self):
        s = self.scheduler()
        honest = self.gpu(s, "honest", 20)
        self.tick(s)
        sneaky = self.gpu(s, "sneaky", 0, gpu=0)
        self.tick(s)
        self.hold(s, sneaky, 8); self.hold(s, honest, 1)
        self.assertEqual(self.states(s, (sneaky, honest)), ["failed", "running"])

    def test_not_on_an_incomplete_reading_and_not_when_switched_off(self):
        for change in (lambda s: setattr(s.telemetry, "complete", False), lambda s: s.config.update(stop_over_gpu=0)):
            s, jobs = self.run_jobs(5, 12)
            change(s)
            self.hold(s, jobs[0], 14); self.hold(s, jobs[1], 2)
            self.assertEqual(self.states(s, jobs), ["running", "running"])

    def test_one_odd_reading_stops_nobody(self):
        s, jobs = self.run_jobs(5, 12)
        for _ in range(4):
            self.hold(s, jobs[0], 14); self.hold(s, jobs[1], 2); self.tick(s)
            self.hold(s, jobs[1], 12); self.hold(s, jobs[0], 12); self.tick(s)
        self.assertEqual(self.states(s, jobs), ["running", "running"])

    def test_a_job_that_just_ended_keeps_its_result(self):
        for late in (False, True):  # the receipt appears before, or just after, gpuq decided to stop it
            s, jobs = self.run_jobs(5, 12)
            self.hold(s, jobs[0], 14); self.hold(s, jobs[1], 2)
            self.tick(s)
            reconcile = s.reconcile

            def ends_now(receipt=self.home / "jobs" / jobs[0]["id"] / "result.json"):
                active = reconcile()
                atomic_json(receipt, dict(exit_code=0))
                return active
            if late:
                self.tick(s)
                atomic_json(self.home / "jobs" / jobs[0]["id"] / "result.json", dict(exit_code=0))
            else:
                s.reconcile = ends_now
                self.tick(s)
                s.reconcile = reconcile
            self.assertEqual(self.states(s, jobs), ["succeeded", "running"], late)

    def test_its_own_exit_code_stands(self):
        for code, wanted in ((7, 7), (143, 143), (None, 125)):
            s, jobs = self.run_jobs(5, 12)
            self.hold(s, jobs[0], 14); self.hold(s, jobs[1], 2)
            self.tick(s); self.tick(s)
            self.assertEqual(s.store.get(jobs[0]["id"])["state"], "stopping")
            if code is not None:
                atomic_json(self.home / "jobs" / jobs[0]["id"] / "result.json", dict(exit_code=code))
            self.tick(s)
            done = s.store.get(jobs[0]["id"])
            self.assertEqual((done["exit_code"], "stopped by gpuq" in done["reason"]), (wanted, code != 7))

    def test_memory_of_a_job_that_never_stops_is_not_counted_as_coming_back(self):
        jobs = [dict(id=0, state="stopping", gpu=10, gpu_gb=4, gpu_seen_gb=12),
                dict(id=1, state="running", gpu=10, gpu_gb=4, gpu_seen_gb=7), dict(id=2, state="running", gpu=10, gpu_gb=10, gpu_seen_gb=1)]
        self.assertIsNone(job_to_stop(jobs, 24, 0))
        self.assertEqual(job_to_stop([dict(jobs[0], stuck=True)] + jobs[1:], 24, 0)[0]["id"], 1)

    def test_a_large_job_a_little_over_does_not_shield_a_small_taker(self):
        jobs = [dict(id=i, state="running", gpu=10, gpu_gb=d, gpu_seen_gb=n) for i, (d, n) in
                enumerate([(40, 41.5), (1, 2.4), (10, 5)])]
        self.assertEqual(job_to_stop(jobs, 50, 0)[0]["id"], 1)

    def test_no_second_stop_while_the_first_ones_memory_is_on_its_way_back(self):
        jobs = [dict(id=i, state=state, gpu=10, gpu_gb=d, gpu_seen_gb=n) for i, (state, d, n) in
                enumerate([("stopping", 4, 12), ("running", 4, 7), ("running", 10, 1)])]  # 4 free now, 16 soon
        self.assertIsNone(job_to_stop(jobs, 24, 0))
        jobs[0]["state"] = "running"
        self.assertEqual(job_to_stop(jobs, 24, 0)[0]["id"], 0)

    def test_memory_of_an_outside_program_is_not_free(self):
        s, jobs = self.run_jobs(10, 4)
        self.hold(s, jobs[0], 12); self.hold(s, jobs[1], 0)
        s.telemetry.held["/outside"] = 10  # 2 GiB really free, 4 promised
        self.assertEqual(self.states(s, jobs), ["failed", "running"])

    def test_an_undeclared_job_of_an_older_release_switches_the_rule_off(self):
        jobs = [dict(id=0, state="running", gpu=10), dict(id=1, state="running", gpu=10, gpu_gb=1, gpu_seen_gb=5)]
        self.assertIsNone(job_to_stop(jobs, 24, 0))

    def test_random_no_job_inside_its_declaration_is_ever_chosen(self):
        rng = random.Random(4)
        chosen = 0
        for _ in range(20000):
            jobs = [dict(id=i, state="running", gpu=10, gpu_gb=rng.uniform(1, 12), gpu_seen_gb=rng.uniform(0, 16))
                    for i in range(rng.randint(1, 5))]
            found = job_to_stop(jobs, 24, rng.choice([0, 0.4, 5]))
            if found:
                chosen += 1
                self.assertGreater(found[0]["gpu_seen_gb"], found[0]["gpu_gb"] + 0.75)
                self.assertTrue(any(j["gpu_seen_gb"] < j["gpu_gb"] for j in jobs))
        self.assertGreater(chosen, 1000)


class Admission(SeparateBase):
    def test_jobs_that_fit_the_card_start_without_waiting_for_loading(self):
        s = self.scheduler()
        a, b, c = (self.gpu(s, n, 10) for n in "abc")
        for _ in range(3):
            self.tick(s)
        self.assertEqual(s.backend.starts, [a["id"], b["id"]], "20 of 23.5 GiB; a third 10 does not fit")
        self.assertEqual(s.store.get(c["id"])["state"], "queued")

    def test_a_burst_starts_at_once_and_not_one_job_per_poll(self):
        with patch.object(Card, "size", 80.0):
            s = self.scheduler()
            s.config["poll_seconds"] = 30
            self.tick(s)
            s.paused = True
            for i in range(4):
                self.gpu(s, f"j{i}", 10)
            s.paused = False
            self.start_loop(s)
            deadline = time.monotonic() + 5
            while len(s.backend.starts) < 4 and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(len(s.backend.starts), 4)

    def test_host_ram_and_gpu_memory_are_two_budgets(self):
        s = self.scheduler()
        s.telemetry.available_gb = 20
        job = self.gpu(s, "a", 22, gb=8)  # 30 in all: more than the RAM left
        self.tick(s)
        self.assertEqual(s.backend.starts, [job["id"]])
        big = self.gpu(s, "b", 1, gb=10)  # 8 still to come + 10 > 20 - 6.4
        self.tick(s)
        self.assertNotIn(big["id"], s.backend.starts)
        self.assertIn("available RAM", s.store.get(big["id"])["reason"])

    def test_ram_and_gpu_memory_together_may_exceed_the_ram(self):
        s = self.scheduler()
        self.tick(s)
        job = self.gpu(s, "a", 23, gb=40)  # 63 GiB on a host with 57.6 to give
        self.tick(s)
        self.assertEqual(s.backend.starts, [job["id"]])

    def test_a_16_gib_machine_can_run_a_default_job(self):
        with patch.object(Card, "total_gb", 16), patch.object(Card, "available_gb", 15):
            s = self.scheduler()
            self.tick(s)
            job = self.gpu(s, "a", 8, gb=12)
            self.tick(s)
            self.assertEqual(s.backend.starts, [job["id"]])

    def test_more_than_the_card_is_refused_at_submit(self):
        s = self.scheduler()
        self.tick(s)
        with self.assertRaisesRegex(ValueError, "23.50"):
            self.gpu(s, "a", 23.6)
        s.telemetry.other = 0.4  # the 0.5 GiB kept free is there for this
        b = self.gpu(s, "b", 23.5)
        self.tick(s)
        self.assertEqual(s.backend.starts, [b["id"]])

    def test_a_job_that_can_never_start_does_not_block_the_queue(self):
        """A display holds 2 GiB: 23 are accepted (it may go away) but cannot start now."""
        s = self.scheduler()
        s.telemetry.other = 2
        self.tick(s)
        big = self.gpu(s, "big", 23)
        self.tick(s)
        cpu, small = s.handle(request(name="cpu", gb=1)), self.gpu(s, "small", 5)
        for _ in range(3):
            self.tick(s)
        self.assertEqual(set(s.backend.starts), {cpu["id"], small["id"]})
        self.assertIn("2.0 GiB is used outside gpuq", s.store.get(big["id"])["reason"])
        s.handle(dict(op="cancel", id=small["id"]))
        s.telemetry.other = 0
        self.tick(s)
        self.assertIn(big["id"], s.backend.starts)

    def test_a_queued_job_over_a_new_smaller_limit_does_not_block_the_queue(self):
        s = self.scheduler()
        self.tick(s)
        s.paused = True
        big = self.gpu(s, "big", 20)
        s.paused = False
        s.config["reserve_gpu_gb"] = 10
        cpu = s.handle(request(name="cpu", gb=1))
        for _ in range(2):
            self.tick(s)
        self.assertEqual(s.backend.starts, [cpu["id"]])
        self.assertIn("14.00 GiB is the most", s.store.get(big["id"])["reason"])

    def test_a_reserve_larger_than_the_card_still_lets_cpu_jobs_run(self):
        s = self.scheduler()
        s.config["reserve_gpu_gb"] = 30
        self.tick(s)
        cpu = s.handle(request(name="cpu", gb=1))
        self.tick(s)
        self.assertEqual(s.backend.starts, [cpu["id"]])

    def test_without_a_utilisation_shared_jobs_run_and_exclusive_ones_wait(self):
        with patch.object(FakeTelemetry, "sample", lambda self, g, old=FakeTelemetry.sample: dict(old(self, g), gpu_util=None)):
            s = self.scheduler()
            self.tick(s)
            a = self.gpu(s, "a", 5)
            self.tick(s)
            self.assertEqual(s.backend.starts, [a["id"]])
            s.handle(dict(op="cancel", id=a["id"]))
            b = self.gpu(s, "b", 5, isolation="gpu")
            self.tick(s)
            c = s.handle(request(name="c", gb=1))
            self.tick(s)
            self.assertNotIn(b["id"], s.backend.starts)
            self.assertIn("how busy it is", s.store.get(b["id"])["reason"])
            self.assertIn(c["id"], s.backend.starts, "it must not block the queue")

    def test_unreported_job_memory_is_not_taken_for_something_outside(self):
        """No numbers per process: the running job's 6 GiB look unlisted. The big job keeps its place as next."""
        with patch.object(Card, "complete", False):
            s = self.scheduler()
            self.tick(s)
            a = self.gpu(s, "a", 6)
            self.tick(s)
            s.telemetry.other = 6
            big = self.gpu(s, "big", 20)
            self.tick(s)
            small = self.gpu(s, "small", 2, max_seconds=0)
            self.tick(s)
            self.assertEqual((s.backend.starts, s.reserved), ([a["id"]], big["id"]))
            s.handle(dict(op="cancel", id=a["id"]))
            with s.condition:
                s.tick(regular=False)  # the latest reading is from before the end
            self.assertEqual(s.reserved, big["id"])
            s.telemetry.other = 0
            self.tick(s)
            self.assertEqual(s.backend.starts, [a["id"], big["id"]])
            self.assertEqual(s.store.get(small["id"])["state"], "queued")

    def test_a_job_behind_an_outgrown_one_lets_short_jobs_pass(self):
        s = self.scheduler()
        a = self.gpu(s, "a", 5, max_seconds=5000)
        self.tick(s)
        self.hold(s, a, 15)
        self.tick(s)
        b = self.gpu(s, "b", 12)
        cpu = s.handle(request(name="cpu", gb=1))
        self.tick(s)
        self.assertEqual(s.backend.starts, [a["id"], cpu["id"]], "while a may grow")
        self.outgrown_long_ago(s, a)
        self.tick(s)
        cpu2 = s.handle(request(name="cpu2", gb=1))
        for _ in range(2):
            self.tick(s)
        self.assertEqual(s.backend.starts, [a["id"], cpu["id"], cpu2["id"]], "and after")
        self.assertEqual(s.store.get(b["id"])["state"], "queued")

    def test_the_spark_limit_does_not_apply_but_a_user_limit_does(self):
        with patch.object(Card, "size", 96.0):
            s = self.scheduler()
            self.tick(s)
            self.gpu(s, "a", 95)
            self.retire(s)
            atomic_json(self.home / "policy.json", dict(max_job_gpu_gb=90))
            s = self.scheduler()
            self.tick(s)
            with self.assertRaisesRegex(ValueError, "max_job_gpu_gb=90"):
                self.gpu(s, "b", 91)

    def test_a_job_over_its_declaration_counts_with_what_it_holds_and_is_flagged_once(self):
        s = self.scheduler()
        a = self.gpu(s, "a", 8)
        self.tick(s)
        self.hold(s, a, 15)
        b = self.gpu(s, "b", 10)
        for _ in range(3):
            self.tick(s)
        self.outgrown_long_ago(s, a)
        self.tick(s)
        self.assertEqual(s.backend.starts, [a["id"]])
        self.assertIn("reserved resources", s.store.get(b["id"])["reason"])
        record = s.store.get(a["id"])
        self.assertEqual(record["gpu_peak_gb"], 15)
        self.assertEqual(len(record["flags"]), 1)
        self.hold(s, a, 7)  # it may take the 15 again
        self.outgrown_long_ago(s, a)
        self.tick(s)
        self.assertNotIn(b["id"], s.backend.starts)
        self.assertEqual(s.store.get(a["id"])["gpu_peak_gb"], 15)
        s.handle(dict(op="cancel", id=a["id"]))
        s.telemetry.held.clear()
        self.tick(s)
        self.assertIn(b["id"], s.backend.starts)

    def test_no_job_starts_beside_one_that_is_still_outgrowing_its_declaration(self):
        s = self.scheduler()
        a = self.gpu(s, "a", 5)
        self.tick(s)
        self.hold(s, a, 10)  # on its way to 14
        b = self.gpu(s, "b", 12)
        self.tick(s)
        self.assertEqual(s.backend.starts, [a["id"]])
        self.assertIn("may still grow", s.store.get(b["id"])["reason"])
        self.outgrown_long_ago(s, a)
        self.tick(s)
        self.assertIn(b["id"], s.backend.starts)

    def test_waiting_jobs_cost_no_disk_write_while_nothing_changes(self):
        s = self.scheduler()
        self.gpu(s, "a", 23)
        self.tick(s)
        for i in range(50):
            self.gpu(s, f"q{i}", 20)
        self.tick(s)
        writes, update = [], s.store.update
        s.store.update = lambda *a, **k: writes.append(k) or update(*a, **k)
        self.tick(s)
        self.assertLessEqual(len(writes), 2, writes[:4])

    def test_a_cpu_job_that_uses_the_gpu_counts(self):
        s = self.scheduler()
        cpu = s.handle(request(name="cpu", gb=1, cpus=1))
        self.tick(s)
        self.hold(s, cpu, 15)
        b = self.gpu(s, "b", 10)
        self.tick(s)
        self.assertNotIn(b["id"], s.backend.starts)

    def test_memory_of_no_listed_process_counts(self):
        s = self.scheduler()
        s.telemetry.other = 5
        a = self.gpu(s, "a", 20)
        self.tick(s)
        self.assertEqual(s.backend.starts, [])
        self.assertIn("5.0 GiB is used outside", s.store.get(a["id"])["reason"])
        s.telemetry.other = 3
        self.tick(s)
        self.assertEqual(s.backend.starts, [a["id"]])

    def test_without_a_reading_gpu_jobs_are_held_and_cpu_jobs_accepted(self):
        with patch.object(Card, "ok", False), patch("gpuqueue.daemon.SUBMIT_WAIT_SECONDS", 0.1):
            s = self.scheduler()
            self.tick(s)
            with self.assertRaisesRegex(ValueError, "size is unknown"):
                self.gpu(s, "a", 5)
            cpu = s.handle(request(name="cpu", gb=1))
            self.tick(s)
            self.assertEqual(s.backend.starts, [cpu["id"]])
            s.telemetry.ok = True
            self.tick(s)
            a = self.gpu(s, "a", 5)
            s.telemetry.ok = False
            self.tick(s)
            self.assertNotIn(a["id"], s.backend.starts)
            self.assertIn("telemetry", s.store.get(a["id"])["reason"])

    def test_a_job_queued_before_a_restart_waits_for_the_first_reading(self):
        s = self.scheduler()
        a = self.gpu(s, "a", 5)
        self.retire(s)
        with patch.object(Card, "ok", False):
            s = self.scheduler()
            self.tick(s)
            self.assertEqual(s.backend.starts, [])
            s.telemetry.ok = True
            self.tick(s)
            self.assertEqual(s.backend.starts, [a["id"]])

    @patch.object(daemon, "GROWING_SECONDS", 0)  # the count alone must hold
    def test_random_histories_never_fill_the_card(self):
        """Jobs take and give back memory between samples, some more than they declared, and end; memory outside gpuq
        comes and goes. At every start, what the running jobs declared or hold and what is used outside must fit the
        card with the new job in full. And jobs must really have run together."""
        rng, together, fullest, checks = random.Random(7), 0, 0, 0
        for _ in range(8):
            s = self.scheduler()
            s.store.db.execute("PRAGMA synchronous=OFF")
            declared = {}
            for step in range(60):
                jobs = s.store.unfinished()
                if sum(j["state"] == "queued" for j in jobs) < 2:
                    gb = rng.choice([2, 4, 7, 11, 16])
                    declared["/job-" + self.gpu(s, f"j{step}", gb)["id"]] = gb
                running = [j for j in jobs if j["state"] == "running"]
                for j in running:
                    self.hold(s, j, rng.choice([0.3, 0.9, 1, 1.4]) * j["gpu_gb"])
                s.telemetry.other = rng.choice([0, 0, 0.3, 3])
                before = len(s.backend.starts)
                if running and rng.random() < 0.2:
                    gone = rng.choice(running)["id"]
                    s.handle(dict(op="cancel", id=gone))
                    s.telemetry.held.pop("/job-" + gone, None)
                self.tick(s)
                running = [j for j in s.store.unfinished() if j["state"] == "running"]
                worst = sum(j["gpu_gb"] for j in running)
                if len(s.backend.starts) > before:
                    real = sum(max(j["gpu_gb"], s.telemetry.held.get("/job-" + j["id"], 0)) for j in running)
                    self.assertLessEqual(real + s.telemetry.other, 24 + 1e-6)
                    checks += real > worst
                together += len(running) > 1
                fullest = max(fullest, worst)
            for j in s.store.unfinished():
                s.handle(dict(op="cancel", id=j["id"]))
            self.tick(s)
            self.retire(s)
            (self.home / "clean-shutdown").unlink(missing_ok=True)
        self.assertGreater(together, 100)
        self.assertGreater(fullest, 20)
        self.assertGreater(checks, 5, "starts beside a job that holds more than it declared")


class Reading(unittest.TestCase):
    """The two queries and what is made of their output."""
    def reading(self, apps, card, telemetry=None, code=0):
        calls = []

        def run(argv, timeout):
            calls.append(argv)
            text = apps if "compute-apps" in argv[1] else card
            return subprocess.CompletedProcess(argv, code, text, "")
        if telemetry is None:
            with patch.object(backend.platform, "machine", lambda: "x86_64"):
                telemetry = backend.Telemetry()
        with patch.object(backend, "command", run):
            return telemetry.gpu([Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]]), calls, telemetry

    def test_memory_per_process_and_the_order_of_the_queries(self):
        me = os.getpid()
        sample, calls, _ = self.reading(f"{me}, 2048\n4194304999, 512\n", "GPU-1, 7, 3072, 21504\n")
        self.assertTrue(sample["gpu_ok"], sample)
        self.assertEqual(sample["gpu_pid_gb"], {me: 2.0})
        self.assertEqual((sample["gpu_usable_gb"], sample["gpu_unlisted_gb"], sample["external_pids"]), (24.0, 1.0, []))
        self.assertEqual([c[1].split("=")[0] for c in calls], ["--query-compute-apps", "--query-gpu"])

    def test_the_larger_of_two_unlisted_values_counts(self):
        me = os.getpid()
        _, _, t = self.reading(f"{me}, 1024", "GPU-1, 0, 2048, 22528")
        sample, _, _ = self.reading(f"{me}, 9999", "GPU-1, 0, 2048, 22528", t)
        self.assertEqual(sample["gpu_unlisted_gb"], 1.0)
        self.assertEqual(sample["gpu_unlisted_low_gb"], 0.0)
        sample, _, _ = self.reading(f"{me}, 2048", "GPU-1, 0, 2048, 22528", t)
        self.assertEqual(sample["gpu_unlisted_gb"], 0.0)

    def test_a_process_without_a_number_leaves_its_memory_unlisted(self):
        sample, _, _ = self.reading(f"{os.getpid()}, [N/A]", "GPU-1, 0, 2048, 22528")
        self.assertTrue(sample["gpu_ok"])
        self.assertFalse(sample["gpu_memory_complete"])
        self.assertEqual(sample["gpu_unlisted_gb"], 2.0)

    def test_a_pid_listed_twice_and_a_missing_utilisation(self):
        me = os.getpid()
        sample, _, _ = self.reading(f"{me}, 1024\n{me}, 1024", "GPU-1, [N/A], 2048, 22528")
        self.assertEqual((sample["gpu_ok"], sample["gpu_util"], sample["gpu_pid_gb"]), (True, None, {me: 1.0}))
        self.assertEqual(sample["gpu_unlisted_gb"], 1.0)

    def test_a_process_outside_the_jobs_is_external(self):
        with patch.object(backend.platform, "machine", lambda: "x86_64"):
            t = backend.Telemetry()
        answers = [f"{os.getpid()}, 1024", "GPU-1, 0, 1024, 23552"]
        with patch.object(backend, "command", lambda argv, timeout: subprocess.CompletedProcess(argv, 0, answers.pop(0), "")):
            self.assertEqual(t.gpu(["/some-other-job"])["external_pids"], [os.getpid()])

    def test_anything_unreadable_is_an_error_not_a_zero(self):
        for card in ("GPU-1, 0, [N/A], [N/A]", "", "GPU-1, 0, 5", "GPU-1, 0, 1, 2\nGPU-2, 0, 1, 2"):
            with self.subTest(card=card):
                sample, _, _ = self.reading("", card)
                self.assertFalse(sample["gpu_ok"])
                self.assertTrue(sample["gpu_error"])
        self.assertFalse(self.reading("", "GPU-1, 0, 1, 2", code=9)[0]["gpu_ok"])

    def test_an_arm_host_keeps_its_two_queries_exactly(self):
        with patch.object(backend.platform, "machine", lambda: "aarch64"):
            telemetry = backend.Telemetry()
        self.assertFalse(telemetry.separate_memory)
        sample, calls, _ = self.reading(f"{os.getpid()}\n", "GPU-1, 0\n", telemetry)
        self.assertTrue(sample["gpu_ok"], sample)
        self.assertEqual(calls, [
            ["nvidia-smi", "--query-gpu=uuid,utilization.gpu", "--format=csv,noheader,nounits"],
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]])
        self.assertNotIn("gpu_usable_gb", sample)


class OlderJournal(unittest.TestCase):
    def test_a_boot_list_in_text_is_understood(self):
        """systemd before JSON boot lists (Ubuntu 22.04): otherwise every orderly reboot would look like a crash."""
        a, b = "a" * 32, "b" * 32

        def run(argv, **more):
            if "--list-boots" in argv:
                out = f"-1 {a} Mon 2026-01-05 10:00:00 UTC\n 0 {b} Tue 2026-01-06 10:00:00 UTC\n"
            else:
                out = '{"__REALTIME_TIMESTAMP":"1700000000500000"}' if argv[2] == a else ""
            return subprocess.CompletedProcess(argv, 0, out.encode(), b"")
        with patch.object(daemon.subprocess, "run", run):
            self.assertEqual(daemon.journal_boot_ends(), {a: 1700000000.5})


class Hint(unittest.TestCase):
    def test_the_submitter_is_told_when_much_was_reserved_for_nothing(self):
        import contextlib
        import io
        from gpuqueue import cli
        done = dict(id="x", name="n", state="succeeded", exit_code=0, measurement_valid=True, reason="r", gpu_gb=20)
        for peak, told in ((5, True), (18, False), (None, False)):
            err = io.StringIO()
            with patch.object(cli, "read_rpc", lambda *a: dict(done, gpu_peak_gb=peak)), \
                    contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.wait_job("/nowhere", "x"), 0)
            self.assertEqual("5 of the 20 GiB" in err.getvalue(), told, peak)


class Numbers(unittest.TestCase):
    def test_the_ram_kept_back_follows_the_host_only_with_separate_memory(self):
        self.assertEqual([host_defaults(True, gb)["reserve_gb"] for gb in (8, 16, 64, 500, None)], [2, 2, 6.4, 12, 12])
        self.assertEqual(host_defaults(False, 16)["reserve_gb"], 12)

    def test_a_running_job_counts_with_the_largest_of_declared_held_and_peak(self):
        new = dict(id="n", gb=1, gpu=10, gpu_gb=10)
        for name in ("gpu_gb", "gpu_seen_gb", "gpu_peak_gb"):
            with self.subTest(name):
                old = dict(dict(id="o", gb=1, gpu=10, gpu_gb=5), **{name: 13.5})
                self.assertTrue(gpu_memory_fits(new, [old], 24, 0, 0.5))
                self.assertFalse(gpu_memory_fits(new, [dict(old, **{name: 13.6})], 24, 0, 0.5))

    def test_a_job_without_a_declaration_blocks_the_card(self):
        old = dict(id="o", gb=1, gpu=10)
        self.assertFalse(gpu_memory_fits(dict(id="n", gb=1, gpu=10, gpu_gb=1), [old], 24, 0, 0.5))


if __name__ == "__main__":
    unittest.main()
