"""Where GPU memory is host RAM (DGX Spark): a job that takes more than it declared and leaves no room for the others is
stopped. Found on a rented GB10: a job declared 4 GiB, took 85, and the honest 40 GiB job beside it failed."""
import subprocess
import unittest
from unittest.mock import patch

from gpuqueue import backend
from gpuqueue.policy import shared_job_to_stop
from tests.test_separate_gpu_memory import Card, SeparateBase


def job(identifier, gpu_gb, **more):
    return dict(dict(id=identifier, gpu=10, gpu_gb=gpu_gb, state="running"), **more)


class SharedTakerTests(unittest.TestCase):
    def test_the_job_that_left_no_room_is_named(self):
        jobs = [job("greedy", 4), job("honest", 40)]
        found, short = shared_job_to_stop(jobs, {"greedy": 85, "honest": 0.2}, 33, 12)
        self.assertEqual(found["id"], "greedy")
        self.assertAlmostEqual(short, 39.8 + 12 - 33)

    def test_over_but_harming_nobody_is_left_alone(self):
        jobs = [job("greedy", 4), job("honest", 40)]
        self.assertIsNone(shared_job_to_stop(jobs, {"greedy": 40, "honest": 0.2}, 77, 12))

    def test_a_lone_job_that_eats_the_reserve_is_named(self):
        self.assertEqual(shared_job_to_stop([job("a", 4)], {"a": 108}, 9, 12)[0]["id"], "a")

    def test_never_a_job_inside_its_declaration(self):
        jobs = [job("a", 40), job("b", 40)]
        self.assertIsNone(shared_job_to_stop(jobs, {"a": 40.3, "b": 1}, 2, 12))

    def test_memory_already_coming_back_counts_as_free(self):
        jobs = [job("old", 4, state="stopping"), job("next", 4), job("honest", 40)]
        self.assertIsNone(shared_job_to_stop(jobs, {"old": 60, "next": 6, "honest": 0}, 5, 12))
        stuck = [dict(jobs[0], stuck=True)] + jobs[1:]
        self.assertEqual(shared_job_to_stop(stuck, {"old": 60, "next": 6, "honest": 0}, 5, 12)[0]["id"], "next")

    def test_the_query_reads_memory_per_process_and_survives_none(self):
        card = "GPU-x, 0\n"
        for apps, held in (("{me}, 2048\n", 2.0), ("{me}, [N/A]\n", None)):
            def run(argv, timeout, apps=apps):
                import os
                text = apps.format(me=os.getpid()) if "compute-apps" in argv[1] else card
                return subprocess.CompletedProcess(argv, 0, text, "")
            with patch.object(backend.platform, "machine", lambda: "aarch64"), patch.object(backend, "command", run):
                telemetry = backend.Telemetry()
                telemetry.ask_shared_memory = True
                sample = telemetry.gpu([])
            self.assertTrue(sample["gpu_ok"], sample)
            self.assertEqual(list(sample["gpu_pid_gb"].values()), [held])


class Spark(Card):
    """A fake DGX Spark: 121 GiB that CPU and GPU share; what jobs hold leaves what is available."""
    separate_memory, total_gb = False, 121

    @property
    def available_gb(self):
        return 118 - sum(self.held.values())


class SharedStop(SeparateBase):
    def setUp(self):
        super().setUp()
        change = patch("gpuqueue.daemon.Telemetry", Spark)
        change.start()
        self.patches.append(change)

    def run_jobs(self, *declared, stop=1):
        s = self.scheduler()
        self.assertEqual((s.config["stop_over_gpu"], s.telemetry.ask_shared_memory), (0, False))  # only the owner turns it on
        s.config["stop_over_gpu"] = stop
        jobs = []
        for i, gb in enumerate(declared):  # one at a time: a shared card lets the next one in once this one has loaded
            jobs.append(self.gpu(s, f"j{i}", gb))
            self.tick(s)
            self.hold(s, jobs[-1], gb * 0.9)
            self.tick(s)
        self.assertEqual([s.store.get(j["id"])["state"] for j in jobs], ["running"] * len(jobs))
        return s, jobs

    def states(self, s, jobs):
        for _ in range(3):
            self.tick(s)
        return [s.store.get(j["id"])["state"] for j in jobs]

    def test_the_job_that_takes_the_room_of_the_others_is_stopped(self):
        s, (greedy, honest) = self.run_jobs(4, 40)
        self.hold(s, greedy, 85); self.hold(s, honest, 1)  # 32 free, 39 still promised, 12 kept back
        self.assertEqual(self.states(s, (greedy, honest)), ["failed", "running"])
        done = s.store.get(greedy["id"])
        self.assertRegex(done["reason"], "held 85.0 GiB .* declared 4, .* 19.0 GiB short .*kept free.*--gpu-gb 80.4$")
        self.assertTrue(any(f.startswith("GPU memory over") for f in done["flags"]))

    def test_off_unless_the_owner_turns_it_on(self):
        s, (greedy, honest) = self.run_jobs(4, 40, stop=0)
        self.hold(s, greedy, 85); self.hold(s, honest, 1)
        self.assertEqual(self.states(s, (greedy, honest)), ["running", "running"])
        self.assertFalse(s.store.get(greedy["id"]).get("flags"))

    def test_over_but_harming_nobody_is_only_flagged(self):
        s, (job,) = self.run_jobs(4)
        self.hold(s, job, 40)
        self.assertEqual(self.states(s, (job,)), ["running"])
        self.assertTrue(any(f.startswith("GPU memory over") for f in s.store.get(job["id"])["flags"]))

    def test_a_card_that_does_not_say_stops_and_flags_nobody(self):
        s, (greedy, honest) = self.run_jobs(4, 40)
        self.hold(s, greedy, 85); self.hold(s, honest, 1)
        real = Spark.sample
        with patch.object(Spark, "sample", lambda c, groups: dict(
                real(c, groups), gpu_pid_gb={pid: None for pid in real(c, groups)["gpu_pids"]})):
            self.assertEqual(self.states(s, (greedy, honest)), ["running", "running"])


if __name__ == "__main__":
    unittest.main()
