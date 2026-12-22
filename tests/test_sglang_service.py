"""Exercise the isolated service callbacks without importing CUDA or SGLang."""

import io
import json
import tempfile
import unittest
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from triton_guard import sglang_capture as driver
from triton_guard._sglang_worker import _instrument
from triton_guard.cli import main
from triton_guard.sglang_service import (
    CAPACITY,
    LAYERS,
    OUTPUTS,
    PROMPTS,
    _encode,
    http_result,
    prepare_service,
    verify_service,
)
from triton_guard.trace import read_events


class Allocator:
    size = CAPACITY
    page_size = 1

    def __init__(self):
        self.active = []
        self.free_group = None

    def available_size(self):
        return self.size - len(self.active)

    def alloc(self, need_size):
        # Non-contiguous pages. Reuse the same slots in the second request.
        slots = [
            1 + 7 * i for i in range(len(self.active), len(self.active) + need_size)
        ]
        self.active.extend(slots)
        return slots

    def free(self, free_index):
        if self.free_group is not None:
            self.free_group.extend(free_index)
        else:
            for block in free_index:
                self.active.remove(block)


class FIFOAllocator(Allocator):
    """Return all 64 fresh slots before consuming a previously released slot."""

    size = 64

    def __init__(self):
        super().__init__()
        self.available = list(range(1, self.size + 1))

    def available_size(self):
        return len(self.available)

    def alloc(self, need_size):
        slots = self.available[:need_size]
        del self.available[:need_size]
        self.active.extend(slots)
        return slots

    def free(self, free_index):
        super().free(free_index)
        if self.free_group is None:
            self.available.extend(free_index)


class Table:
    def __init__(self, allocator):
        self.allocator = allocator

    def __getitem__(self, key):
        row, span = key
        if row != 3:
            raise IndexError(row)
        return self.allocator.active[span]


class Pool:
    size = CAPACITY
    page_size = 1
    layer_num = LAYERS

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k,
        cache_v,
        layer_id_override=None,
        dcp_kv_mask=None,
    ):
        pass


class Runner:
    omit = False
    stale = False
    graph = False

    def __init__(self, allocator):
        self.token_to_kv_pool_allocator = allocator
        self.token_to_kv_pool = Pool()
        self.token_to_kv_pool.size = allocator.size
        self.req_to_token_pool = NS(req_to_token=Table(allocator))

    def forward(self, forward_batch):
        slots = forward_batch.out_cache_loc
        tensor = NS(shape=(len(slots), 8, 128))
        for layer in range(LAYERS - self.omit):
            loc = slots if not self.stale or layer != 3 else list(reversed(slots))
            self.token_to_kv_pool.set_kv_buffer(
                NS(layer_id=layer), NS(loc=loc), tensor, tensor
            )
        return NS(can_run_graph=self.graph)


class Scheduler:
    enable_overlap = False

    def __init__(self, allocator):
        self.runner = Runner(allocator)

    def run_batch(self, batch):
        self.runner.forward(batch)
        return NS(next_token_ids=[sum(batch.input_ids) + 1])


def generate(scheduler, request):
    allocator = scheduler.runner.token_to_kv_pool_allocator
    prompt = request["input_ids"]
    req = NS(
        kv=NS(req_pool_idx=3),
        rid=request["rid"],
        origin_input_ids=prompt,
        output_ids=[],
    )
    for i in range(OUTPUTS):
        inputs = prompt if not i else req.output_ids[-1:]
        width = len(prompt) + i
        batch = NS(
            forward_mode=NS(name="DECODE" if i else "EXTEND"),
            reqs=[req],
            req_pool_indices=[3],
            seq_lens_cpu=[width],
            seq_lens=[width],
            input_ids=inputs,
            positions=list(range(width - len(inputs), width)),
            out_cache_loc=allocator.alloc(len(inputs)),
        )
        req.output_ids.extend(scheduler.run_batch(batch).next_token_ids)
    allocator.free_group = []
    allocator.free(allocator.active[::-1])
    slots, allocator.free_group = allocator.free_group, None
    allocator.free(slots)
    return dict(
        output_ids=req.output_ids,
        meta_info=dict(
            id=req.rid, prompt_tokens=len(prompt), completion_tokens=len(req.output_ids)
        ),
    )


class ServiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "probe"
        self.requests = prepare_service(self.out)

    def capture(self, *, reuse=False):
        original = Runner.forward
        if reuse:
            self.out = self.out.parent / "reuse"
            self.requests = prepare_service(self.out, reuse=True)
        allocator = FIFOAllocator if reuse else Allocator
        for kind in ("baseline", "observed"):
            scheduler = Scheduler(allocator())
            with ExitStack() as stack:
                if kind == "observed":
                    stack.enter_context(
                        _instrument(
                            self.out, Scheduler, Runner, allocator, Pool, reuse=reuse
                        )
                    )
                    # Profiling before the HTTP client arms the hook is ignored.
                    generate(scheduler, self.requests[0])

                def request(port, request, scheduler=scheduler):
                    return generate(scheduler, request)

                stack.enter_context(patch.object(driver, "_http", request))
                driver._responses(self.out, kind, 8000, self.requests)
        self.assertIs(Runner.forward, original)

    def rewrite(self, name, change, *, reuse=False):
        path = self.out / f"{name}.jsonl"
        contents = path.read_bytes()
        rows = list(read_events(path))
        change(rows)
        path.write_bytes(b"".join(map(_encode, rows)))
        try:
            with self.assertRaises(ValueError):
                verify_service(self.out, reuse=reuse)
        finally:
            path.write_bytes(contents)

    def test_dual_history_reconstruction_with_reuse(self):
        self.capture()
        result = verify_service(self.out, create=True)
        self.assertFalse(result["formal"])
        self.assertFalse(result["reuse"])
        self.assertEqual(result["capacity"], 1024)
        self.assertEqual(result["reused_allocations"], 7)
        with self.assertRaisesRegex(ValueError, "request plan"):
            verify_service(self.out, reuse=True)
        self.assertEqual(result["forwards"], 8)
        self.assertEqual(result["layer_calls"], 224)
        for model, count in [("prefix", 8), ("ownership", 51)]:
            proof = result["proofs"][model]
            self.assertEqual(proof["events"], count)
            self.assertTrue(proof["coverage_sha256"])
            self.assertEqual(proof["binding"], "matched")
        rows = list(read_events(self.out / "prefix.jsonl"))
        self.assertEqual(rows[1]["block_table"], [[1, 8, 15, 22, 29]])
        self.assertEqual(rows[1]["slot_mapping"], [29])
        lifetime = list(read_events(self.out / "ownership.jsonl"))
        self.assertEqual(
            [
                e["generation"]
                for e in lifetime
                if e["op"] == "alloc" and e["block"] == 1
            ],
            [1, 2],
        )
        self.assertEqual(
            verify_service(self.out, expected_sha256=result["sha256"]), result
        )
        with self.assertRaisesRegex(ValueError, "digest"):
            verify_service(self.out, expected_sha256="0" * 64)
        with self.assertRaises(FileExistsError):
            prepare_service(self.out)

    def test_fifo_reuse_after_64_fresh_slots(self):
        self.capture(reuse=True)
        self.assertEqual(
            [tuple(r["input_ids"]) for r in self.requests], list(PROMPTS) * 5
        )
        self.assertEqual(len({r["rid"] for r in self.requests}), 10)
        with self.assertRaisesRegex(ValueError, "request plan"):
            verify_service(self.out, create=True)
        self.assertFalse((self.out / "prefix.jsonl").exists())
        result = verify_service(self.out, create=True, reuse=True)
        self.assertTrue(result["reuse"])
        self.assertEqual(result["capacity"], 64)
        self.assertEqual(result["requests"], 10)
        self.assertEqual(result["forwards"], 40)
        self.assertEqual(result["layer_calls"], 1120)
        self.assertEqual(result["reused_allocations"], 21)
        self.assertEqual(result["proofs"]["prefix"]["events"], 40)
        self.assertEqual(result["proofs"]["ownership"]["events"], 255)
        self.assertTrue(
            all(
                p["num_blocks"] == 65
                for p in read_events(self.out / "prefix-plan.jsonl")
            )
        )
        lifetime = list(read_events(self.out / "ownership.jsonl"))
        alloc = [row for row in lifetime if row["op"] == "alloc"]
        self.assertEqual({row["block"] for row in alloc[:64]}, set(range(1, 65)))
        self.assertEqual([row["generation"] for row in alloc], [1] * 64 + [2] * 21)
        self.rewrite("worker", lambda rows: rows[0].update(before=1024), reuse=True)
        self.rewrite(
            "worker", lambda rows: rows[0]["slots"].__setitem__(0, 65), reuse=True
        )
        self.rewrite("worker", lambda rows: rows.pop(), reuse=True)
        self.rewrite(
            "prefix-plan", lambda rows: rows[-1].update(num_blocks=1025), reuse=True
        )
        self.rewrite(
            "ownership", lambda rows: rows[-1].update(generation=1), reuse=True
        )
        self.assertEqual(
            verify_service(self.out, reuse=True, expected_sha256=result["sha256"]),
            result,
        )

    def test_reuse_cli_requires_an_explicit_matching_mode(self):
        self.capture(reuse=True)
        result = verify_service(self.out, create=True, reuse=True)
        argv = [
            "check-sglang-service",
            str(self.out),
            "--json",
            "--expected-sha256",
            result["sha256"],
        ]
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main([*argv, "--reuse"]), 0)
        self.assertEqual(json.loads(stdout.getvalue()), result)
        with (
            self.assertRaises(SystemExit) as error,
            redirect_stderr(io.StringIO()) as stderr,
        ):
            main(argv)
        self.assertEqual(error.exception.code, 2)
        self.assertIn("request plan", stderr.getvalue())
        with (
            patch(
                "sys.argv", ["capture", "--check", "--out", str(self.out), "--reuse"]
            ),
            redirect_stdout(io.StringIO()) as stdout,
        ):
            driver.main()
        self.assertEqual(json.loads(stdout.getvalue()), result)

    def test_worker_rejects_a_mismatched_allocator(self):
        scheduler = Scheduler(Allocator())
        path = self.out.parent / "small"
        requests = prepare_service(path, reuse=True)
        with _instrument(path, Scheduler, Runner, Allocator, Pool, reuse=True):
            (path / "armed").touch()
            with self.assertRaisesRegex(ValueError, "allocation or pool"):
                generate(scheduler, requests[0])
        self.assertTrue((path / "failed").exists())

    def test_reuse_waits_for_the_tenth_allocator_release(self):
        path = self.out.parent / "late"
        requests = prepare_service(path, reuse=True)
        (path / "worker.jsonl").touch()
        releases = [{"op": "release"}] * 10
        scheduler = Scheduler(FIFOAllocator())
        with (
            patch.object(driver, "_http", lambda port, req: generate(scheduler, req)),
            patch.object(driver, "read_events", side_effect=[releases[:-1], releases]),
            patch.object(driver.time, "sleep") as pause,
        ):
            driver._responses(path, "observed", 8000, requests)
        pause.assert_called_once_with(0.1)

    def test_capture_forwards_mode_to_both_servers_and_scheduler(self):
        model = self.out.parent / "model"
        model.mkdir()
        (model / "config.json").write_bytes(
            _encode(
                dict(
                    model_type="qwen3",
                    num_hidden_layers=28,
                    hidden_size=1024,
                    num_key_value_heads=8,
                )
            )
        )
        launch = Mock()
        modules = {
            "sglang.srt.entrypoints.http_server": NS(launch_server=launch),
            "sglang.srt.plugins": NS(load_plugins=lambda: None),
            "sglang.srt.server_args": NS(prepare_server_args=lambda args: args),
        }
        for reuse, capacity, count in ((False, 1024, 2), (True, 64, 10)):
            root = self.out.parent / f"trial-{capacity}"
            argv = ["capture", str(model), "--out", str(root)]
            if reuse:
                argv.append("--reuse")
            with (
                self.subTest(reuse=reuse),
                patch("sys.platform", "linux"),
                patch.dict("os.environ", CUDA_VISIBLE_DEVICES="0"),
                patch("sys.argv", argv),
                patch.object(driver.socket, "socket") as sock,
                patch.object(driver.subprocess, "Popen") as popen,
                patch.object(driver, "_ready"),
                patch.object(driver, "_responses"),
                patch.object(driver, "verify_service", return_value={}) as verify,
                redirect_stderr(io.StringIO()),
                redirect_stdout(io.StringIO()),
            ):
                sock.return_value.__enter__.return_value.getsockname.return_value = (
                    "127.0.0.1",
                    8000,
                )
                popen.return_value.poll.return_value = None
                driver.main()
                self.assertIs(verify.call_args.kwargs["reuse"], reuse)
                self.assertEqual(len(list(read_events(root / "requests.jsonl"))), count)
                self.assertEqual(popen.call_count, 2)
                for call, kind in zip(
                    popen.call_args_list, ("baseline", "observed"), strict=True
                ):
                    cmd = call.args[0]
                    self.assertEqual(cmd[cmd.index("--serve") + 1], kind)
                    self.assertIs("--reuse" in cmd, reuse)
                    with patch("sys.argv", cmd[2:]), patch.dict("sys.modules", modules):
                        driver.main()
                    flags = launch.call_args.args[0]
                    self.assertEqual(
                        flags[flags.index("--max-total-tokens") + 1], str(capacity)
                    )
                    if kind == "observed":
                        target = launch.call_args.kwargs["run_scheduler_process_func"]
                        self.assertIs(target.keywords["reuse"], reuse)
                    else:
                        self.assertNotIn(
                            "run_scheduler_process_func", launch.call_args.kwargs
                        )

    def test_no_standalone_or_relabelled_proof(self):
        self.capture()
        verify_service(self.out, create=True)
        for name in (
            "requests",
            "baseline",
            "observed",
            "worker",
            "prefix-plan",
            "ownership-plan",
            "prefix",
            "ownership",
        ):
            with self.subTest(name=name):
                self.rewrite(name, lambda rows: rows.pop())
        self.rewrite("observed", lambda rows: rows[0]["output_ids"].reverse())
        self.rewrite("prefix", lambda rows: rows[1]["block_table"][0].reverse())
        self.rewrite("ownership", lambda rows: rows[1].update(generation=2))
        (self.out / "failed").touch()
        with self.assertRaisesRegex(ValueError, "failed"):
            verify_service(self.out)

    def test_offline_command_replays_the_selected_directory(self):
        self.capture()
        result = verify_service(self.out, create=True)
        argv = [
            "check-sglang-service",
            str(self.out),
            "--expected-sha256",
            result["sha256"],
        ]
        for flags in ([], ["--json"]):
            with self.subTest(flags=flags), redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(argv + flags), 0)
            if flags:
                self.assertEqual(json.loads(stdout.getvalue()), result)
            else:
                self.assertIn("Python replay only", stdout.getvalue())
                self.assertIn(result["sha256"], stdout.getvalue())
        with (
            self.assertRaises(SystemExit) as exit_code,
            redirect_stderr(io.StringIO()) as stderr,
        ):
            main(argv[:-1] + ["f" * 64])
        self.assertEqual(exit_code.exception.code, 2)
        self.assertIn("digest", stderr.getvalue())

    def test_require_formal_fails_if_second_proof_only_replayed_in_python(self):
        self.capture()
        verify_service(self.out, create=True)
        tools = NS(antt=Path("antt"), rattle=Path("rattle"))
        with (
            patch(
                "triton_guard.sglang_service.formal_tools",
                return_value=nullcontext(tools),
            ),
            patch(
                "triton_guard.sglang_service.check_proof",
                side_effect=[
                    NS(ok=True, full_check=True, as_dict=dict),
                    NS(ok=True, full_check=False),
                ],
            ) as checker,
            self.assertRaisesRegex(ValueError, "ownership proof"),
        ):
            verify_service(self.out, require_formal=True)
        self.assertEqual(
            [call.kwargs["model"] for call in checker.call_args_list],
            ["prefix", "ownership"],
        )
        for call in checker.call_args_list:
            self.assertIs(call.kwargs["require_formal"], True)
            self.assertIs(call.kwargs["require_coverage"], True)
            self.assertEqual(call.kwargs["antt"], tools.antt)
            self.assertEqual(call.kwargs["rattle"], tools.rattle)

    def test_http_redirects_and_wrong_server_cannot_trigger_generation(self):
        with patch.object(driver.http.client, "HTTPConnection") as connection:
            reply = connection.return_value.getresponse.return_value
            reply.status = 302
            reply.read.return_value = b"{}"
            with self.assertRaisesRegex(RuntimeError, "302"):
                driver._http(8000, self.requests[0])
            connection.return_value.close.assert_called_once()
            connection.return_value.request.assert_called_once_with(
                "POST",
                "/generate",
                _encode(self.requests[0]),
                {"Content-Type": "application/json"},
            )
            reply.status = 200
            reply.read.return_value = (
                b'{"served_model_name":"other","is_generation":true}'
            )
            with self.assertRaisesRegex(RuntimeError, "identity"):
                driver._ready(NS(poll=lambda: None), 8000, "expected", 1, self.out)

    def test_swapped_or_missing_worker_observations(self):
        self.capture()
        verify_service(self.out, create=True)
        for name, change in (
            ("allocation", lambda e: e[0]["slots"].reverse()),
            ("capacity", lambda e: e[0].update(before=True)),
            ("reserved", lambda e: e[0]["slots"].__setitem__(0, 0)),
            ("forged layer", lambda e: e[1]["stores"][15][1].reverse()),
            ("omitted layer", lambda e: e[1]["stores"].pop()),
            ("wrong sample", lambda e: e[1].update(sample=[1])),
            ("worker input", lambda e: e[3].update(inputs=[1])),
            ("worker index", lambda e: e[1].update(index=[4])),
            ("historical page", lambda e: e[3]["table"].reverse()),
            ("request", lambda e: e[1].update(rid=e[-2]["rid"])),
            ("fake release", lambda e: e[8]["slots"].__setitem__(0, 999)),
            ("lost prefill", lambda e: e.pop(1)),
            ("extra", lambda e: e.append(e[-1])),
        ):
            with self.subTest(case=name):
                self.rewrite("worker", change)

    def test_equal_http_results_cannot_replace_a_worker_record(self):
        self.capture()
        (self.out / "worker.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "worker"):
            verify_service(self.out, create=True)
        self.assertFalse((self.out / "prefix-proof").exists())

    def test_swallowed_layer_failures_remain_fatal(self):
        scheduler = Scheduler(Allocator())
        with _instrument(self.out, Scheduler, Runner, Allocator, Pool):
            (self.out / "armed").touch()
            scheduler.runner.stale = True
            with self.assertRaisesRegex(ValueError, "layer locations"):
                generate(scheduler, self.requests[0])
            self.assertTrue((self.out / "failed").exists())
            with self.assertRaisesRegex(RuntimeError, "previous"):
                generate(scheduler, self.requests[0])

    def test_graph_or_missing_layer_refused_without_export(self):
        for mode in ("omit", "graph"):
            path = self.out / mode
            requests = prepare_service(path)
            scheduler = Scheduler(Allocator())
            setattr(scheduler.runner, mode, True)
            with (
                self.subTest(mode=mode),
                _instrument(path, Scheduler, Runner, Allocator, Pool),
            ):
                (path / "armed").touch()
                with self.assertRaisesRegex(RuntimeError, "incomplete"):
                    generate(scheduler, requests[0])
                self.assertTrue((path / "failed").exists())

    def test_input_and_response_constraints(self):
        request = self.requests[0]
        response = generate(Scheduler(Allocator()), request)
        for missing in ("meta_info", "output_ids"):
            with self.assertRaises(ValueError):
                http_result(
                    request, {k: v for k, v in response.items() if k != missing}
                )
        response["output_ids"][0] = True
        with self.assertRaises(ValueError):
            http_result(request, response)
        response = generate(Scheduler(Allocator()), request)
        response["meta_info"]["id"] = "other"
        with self.assertRaises(ValueError):
            http_result(request, response)

    def test_malformed_evidence_and_missing_formal_tools(self):
        self.capture()
        verify_service(self.out, create=True)
        with self.assertRaisesRegex(ValueError, "both"):
            verify_service(self.out, antt=Path(__file__).resolve())
        manifest = self.out / "ownership-proof" / "manifest.json"
        saved = manifest.read_bytes()
        manifest.write_text(json.dumps({}), encoding="utf-8")
        with self.assertRaises(ValueError):
            verify_service(self.out)
        manifest.write_bytes(saved)
        path = self.out / "worker.jsonl"
        path.write_bytes(
            path.read_bytes().replace(b'"op":"alloc"', b'"op":"alloc","op":"alloc"', 1)
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify_service(self.out)
