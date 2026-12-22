"""Exercise verifier installation with local fixtures and no live network."""

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from triton_guard import __version__, tools
from triton_guard.cli import main
from triton_guard.verification import formal_tools


class ToolCommands(unittest.TestCase):
    def test_tools_follow_package_version(self):
        self.assertEqual(tools._VERSION, __version__)

    def test_unsupported_host_is_actionable_before_install(self):
        for action in ("install", "doctor"):
            with (
                patch.object(tools.platform, "machine", return_value="arm64"),
                patch("urllib.request.urlopen") as network,
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(main(["tools", action, "--json"]), 2)
                result = json.loads(output.getvalue())
                self.assertFalse(result["ok"])
                self.assertIn("Linux x86_64", result["error"])
                network.assert_not_called()

    def test_unsupported_or_missing_avx2(self):
        for cpu in ("", "flags : avx avx512\n", "flags : avx2\nflags : sse2"):
            with (
                patch.object(tools.sys, "platform", "linux"),
                patch.object(tools.platform, "machine", return_value="x86_64"),
                patch.object(Path, "read_text", return_value=cpu),
                self.assertRaisesRegex(ValueError, "AVX2"),
            ):
                tools._platform()

    def test_cli_reports_offline_errors(self):
        with (
            patch.object(
                tools, "doctor_tools", side_effect=ValueError("Use tools install")
            ),
            redirect_stderr(io.StringIO()) as err,
        ):
            self.assertEqual(main(["tools", "doctor"]), 2)
            self.assertIn("Use tools install", err.getvalue())

    def test_probe_requires_positive_and_negative_answers(self):
        good = (1, "src/Lib.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes")
        pair = tools.Toolchain(Path("/antt"), Path("/replay"))
        for positive, replies in [
            (False, []),
            (True, [(1, "unrelated failure")]),
            (True, [(0, good[1])]),
            (True, [good, (0, "true")]),
            (True, [good, (1, "2\n3\n9\ntrue\nfalse")]),
        ]:
            with (
                patch.object(tools, "_check_antt", return_value=(positive, 0)),
                patch.object(tools, "_invoke", side_effect=replies),
                self.assertRaisesRegex(ValueError, "AnTT|Rattle"),
            ):
                tools._probe(pair)


@unittest.skipUnless(
    sys.platform == "linux" and hasattr(os, "memfd_create"), "requires Linux memfd"
)
class LinuxInstallation(unittest.TestCase):
    def setUp(self):
        context = ExitStack()
        self.addCleanup(context.close)
        self.base = Path(context.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.root = self.base / "cache" / "triton-guard"
        self.offline = self.base / "offline"
        self.offline.mkdir()
        context.enter_context(
            patch.dict(os.environ, XDG_CACHE_HOME=str(self.root.parent))
        )
        context.enter_context(patch.object(tools, "_platform"))
        self.net = context.enter_context(
            patch(
                "urllib.request.urlopen",
                side_effect=AssertionError("unexpected download"),
            )
        )
        self.probe = context.enter_context(patch.object(tools, "_probe"))
        for name in ("antt", "replay"):
            content = f"{name} fixture".encode()
            (self.offline / f"triton-guard-{name}-linux-x86_64").write_bytes(content)
            context.enter_context(
                patch.object(
                    tools,
                    f"_{name.upper()}_SHA256",
                    hashlib.sha256(content).hexdigest(),
                )
            )

    def install(self):
        return tools.install_tools(from_dir=self.offline)

    def test_install_doctor_idempotence_and_version_isolation(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(
                main(["tools", "install", "--from-dir", str(self.offline), "--json"]), 0
            )
        info = json.loads(output.getvalue())
        self.assertTrue(info["ok"])
        installed = tools.doctor_tools()
        self.assertEqual(info["rattle"], str(installed.rattle))
        self.assertEqual(info["antt"], str(installed.antt))
        self.assertEqual(installed, tools.install_tools())
        self.net.assert_not_called()
        self.assertEqual(self.probe.call_count, 3)
        with patch.object(tools, "_VERSION", "4.0.0"):
            with self.assertRaisesRegex(ValueError, "tools install"):
                tools.doctor_tools()
            self.assertNotEqual(self.install(), installed)
        self.assertEqual(tools.doctor_tools(), installed)

    def test_two_pinned_builds_do_not_replace_each_other(self):
        first = self.install()
        data = b"next replay"
        (self.offline / "triton-guard-replay-linux-x86_64").write_bytes(data)
        with patch.object(tools, "_REPLAY_SHA256", hashlib.sha256(data).hexdigest()):
            with self.assertRaisesRegex(ValueError, "tools install"):
                tools.doctor_tools()
            second = self.install()
            self.assertNotEqual(second.rattle.parent, first.rattle.parent)
            self.assertEqual(second.rattle.read_bytes(), data)
        self.assertEqual(tools.doctor_tools(), first)

    def test_corrupt_offline_file_never_reaches_the_probe(self):
        (self.offline / "triton-guard-replay-linux-x86_64").write_bytes(b"changed")
        (self.offline / "SHA256SUMS").write_text("untrusted digest")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.install()
        self.assertEqual(list(self.root.iterdir()), [])
        self.probe.assert_not_called()

    def test_unpinned_missing_and_oversized_assets(self):
        with (
            patch.object(tools, "_REPLAY_SHA256", ""),
            self.assertRaisesRegex(ValueError, "hashes"),
        ):
            self.install()
        with (
            patch.object(tools, "_MAX_BYTES", 3),
            self.assertRaisesRegex(ValueError, "regular"),
        ):
            self.install()
        with self.assertRaisesRegex(ValueError, "Missing offline asset"):
            tools.install_tools(from_dir=self.base)
        self.net.assert_not_called()
        self.probe.assert_not_called()

    def test_probe_failure_rolls_back_the_pair(self):
        self.probe.side_effect = ValueError("failed self-test")
        with self.assertRaisesRegex(ValueError, "self-test"):
            self.install()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_objects_are_never_repaired_or_executed_on_mismatch(self):
        current = self.install()
        self.probe.reset_mock()
        current.antt.unlink()
        current.antt.symlink_to(self.offline / "triton-guard-antt-linux-x86_64")
        with self.assertRaises(OSError):
            self.install()
        current.antt.unlink()
        current.antt.write_bytes(b"tampered")
        current.antt.chmod(0o500)
        for method in (self.install, tools.doctor_tools):
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                method()
        self.assertEqual(current.antt.read_bytes(), b"tampered")
        self.probe.assert_not_called()

    def test_root_link_and_writable_or_hardlinked_cache_are_refused(self):
        self.root.parent.mkdir()
        self.root.symlink_to(self.offline, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic links"):
            self.install()
        self.root.unlink()
        current = self.install()
        current.rattle.chmod(0o700)
        with self.assertRaisesRegex(ValueError, "permissions"):
            tools.doctor_tools()
        current.rattle.chmod(0o500)
        (self.base / "alias").hardlink_to(current.rattle)
        with self.assertRaisesRegex(ValueError, "link count"):
            tools.doctor_tools()

    def test_snapshot_survives_path_replacement_and_rejects_future_tampering(self):
        cached = self.install()
        with tools.verified_tools() as pair:
            cached.antt.unlink()
            cached.antt.write_bytes(b"replaced")
            cached.antt.chmod(0o500)
            self.assertEqual(pair.antt.read_bytes(), b"antt fixture")
            with self.assertRaises(OSError):
                pair.antt.write_bytes(b"rewrite")
        with (
            self.assertRaisesRegex(ValueError, "SHA256 mismatch"),
            tools.verified_tools(),
        ):
            self.fail("discovered a changed verifier")

    def test_serializes_install_and_refuses_a_late_destination(self):
        with tools._cache(True), self.assertRaisesRegex(ValueError, "Another"):
            self.install()
        with tools._cache(True) as target:
            target.mkdir(mode=0o700)
            with self.assertRaises(FileExistsError):
                tools._publish(self.offline, target)
            self.assertTrue(self.offline.is_dir())
            self.assertFalse(list(target.iterdir()))

    def test_changed_bytes_before_sealing_cannot_be_executed(self):
        self.install()
        original = tools._copy

        def change(source, out, sha, name):
            original(source, out, sha, name)
            out.seek(0)
            out.write(b"!")
            out.flush()

        with (
            patch.object(tools, "_copy", side_effect=change),
            self.assertRaisesRegex(ValueError, "Sealed verifier"),
            tools.verified_tools(),
        ):
            self.fail("changed bytes reached the verifier")

    def test_doctor_rejects_replacement_during_self_test(self):
        cached = self.install()
        self.probe.side_effect = lambda _: cached.rattle.chmod(0o700)
        with self.assertRaisesRegex(ValueError, "changed"):
            tools.doctor_tools()

    @patch.object(tools, "_VERSION", "3.1.0.dev0")
    def test_development_build_requires_matching_offline_pair_on_first_use(self):
        for action in ("doctor", "install"):
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["tools", action, "--json"]), 2)
            result = json.loads(output.getvalue())
            self.assertEqual(result["version"], "3.1.0.dev0")
            self.assertIn("tools install --from-dir DIR", result["error"])
        with self.assertRaisesRegex(ValueError, "--from-dir DIR"), formal_tools():
            self.fail("unexpected verifier pair")
        self.net.assert_not_called()
        self.probe.assert_not_called()
        current = self.install()
        self.assertIn("tools-v3.1.0.dev0-", current.antt.parent.name)
        self.assertEqual(tools.install_tools(), current)
        self.assertEqual(tools.doctor_tools(), current)
        self.net.assert_not_called()

    @patch.object(tools, "_VERSION", "3.0.0")
    def test_follows_only_fixed_asset_names_and_checks_network_bytes(self):
        def response(url, timeout):
            self.assertGreater(timeout, 0)
            data = io.BytesIO((self.offline / url.rsplit("/", 1)[1]).read_bytes())
            data.status = 200
            data.geturl = lambda: url
            return data

        self.net.side_effect = response
        tools.install_tools()
        for call, (asset, _) in zip(
            self.net.call_args_list, tools._assets().values(), strict=True
        ):
            self.assertEqual(
                call.args[0],
                f"https://github.com/tgghzyh/triton-guard/releases/download/v{tools._VERSION}/{asset}",
            )

    @patch.object(tools, "_VERSION", "3.0.0")
    def test_download_error_keeps_cache_empty_and_suggests_offline(self):
        self.net.side_effect = TimeoutError()
        with self.assertRaisesRegex(ValueError, "--from-dir"):
            tools.install_tools()
        self.assertFalse(list(self.root.iterdir()))
        self.probe.assert_not_called()
