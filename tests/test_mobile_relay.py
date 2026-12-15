"""The optional relay may only supervise its own Windows OpenSSH process."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from mobile import relay


class Relay(unittest.TestCase):
    def test_tunnel_is_pinned_and_has_no_shell_or_agent(self):
        cmd = relay.command(Path("a folder"), "10.1.0.7", Path("C:/Windows"))
        self.assertEqual(cmd[-3:], ["-R", "127.0.0.1:28443:10.1.0.7:18443", "aca-relay@111.229.103.70"])
        for item in ("-NT", "none", "StrictHostKeyChecking=yes", "IdentityAgent=none",
                     "ExitOnForwardFailure=yes", "BatchMode=yes"):
            self.assertIn(item, cmd)
        self.assertEqual(cmd[cmd.index("-i") + 1], str(Path("a folder") / "relay_ed25519"))
        for address in ("10.0.0.12:22", "example.com", "8.8.8.8", "127.0.0.1"):
            with self.assertRaises(ValueError):
                relay.command(Path("."), address, Path("C:/Windows"))

    def test_ignore_reused_pid_and_other_tunnels(self):
        cmd = ["ssh.exe", "-NT", "-R", "127.0.0.1:28443:10.1.1.1:18443"]
        with tempfile.TemporaryDirectory() as directory, patch.object(relay.psutil, "Process") as lookup:
            tag = Path(directory) / "child"
            tag.write_text("172", encoding="ascii")
            proc = lookup.return_value
            proc.exe.return_value = cmd[0]
            proc.cmdline.return_value = cmd
            self.assertIs(relay.previous(tag, cmd), proc)
            proc.cmdline.return_value = cmd[:2] + ["-R", "127.0.0.1:1234:10.1.1.1:22"]
            self.assertIsNone(relay.previous(tag, cmd))
            proc.cmdline.return_value = cmd
            proc.exe.return_value = "other.exe"
            self.assertIsNone(relay.previous(tag, cmd))
            proc.terminate.assert_not_called()

    def test_changed_dns_cannot_receive_the_key(self):
        with patch.object(relay.http.client, "HTTPSConnection") as factory:
            conn = factory.return_value
            conn.sock.getpeername.return_value = ("192.0.2.15", 443)
            with self.assertRaises(ValueError):
                relay.status("synthetic")
            conn.request.assert_not_called()
            conn.close.assert_called_once_with()

    def test_orphan_can_be_released_after_owner_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            tag = Path(directory) / "child"
            tag.write_text("123", encoding="ascii")
            matched = Mock()
            matched.is_running.return_value = True
            relay.release(tag, matched)
            matched.terminate.assert_called_once_with()
            matched.wait.assert_called_once_with(timeout=5)
            self.assertFalse(tag.exists())

    def test_status_does_not_follow_redirects(self):
        with patch.object(relay.http.client, "HTTPSConnection") as factory:
            conn = factory.return_value
            conn.sock.getpeername.return_value = (relay.TARGET, 443)
            conn.getresponse.return_value.status = 302
            with self.assertRaises(ValueError):
                relay.status("synthetic")
            conn.request.assert_called_once_with("GET", "/aca/v1/models",
                                                 headers={"Authorization": "Bearer synthetic"})
            conn.close.assert_called_once_with()

    def test_retry_after_disconnect_and_release_only_own_child(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            active = Mock()
            first, second = Mock(pid=101), Mock(pid=202)
            first.is_running.return_value = False
            second.is_running.return_value = True
            def tick(_):
                if (folder / "child").read_text(encoding="ascii") == "202":
                    (folder / "stop").touch()
            with patch.object(relay.psutil, "Popen", side_effect=[first, second]) as start, \
                    patch.object(relay.time, "sleep", side_effect=tick):
                relay.supervise(folder, ["ssh.exe", "-NT"], active)
            self.assertEqual(start.call_count, 2)
            first.terminate.assert_not_called()
            second.terminate.assert_called_once_with()
            active.terminate.assert_not_called()
            self.assertFalse((folder / "child").exists())

    def test_local_exit_ends_existing_relay_without_a_new_process(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            active, original = Mock(), Mock(pid=99)
            active.is_running.return_value = False
            original.is_running.return_value = True
            with patch.object(relay, "previous", return_value=original), patch.object(relay.psutil, "Popen") as start:
                relay.supervise(folder, ["ssh.exe"], active)
            start.assert_not_called()
            original.terminate.assert_called_once_with()
            active.terminate.assert_not_called()
