"""Windows-only checks for the optional mobile TLS and credential layer."""
from importlib.util import find_spec
import os
from pathlib import Path
import ssl
import tempfile
from threading import Thread
import time
import unittest
from unittest.mock import patch

from mobile.api import network


class InterfaceScope(unittest.TestCase):
    def test_specific_lan_address_only(self):
        for address, prefix in (("0.0.0.0", 0), ("10.0.0.8", 7), ("::", 0), ("169.254.40.3", 16),
                                ("172.32.4.8", 16), ("192.168.2.255", 24), ("8.8.8.8", 32)):
            with self.assertRaises(ValueError):
                network(address, prefix)
        self.assertEqual(str(network("10.3.10.8", 16)), "10.3.0.0/16")


@unittest.skipUnless(find_spec("win32crypt") and find_spec("cryptography"), "Windows mobile credentials")
class MobileIdentity(unittest.TestCase):
    def setUp(self):
        from mobile.identity import Identity
        self.kind = Identity
        data = tempfile.TemporaryDirectory()
        self.addCleanup(data.cleanup)
        self.home = Path(data.name)

    def test_reopen_and_rotate_preserve_the_public_certificate_and_never_save_plaintext(self):
        a = self.kind.prepare(self.home, "192.168.3.4")
        b = self.kind.prepare(self.home, "192.168.3.4")
        self.assertTrue(a.key == b.key)
        self.assertGreaterEqual(len(a.key), 40)
        self.assertNotIn(a.key, repr(a))
        for file in self.home.iterdir():
            self.assertTrue(a.key.encode() not in file.read_bytes())
            self.assertTrue(a.password.encode() not in file.read_bytes())
        original = a.ca.read_bytes()
        c = self.kind.prepare(self.home, "192.168.3.4", rotate=True)
        self.assertTrue(c.key != a.key)
        self.assertEqual(c.ca.read_bytes(), original)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(c.chain, password=c.password)

    def test_address_change_requires_new_certificate_but_preserves_the_api_key(self):
        from cryptography import x509
        a = self.kind.prepare(self.home, "192.168.1.4")
        first = a.ca.read_bytes()
        b = self.kind.prepare(self.home, "192.168.1.5")
        self.assertTrue(a.key == b.key)
        self.assertNotEqual(first, b.ca.read_bytes())
        cert = x509.load_pem_x509_certificate(b.chain.read_bytes())
        authority = x509.load_der_x509_certificate(b.ca.read_bytes())
        cert.verify_directly_issued_by(authority)
        names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        self.assertEqual(list(map(str, names.get_values_for_type(x509.IPAddress))), ["192.168.1.5"])
        self.assertEqual(b.chain.read_bytes().count(b"BEGIN ENCRYPTED PRIVATE KEY"), 1)
        self.assertFalse(cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca)

    def test_corrupt_material_is_not_silently_replaced(self):
        info = self.kind.prepare(self.home, "192.168.1.4")
        info.ca.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            self.kind.prepare(self.home, "192.168.1.4")

    def test_stop_is_local_even_when_the_network_is_gone(self):
        from mobile.__main__ import main
        self.kind.prepare(self.home, "192.168.1.4")
        marker = self.home / "running.json"
        marker.write_text('{"port":18443,"pid":%d}' % os.getpid(), encoding="ascii")

        def observe():
            until = time.monotonic() + 2
            while not (self.home / "stop").exists() and time.monotonic() < until:
                time.sleep(0.02)
            marker.unlink()

        watcher = Thread(target=observe)
        watcher.start()
        try:
            with patch("mobile.__main__._check", side_effect=OSError("disconnected")), patch("builtins.print"):
                main(["stop", "--data-dir", str(self.home)])
        finally:
            watcher.join()
        self.assertTrue((self.home / "stop").exists())
