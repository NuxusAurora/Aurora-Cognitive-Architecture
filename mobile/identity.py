"""Current-user Windows credentials. The issuer signs one IP leaf and is discarded."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import ipaddress
import json
from pathlib import Path
import secrets
import tempfile

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization as ser
from cryptography.hazmat.primitives.asymmetric import ec
import win32crypt


def _save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staged = Path(temp.name)
        temp.write(data)
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _store(home, meta):
    data = json.dumps(meta).encode()
    _save(home / "identity.dat", win32crypt.CryptProtectData(data, "ACA Mobile", None, None, None, 1))


def _issue(address, password):
    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=365)
    ip = ipaddress.IPv4Address(address)
    issuer = ec.generate_private_key(ec.SECP256R1())
    server = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "ACA Mobile " + address)])
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, address)])

    def builder(cert_name, key, ca):
        return (x509.CertificateBuilder().subject_name(cert_name).issuer_name(name)
                .public_key(key.public_key()).serial_number(x509.random_serial_number())
                .not_valid_before(now - timedelta(minutes=10)).not_valid_after(expires)
                .add_extension(x509.BasicConstraints(ca, 0 if ca else None), critical=True)
                .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
                .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer.public_key()), critical=False)
                .add_extension(x509.KeyUsage(digital_signature=not ca, content_commitment=False,
                                             key_encipherment=False, data_encipherment=False, key_agreement=False,
                                             key_cert_sign=ca, crl_sign=ca, encipher_only=False,
                                             decipher_only=False), critical=True))

    authority = (builder(name, issuer, True)
                 .add_extension(x509.NameConstraints([x509.IPAddress(ipaddress.ip_network(f"{ip}/32"))], None),
                                critical=True).sign(issuer, hashes.SHA256()))
    leaf = (builder(subject, server, False)
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip)]), critical=False)
            .add_extension(x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(issuer, hashes.SHA256()))
    private = server.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8,
                                   ser.BestAvailableEncryption(password.encode()))
    return authority.public_bytes(ser.Encoding.DER), leaf.public_bytes(ser.Encoding.PEM) + private


@dataclass(frozen=True)
class Identity:
    key: str = field(repr=False)
    password: str = field(repr=False)
    ca: Path
    chain: Path
    address: str

    @classmethod
    def _load(cls, home):
        protected = (home / "identity.dat").read_bytes()
        _, raw = win32crypt.CryptUnprotectData(protected, None, None, None, 1)
        meta = json.loads(raw)
        for filename, digest in meta["files"].items():
            if sha256((home / filename).read_bytes()).hexdigest() != digest:
                raise ValueError("手机证书文件已改变，请检查本机配置。")
        return meta

    @classmethod
    def read(cls, home):
        meta = cls._load(home)
        return cls(meta["key"], meta["password"], home / "ACA-Mobile.cer", home / "server.pem", meta["address"])

    @classmethod
    def prepare(cls, home, address, *, rotate=False):
        home.mkdir(parents=True, exist_ok=True)
        exists = (home / "identity.dat").exists()
        if exists:
            meta = cls._load(home)
            cert = x509.load_pem_x509_certificate((home / "server.pem").read_bytes())
            fresh = cert.not_valid_after_utc > datetime.now(timezone.utc) + timedelta(days=1)
            if fresh and meta["address"] == address and not rotate:
                return cls.read(home)
        else:
            meta, fresh = {}, False
        if not exists or rotate:
            meta["key"] = "aca-" + secrets.token_urlsafe(32)
        if not fresh or meta.get("address") != address:
            password = secrets.token_urlsafe(32)
            ca, chain = _issue(address, password)
            files = {"ACA-Mobile.cer": ca, "server.pem": chain}
            meta.update(address=address, password=password,
                        files={name: sha256(blob).hexdigest() for name, blob in files.items()})
            for name, blob in files.items():
                _save(home / name, blob)
        _store(home, meta)
        return cls.read(home)
