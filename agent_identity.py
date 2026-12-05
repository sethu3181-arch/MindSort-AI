# ============================================================
# agent_identity.py  -  Verifiable identity for the MindSort Helpdesk Agent
# ============================================================
# Web3 track, sub-track 01: "Identity for AI Agents".
#
#  * Every user gets a principal DID, and their helpdesk agent gets its own
#    DID (W3C did:key, Ed25519).
#  * The user delegates permissions to the agent as a signed W3C-style
#    Verifiable Credential (scopes, expiry, daily action limit).
#  * Every agent action is checked against that credential and written to a
#    hash-chained, Ed25519-signed log. Risky scopes need a human co-signature.
#  * Delegations can be revoked at any time. Credential hashes and
#    revocations can be anchored on an EVM testnet so a third party can
#    verify them without trusting MindSort's database.
#
# No new dependencies: uses `cryptography` (already installed).
# `web3` is imported lazily and only if the chain env vars are set.
#
# Optional env vars (testnet only, never commit them):
#   CHAIN_RPC_URL, CHAIN_PRIVATE_KEY (burner testnet key), REGISTRY_ADDRESS
#   AGENT_KEY_SECRET (falls back to MINDSORT_SECRET_KEY)
#
# Prototype limits (stated honestly in the pitch):
#   * Keys are custodial and encrypted at rest with Fernet.
#   * Proofs sign canonical (sorted-key) JSON, not full JSON-LD RDF
#     canonicalisation, so a standard VC library may not verify them.
# ============================================================

import base64
import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from html import escape

from cryptography.exceptions import InvalidSignature
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from database import connect_db

SCOPES = {
    "helpdesk:analyze": "Classify requests and retrieve knowledge",
    "helpdesk:propose": "Prepare a routing proposal (nothing is executed)",
    "helpdesk:dispatch": "Route an approved ticket (always needs a human approver)",
}
HUMAN_CONFIRM = ["helpdesk:dispatch"]
DEFAULT_SCOPES = list(SCOPES)
DEFAULT_DAYS = 7
DEFAULT_MAX_ACTIONS = 50

_CRED_COLS = (
    "id,user_id,agent_did,principal_did,scopes,max_actions,expires_at,"
    "status,vc_json,cred_hash,anchor_tx,revoke_tx,created_at"
)


# ---------------- encoding helpers ----------------

_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def _b58e(data):
    n, out = int.from_bytes(data, "big"), ""
    while n:
        n, r = divmod(n, 58)
        out = _B58[r] + out
    return "1" * (len(data) - len(data.lstrip(b"\0"))) + out


def _b58d(text):
    n = 0
    for ch in text:
        n = n * 58 + _B58.index(ch)
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return b"\0" * (len(text) - len(text.lstrip("1"))) + raw


def _b64(data):
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def did_from_public(pub_bytes):
    """did:key for Ed25519 (multicodec 0xed01, base58btc)."""
    return "did:key:z" + _b58e(b"\xed\x01" + pub_bytes)


def public_from_did(did):
    if not did.startswith("did:key:z"):
        raise ValueError("Only did:key identifiers are supported.")
    raw = _b58d(did[9:])
    if raw[:2] != b"\xed\x01" or len(raw) != 34:
        raise ValueError("Not an Ed25519 did:key.")
    return raw[2:]


def _fernet():
    secret = os.environ.get("AGENT_KEY_SECRET") or os.environ.get("MINDSORT_SECRET_KEY")
    if not secret:
        raise RuntimeError("Set MINDSORT_SECRET_KEY (or AGENT_KEY_SECRET) to protect agent keys.")
    key = base64.urlsafe_b64encode(hashlib.sha256(("agent-keys:" + secret).encode()).digest())
    return Fernet(key)


def _verify_sig(did, message, sig_b64):
    try:
        Ed25519PublicKey.from_public_bytes(public_from_did(did)).verify(_unb64(sig_b64), message)
        return True
    except (InvalidSignature, ValueError, Exception):
        return False


# ---------------- schema ----------------

def setup_tables(conn):
    """Call inside setup_database() before its final conn.commit()."""
    conn.execute("""CREATE TABLE IF NOT EXISTS identity_keys (
        did TEXT PRIMARY KEY, user_id BIGINT NOT NULL, role TEXT NOT NULL,
        enc_private TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_identity_user_role ON identity_keys(user_id, role)")
    conn.execute("""CREATE TABLE IF NOT EXISTS agent_credentials (
        id TEXT PRIMARY KEY, user_id BIGINT NOT NULL, agent_did TEXT NOT NULL,
        principal_did TEXT NOT NULL, scopes TEXT NOT NULL, max_actions INTEGER NOT NULL,
        expires_at TIMESTAMP NOT NULL, status TEXT NOT NULL DEFAULT 'active',
        vc_json TEXT NOT NULL, cred_hash TEXT NOT NULL, anchor_tx TEXT, revoke_tx TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, revoked_at TIMESTAMP)""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_cred_user ON agent_credentials(user_id, created_at DESC)")
    conn.execute("""CREATE TABLE IF NOT EXISTS agent_action_log (
        id BIGSERIAL PRIMARY KEY, credential_id TEXT NOT NULL, user_id BIGINT NOT NULL,
        scope TEXT NOT NULL, request_id BIGINT, allowed BOOLEAN NOT NULL,
        payload TEXT NOT NULL, entry_hash TEXT NOT NULL, signature TEXT NOT NULL,
        human_did TEXT, human_signature TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_log_cred ON agent_action_log(credential_id, id)")


# ---------------- keys ----------------

def _ensure_key(conn, user_id, role):
    row = conn.execute(
        "SELECT did FROM identity_keys WHERE user_id=%s AND role=%s", (user_id, role)
    ).fetchone()
    if row:
        return row[0]
    sk = Ed25519PrivateKey.generate()
    raw = sk.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    )
    pub = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    conn.execute(
        "INSERT INTO identity_keys(did,user_id,role,enc_private) VALUES(%s,%s,%s,%s) "
        "ON CONFLICT (user_id, role) DO NOTHING",
        (did_from_public(pub), user_id, role, _fernet().encrypt(raw).decode()),
    )
    return conn.execute(
        "SELECT did FROM identity_keys WHERE user_id=%s AND role=%s", (user_id, role)
    ).fetchone()[0]


def _priv(conn, did):
    row = conn.execute("SELECT enc_private FROM identity_keys WHERE did=%s", (did,)).fetchone()
    if not row:
        raise RuntimeError("Signing key not found.")
    return Ed25519PrivateKey.from_private_bytes(_fernet().decrypt(row[0].encode()))


# ---------------- credentials ----------------

def _latest(conn, user_id):
    row = conn.execute(
        f"SELECT {_CRED_COLS} FROM agent_credentials WHERE user_id=%s ORDER BY created_at DESC, id DESC LIMIT 1",
        (user_id,),
    ).fetchone()
    if not row:
        return None
    cred = dict(zip(_CRED_COLS.split(","), row))
    cred["scopes"] = [s for s in cred["scopes"].split(",") if s]
    return cred


def _issue(conn, user_id, scopes, days, max_actions):
    principal = _ensure_key(conn, user_id, "principal")
    agent = _ensure_key(conn, user_id, "agent")
    now = _now()
    expires = now + timedelta(days=days)
    cid = str(uuid.uuid4())
    vc = {
        "@context": ["https://www.w3.org/2018/credentials/v1"],
        "id": f"urn:uuid:{cid}",
        "type": ["VerifiableCredential", "AgentDelegationCredential"],
        "issuer": principal,
        "issuanceDate": _iso(now),
        "expirationDate": _iso(expires),
        "credentialSubject": {
            "id": agent,
            "actingFor": principal,
            "scopes": scopes,
            "maxActionsPerDay": max_actions,
            "humanConfirmationRequired": HUMAN_CONFIRM,
        },
    }
    sig = _priv(conn, principal).sign(_canon(vc))
    vc["proof"] = {
        "type": "Ed25519JcsSignature",
        "created": _iso(now),
        "verificationMethod": principal + "#" + principal[8:],
        "proofPurpose": "assertionMethod",
        "proofValue": _b64(sig),
    }
    digest = hashlib.sha256(_canon(vc)).hexdigest()
    conn.execute("UPDATE agent_credentials SET status='superseded' WHERE user_id=%s AND status='active'", (user_id,))
    conn.execute(
        "INSERT INTO agent_credentials(id,user_id,agent_did,principal_did,scopes,max_actions,expires_at,"
        "status,vc_json,cred_hash) VALUES(%s,%s,%s,%s,%s,%s,%s,'active',%s,%s)",
        (cid, user_id, agent, principal, ",".join(scopes), max_actions, expires,
         json.dumps(vc, indent=2), digest),
    )
    return cid, digest


# ---------------- signed, hash-chained action log ----------------

def _append(conn, cred, scope, request_id, allowed, detail, human_uid=None):
    conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (cred["id"],))
    prev = conn.execute(
        "SELECT entry_hash FROM agent_action_log WHERE credential_id=%s ORDER BY id DESC LIMIT 1",
        (cred["id"],),
    ).fetchone()
    human_did = _ensure_key(conn, human_uid, "principal") if human_uid else None
    payload = _canon({
        "credential": cred["id"], "agent": cred["agent_did"], "scope": scope,
        "request": request_id, "allowed": bool(allowed), "detail": (detail or "")[:300],
        "ts": _iso(_now()), "prev": prev[0] if prev else "0" * 64, "human": human_did,
    })
    entry_hash = hashlib.sha256(payload).hexdigest()
    agent_sig = _b64(_priv(conn, cred["agent_did"]).sign(entry_hash.encode()))
    human_sig = _b64(_priv(conn, human_did).sign(entry_hash.encode())) if human_did else None
    conn.execute(
        "INSERT INTO agent_action_log(credential_id,user_id,scope,request_id,allowed,payload,entry_hash,"
        "signature,human_did,human_signature) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        (cred["id"], cred["user_id"], scope, request_id, bool(allowed), payload.decode(),
         entry_hash, agent_sig, human_did, human_sig),
    )


def _verify_chain(conn, cred_id):
    rows = conn.execute(
        "SELECT id,payload,entry_hash,signature,human_did,human_signature FROM agent_action_log "
        "WHERE credential_id=%s ORDER BY id",
        (cred_id,),
    ).fetchall()
    prev = "0" * 64
    for rid, payload, entry_hash, sig, human_did, human_sig in rows:
        data = json.loads(payload)
        ok = (
            data["prev"] == prev
            and hashlib.sha256(payload.encode()).hexdigest() == entry_hash
            and _verify_sig(data["agent"], entry_hash.encode(), sig)
            and (not human_did or (human_did == data.get("human") and _verify_sig(human_did, entry_hash.encode(), human_sig or "")))
        )
        if not ok:
            return False, len(rows), rid
        prev = entry_hash
    return True, len(rows), None


# ---------------- public API used by app.py ----------------

def act(user_id, scope, request_id=None, detail="", confirmed_by=None):
    """Check and record one agent action. Returns (allowed, reason). Fails closed."""
    conn = connect_db()
    fresh = None
    try:
        cred = _latest(conn, user_id)
        if cred is None:  # first use: provision a default delegation so nothing breaks
            fresh = _issue(conn, user_id, DEFAULT_SCOPES, DEFAULT_DAYS, DEFAULT_MAX_ACTIONS)
            cred = _latest(conn, user_id)
        allowed, reason = True, "ok"
        if cred["status"] != "active":
            allowed, reason = False, f"The agent's delegation is {cred['status']}. Re-delegate under Agent identity."
        elif cred["expires_at"] <= _now():
            allowed, reason = False, "The agent's delegation has expired. Re-delegate under Agent identity."
        elif scope not in cred["scopes"]:
            allowed, reason = False, f"Scope '{scope}' was not delegated to the agent."
        elif scope in HUMAN_CONFIRM and not confirmed_by:
            allowed, reason = False, f"Scope '{scope}' needs a human approver."
        else:
            used = conn.execute(
                "SELECT COUNT(*) FROM agent_action_log WHERE credential_id=%s AND allowed=TRUE "
                "AND scope LIKE 'helpdesk:%%' AND created_at > %s",
                (cred["id"], _now() - timedelta(days=1)),
            ).fetchone()[0]
            if used >= cred["max_actions"]:
                allowed, reason = False, "The agent reached its daily action limit."
        _append(conn, cred, scope, request_id, allowed,
                detail if allowed else f"DENIED: {reason}",
                human_uid=confirmed_by if scope in HUMAN_CONFIRM else None)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    if fresh:
        _anchor_async("anchor", fresh[0], fresh[1])
    return allowed, reason


def delegate(user_id, scopes, days, max_actions):
    scopes = [s for s in (scopes or []) if s in SCOPES]
    if not scopes:
        return "Choose at least one permission to delegate."
    days = max(1, min(30, int(days or DEFAULT_DAYS)))
    max_actions = max(1, min(500, int(max_actions or DEFAULT_MAX_ACTIONS)))
    conn = connect_db()
    try:
        cid, digest = _issue(conn, user_id, scopes, days, max_actions)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    _anchor_async("anchor", cid, digest)
    note = "dispatch always needs a human approver. " if "helpdesk:dispatch" in scopes else ""
    return f"Delegation issued for {days} day(s), up to {max_actions} actions/day. {note}Previous delegation superseded."


def revoke(user_id):
    conn = connect_db()
    try:
        cred = _latest(conn, user_id)
        if not cred or cred["status"] != "active":
            return "There is no active delegation to revoke."
        conn.execute(
            "UPDATE agent_credentials SET status='revoked', revoked_at=%s WHERE id=%s", (_now(), cred["id"])
        )
        _append(conn, cred, "credential:revoke", None, True, "Revoked by the principal", human_uid=user_id)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    _anchor_async("revoke", cred["id"], cred["cred_hash"])
    return "Delegation revoked. The agent can no longer act until you delegate again."


def render_panel(user_id):
    """Returns (markdown, credential_json) for the Agent identity UI."""
    conn = connect_db()
    try:
        cred = _latest(conn, user_id)
        if not cred:
            return ("No agent identity yet. One is created automatically the first time the helpdesk agent "
                    "runs, or choose permissions below and click **Delegate**.", "")
        ok, count, bad = _verify_chain(conn, cred["id"])
        rows = conn.execute(
            "SELECT scope,allowed,payload,human_did FROM agent_action_log WHERE credential_id=%s "
            "ORDER BY id DESC LIMIT 8", (cred["id"],),
        ).fetchall()
    finally:
        conn.close()
    lines = [
        "### Agent identity",
        f"- **Agent DID:** `{cred['agent_did']}`",
        f"- **Acting for (principal DID):** `{cred['principal_did']}`",
        f"- **Delegation status:** {escape(cred['status'].upper())} · expires {cred['expires_at']:%Y-%m-%d %H:%M} UTC",
        f"- **Permissions:** {', '.join(f'`{s}`' for s in cred['scopes'])}",
        f"- **Daily action limit:** {cred['max_actions']}",
        f"- **Human approval required for:** {', '.join(f'`{s}`' for s in HUMAN_CONFIRM)}",
        f"- **On-chain anchor:** {cred['anchor_tx'] or 'not anchored (chain not configured or pending)'}",
    ]
    if cred["revoke_tx"]:
        lines.append(f"- **On-chain revocation:** {cred['revoke_tx']}")
    lines.append(
        f"- **Signed log integrity:** {'✅ verified' if ok else f'⛔ tampering detected at entry {bad}'} ({count} entries)"
    )
    if rows:
        lines.append("\n**Recent agent actions (newest first)**")
        for scope, allowed, payload, human in rows:
            d = json.loads(payload)
            co = " · co-signed by human" if human else ""
            lines.append(f"- {'✅' if allowed else '⛔'} `{escape(scope)}` · {d['ts']}{co} · {escape(d['detail'])}")
    return "\n".join(lines), cred["vc_json"]


# ---------------- optional EVM testnet anchoring ----------------

_ABI = [
    {"name": "anchor", "type": "function", "stateMutability": "nonpayable",
     "inputs": [{"name": "digest", "type": "bytes32"}], "outputs": []},
    {"name": "revoke", "type": "function", "stateMutability": "nonpayable",
     "inputs": [{"name": "digest", "type": "bytes32"}], "outputs": []},
    {"name": "status", "type": "function", "stateMutability": "view",
     "inputs": [{"name": "digest", "type": "bytes32"}],
     "outputs": [{"name": "anchored", "type": "bool"}, {"name": "revoked", "type": "bool"}]},
]
_chain_lock = threading.Lock()


def _chain():
    rpc, key, addr = (os.environ.get(k) for k in ("CHAIN_RPC_URL", "CHAIN_PRIVATE_KEY", "REGISTRY_ADDRESS"))
    if not (rpc and key and addr):
        return None
    from web3 import Web3
    w3 = Web3(Web3.HTTPProvider(rpc, request_kwargs={"timeout": 12}))
    return w3, w3.eth.account.from_key(key), w3.eth.contract(address=Web3.to_checksum_address(addr), abi=_ABI)


def _anchor_async(kind, cred_id, digest_hex):
    """Fire-and-forget so the helpdesk never waits for a block."""
    if not os.environ.get("CHAIN_RPC_URL"):
        return

    def work():
        try:
            c = _chain()
            if not c:
                return
            w3, acct, contract = c
            with _chain_lock:
                fn = getattr(contract.functions, kind)(bytes.fromhex(digest_hex))
                tx = fn.build_transaction({
                    "from": acct.address,
                    "nonce": w3.eth.get_transaction_count(acct.address),
                    "chainId": w3.eth.chain_id,
                })
                signed = acct.sign_transaction(tx)
                raw = getattr(signed, "raw_transaction", None) or signed.rawTransaction
                tx_hash = w3.eth.send_raw_transaction(raw).hex()
            column = "anchor_tx" if kind == "anchor" else "revoke_tx"
            conn = connect_db()
            try:
                conn.execute(f"UPDATE agent_credentials SET {column}=%s WHERE id=%s", (tx_hash, cred_id))
                conn.commit()
            finally:
                conn.close()
        except Exception as error:
            print("AGENT IDENTITY ANCHOR FAILED:", repr(error), flush=True)

    threading.Thread(target=work, daemon=True).start()


def verify_public(vc_text):
    """Anyone can paste a delegation credential and check it without a login."""
    try:
        vc = json.loads(vc_text or "")
        proof = vc.pop("proof")
        issuer = vc["issuer"]
        if not _verify_sig(issuer, _canon(vc), proof["proofValue"]):
            return "⛔ **Invalid signature.** This credential was not issued by the DID it names."
        vc["proof"] = proof
        digest = hashlib.sha256(_canon(vc)).hexdigest()
        expired = datetime.strptime(vc["expirationDate"], "%Y-%m-%dT%H:%M:%SZ") <= _now()
        subject = vc["credentialSubject"]
    except Exception:
        return "⛔ Paste a complete credential JSON as shown above."
    out = [
        "✅ **Signature valid** for issuer " + f"`{escape(issuer)}`",
        f"- Agent: `{escape(subject['id'])}`",
        f"- Permissions: {', '.join(f'`{escape(s)}`' for s in subject['scopes'])}",
        f"- {'⛔ Expired' if expired else '✅ Not expired'} ({escape(vc['expirationDate'])})",
    ]
    try:
        c = _chain()
        if c:
            anchored, revoked = c[2].functions.status(bytes.fromhex(digest)).call()
            state = ("⛔ REVOKED" if revoked else "✅ anchored, not revoked") if anchored else "⚠️ not anchored"
            out.append("- On-chain registry: " + state)
        else:
            conn = connect_db()
            try:
                row = conn.execute("SELECT status FROM agent_credentials WHERE cred_hash=%s", (digest,)).fetchone()
            finally:
                conn.close()
            out.append(f"- MindSort registry status (chain not configured): {escape(row[0]) if row else 'unknown'}")
    except Exception as error:
        out.append(f"- Revocation check unavailable: {escape(type(error).__name__)}")
    return "\n".join(out)
