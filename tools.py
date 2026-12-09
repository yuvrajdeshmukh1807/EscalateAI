"""Local-only store tools. The JSON fixture seeds a writable order ledger."""

import json
import os
import tempfile
import uuid
from pathlib import Path

import settings
from filelock import FileLock
from text_utils import EMAIL_RE


def _write_orders(path, orders):
    # Close before replacing on Windows. Both paths reside on the same volume.
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(orders, tmp, ensure_ascii=False, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _access(order_id, refund=False):
    state = settings.STATE
    state.mkdir(parents=True, exist_ok=True)
    path = state / "orders.json"
    with FileLock(str(path) + ".lock", timeout=15):
        if not path.exists():
            orders = json.loads(settings.SEED_ORDERS.read_text(encoding="utf-8"))
            _write_orders(path, orders)
        else:
            orders = json.loads(path.read_text(encoding="utf-8"))
        order = next((o for o in orders if o["id"] == order_id.upper()), None)
        if not order:
            return {"ok": False, "code": "missing_order", "order_id": order_id}
        if not refund:
            return {
                "ok": True,
                "code": "status",
                "order_id": order["id"],
                "status": order["status"],
                "delivery_date": order["delivery_date"],
            }
        if order.get("refund_reference"):
            return {
                "ok": True,
                "code": "already_refunded",
                "order_id": order["id"],
                "reference": order["refund_reference"],
            }
        if not order["refundable"]:
            return {"ok": False, "code": "ineligible", "order_id": order["id"]}
        ref = "RF-" + uuid.uuid4().hex[:10].upper()
        order.update(refundable=False, status="refund_initiated", refund_reference=ref)
        _write_orders(path, orders)
        return {"ok": True, "code": "refunded", "order_id": order["id"], "reference": ref}


def order_status(order_id):
    return _access(order_id)


def process_refund(order_id):
    return _access(order_id, refund=True)


def reset_password(email):
    if not EMAIL_RE.fullmatch(email):
        return {"ok": False, "code": "invalid_email"}
    return {"ok": True, "code": "reset", "email": email}
