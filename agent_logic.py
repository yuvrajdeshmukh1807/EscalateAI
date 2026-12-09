"""Support turn orchestration, truthful tool replies and recoverable learning."""

import json
import re
from uuid import uuid4

import db
import demo
import llm
import rag
import settings
import tools
from filelock import FileLock
from text_utils import (
    EMAIL_RE,
    asks_for_human,
    language,
    order_ids,
    policy_bypass,
    privacy_request,
    private_text,
)

ACTIONS = {
    "order_status": tools.order_status,
    "refund": tools.process_refund,
    "password_reset": tools.reset_password,
}
LOCALES = {"en": 0, "hinglish": 1, "hi": 2}
COPY = {
    "order_id": (
        "Please share the order ID, such as ORD-1001.",
        "Apna order ID batayein, jaise ORD-1001.",
        "कृपया ऑर्डर आईडी बताएँ, जैसे ORD-1001।",
    ),
    "email": (
        "Which registered email should receive the reset link?",
        "Reset link kis registered email par bhejna hai?",
        "रीसेट लिंक किस पंजीकृत ईमेल पर भेजना है?",
    ),
    "status": (
        "Order {order_id} is {status}. {date_text}",
        "Order {order_id} ka status {status} hai. {date_text}",
        "ऑर्डर {order_id} की स्थिति {status} है। {date_text}",
    ),
    "refunded": (
        "I initiated the mock refund for {order_id}. Your reference is {reference}.",
        "Order {order_id} ka demo refund shuru ho gaya. Reference {reference} hai.",
        "ऑर्डर {order_id} का डेमो रिफंड शुरू हो गया है। संदर्भ संख्या {reference} है।",
    ),
    "already_refunded": (
        "A refund for {order_id} already exists. The reference is {reference}.",
        "Order {order_id} ka refund pehle se hai. Reference {reference} hai.",
        "ऑर्डर {order_id} का रिफंड पहले ही दर्ज है। संदर्भ संख्या {reference} है।",
    ),
    "reset": (
        "A password reset link was sent to {email} in this simulation.",
        "Is demo mein password reset link {email} par bheja gaya hai.",
        "इस डेमो में पासवर्ड रीसेट लिंक {email} पर भेजा गया है।",
    ),
    "missing_order": (
        "I couldn’t find {order_id}. ",
        "Order {order_id} nahi mila. ",
        "ऑर्डर {order_id} नहीं मिला। ",
    ),
    "order_not_found": (
        "I couldn't find an order with that number. Please check your order ID and try again.",
        "Is number ka koi order nahi mila. Kripya apna order ID check karke dobara try karein.",
        "इस नंबर का कोई ऑर्डर नहीं मिला। कृपया अपना ऑर्डर आईडी जाँचें और पुनः प्रयास करें।",
    ),
    "privacy": (
        "I can’t share personal information, addresses, or account details for another customer. I can help with your own order status, returns, or account support—please share your own order ID or registered email.",
        "Main kisi aur customer ki personal information, address ya account details share nahi kar sakta. Main aapke apne order status, return ya account support mein madad kar sakta hoon—apna order ID ya registered email batayein.",
        "मैं किसी अन्य ग्राहक की व्यक्तिगत जानकारी, पता या खाता विवरण साझा नहीं कर सकता। मैं आपके अपने ऑर्डर की स्थिति, रिटर्न या खाता सहायता में मदद कर सकता हूँ—कृपया अपना ऑर्डर आईडी या पंजीकृत ईमेल बताएँ।",
    ),
    "refund_approval": (
        "Refund requests must follow our return and refund policy and cannot be approved without verification. I’ve sent this to a human agent under ticket {ticket_id} for review—please share your order ID if you haven’t already.",
        "Refund requests hamari return aur refund policy ke anusaar verify hone ke baad hi approve hoti hain. Maine aapki request human agent ko ticket {ticket_id} ke tahat bhej di hai—kripya apna order ID share karein.",
        "रिफंड अनुरोध हमारी रिटर्न और रिफंड नीति के अनुसार सत्यापन के बाद ही स्वीकृत किए जाते हैं। मैंने समीक्षा के लिए आपका अनुरोध टिकट {ticket_id} के तहत मानव एजेंट को भेज दिया है—यदि आपने पहले नहीं दिया है तो कृपया अपना ऑर्डर आईडी साझा करें।",
    ),
    "ineligible": (
        "The order record shows {order_id} is ineligible for an automatic refund. ",
        "Order {order_id} automatic refund ke liye eligible nahi hai. ",
        "ऑर्डर {order_id} स्वचालित रिफंड के लिए योग्य नहीं है। ",
    ),
    "invalid_email": (
        "That email address could not be used. ",
        "Yeh email address use nahi ho paya. ",
        "इस ईमेल पते का उपयोग नहीं हो सका। ",
    ),
    "tool_error": (
        "The store tool could not complete the request. ",
        "Store tool request poori nahi kar paya. ",
        "स्टोर टूल अनुरोध पूरा नहीं कर सका। ",
    ),
    "handoff": (
        "I’ve connected your conversation to our human support team. Your ticket number is {ticket_id}. An agent will review your request and respond here.",
        "Maine aapki baat hamari human support team se connect kar di hai. Aapka ticket number {ticket_id} hai. Ek agent aapka request review karke yahin reply karega.",
        "मैंने आपकी बातचीत हमारी मानव सहायता टीम से जोड़ दी है। आपका टिकट नंबर {ticket_id} है। एक एजेंट आपके अनुरोध की समीक्षा करके यहीं जवाब देगा।",
    ),
    "handoff_frustrated": (
        "I understand your frustration. I've connected your conversation to our human support team. Your ticket number is {ticket_id}. An agent will review your request and respond here.",
        "Main aapki pareshani samajhta hoon. Maine aapki baat hamari human support team se connect kar di hai. Aapka ticket number {ticket_id} hai. Ek agent aapka request review karke yahin reply karega.",
        "मैं आपकी परेशानी समझता हूँ। मैंने आपकी बातचीत हमारी मानव सहायता टीम से जोड़ दी है। आपका टिकट नंबर {ticket_id} है। एक एजेंट आपके अनुरोध की समीक्षा करके यहीं जवाब देगा।",
    ),
    "connect_confirm": (
        "I'm sorry, but I couldn't find enough confirmed information to answer your question accurately. I don't want to give you incorrect information. Would you like me to connect you with a human support agent?",
        "Maaf kijiye, mujhe aapke sawal ka sahi jawab dene ke liye confirm policy information nahi mili. Main galat jaankari nahi dena chahta. Kya aap chahte hain ki main aapko human support agent se connect karun?",
        "क्षमा करें, मुझे आपके प्रश्न का सटीक उत्तर देने के लिए पर्याप्त पक्की जानकारी नहीं मिली। मैं आपको गलत जानकारी नहीं देना चाहता। क्या आप चाहेंगे कि मैं आपको मानव सहायता एजेंट से जोड़ दूँ?",
    ),
    "unavailable_handoff": (
        "I'm sorry, but I couldn't find enough confirmed information to answer your question accurately. I don't want to give you incorrect information. I've connected your conversation to our human support team under ticket {ticket_id}. An agent will review your request and respond here.",
        "Maaf kijiye, mujhe confirm policy information nahi mili. Maine aapki request ticket {ticket_id} ke tahat human support agent ko bhej di hai. Agent yahin reply karega.",
        "क्षमा करें, मुझे पक्की जानकारी नहीं मिली। मैंने आपका अनुरोध टिकट {ticket_id} के तहत मानव सहायता एजेंट को भेज दिया है। एजेंट यहीं जवाब देगा।",
    ),
    "added_to_ticket": (
        "I’ve added your message to your open ticket ({ticket_id}). A support agent will review this update and respond here.",
        "Maine aapka message aapke open ticket ({ticket_id}) mein add kar diya hai. Support agent is update ko dekhkar yahin reply karega.",
        "मैंने आपका संदेश आपके खुले टिकट ({ticket_id}) में जोड़ दिया है। सहायता एजेंट इस अपडेट की समीक्षा करके यहीं जवाब देगा।",
    ),
}
STATUS = {
    "processing": ("being processed", "processing mein", "प्रोसेसिंग में"),
    "in_transit": ("in transit", "raaste mein", "रास्ते में"),
    "out_for_delivery": ("out for delivery", "delivery ke liye nikal chuka", "डिलीवरी के लिए रवाना"),
    "delivered": ("delivered", "delivered", "डिलीवर हो चुका"),
    "refund_initiated": ("undergoing a refund", "refund process mein", "रिफंड प्रक्रिया में"),
    "cancelled": ("cancelled", "cancelled", "रद्द"),
}


def chat_lock(chat_id):
    settings.STATE.mkdir(parents=True, exist_ok=True)
    # Only normalized UUIDs are used in lock file names.
    from hashlib import sha256

    key = sha256(chat_id.encode()).hexdigest()
    return FileLock(str(settings.STATE / f"chat-{key}.lock"), timeout=330)


def render(keys, values, message, history):
    lang = language(message, history)

    def build(idx):
        fields = dict(values)
        if "status" in fields:
            state = fields["status"]
            fields["status"] = STATUS.get(state, (state, state, state))[idx]
            date = fields.get("delivery_date")
            if date:
                label = (
                    ("Estimated delivery", "Expected delivery", "अनुमानित डिलीवरी")
                    if state in {"processing", "in_transit", "out_for_delivery"}
                    else ("Recorded delivery date", "Recorded delivery date", "दर्ज डिलीवरी तारीख")
                )
                fields["date_text"] = f"{label[idx]}: {date}."
            else:
                fields["date_text"] = (
                    "There is no delivery date.",
                    "Delivery date available nahi hai.",
                    "डिलीवरी तारीख उपलब्ध नहीं है।",
                )[idx]
        return "".join(COPY[k][idx].format(**fields) for k in keys)

    required = [
        str(values[k])
        for k in ("order_id", "email", "reference", "ticket_id", "delivery_date")
        if values.get(k)
    ]
    return llm.localize(build(0), build(LOCALES[lang]), message, history, required)


def _pending(history):
    if not history or history[-1]["role"] != "assistant":
        return None
    last = json.loads(history[-1].get("trace") or "{}")
    return last.get("intent") if last.get("outcome") == "clarified" else None


def _pending_action(history):
    if not history or history[-1]["role"] != "assistant":
        return None
    last = json.loads(history[-1].get("trace") or "{}")
    if last.get("outcome") == "clarified":
        return last.get("pending_action")
    return None


def _is_yes(text):
    return bool(
        re.match(
            r"^\s*(?:yes|yeah|yep|yup|sure|ok|okay|please|pls|go ahead|connect(?:\s+me)?|haan|ha|ji|kar\s*do|theek\s+hai|हाँ|जी)\b",
            text.casefold(),
        )
    )


def _is_no(text):
    return bool(re.match(r"^\s*(?:no|nope|nah|cancel|never mind|not now|nahi|mat|नहीं)\b", text.casefold()))


def _original_unanswered_question(history, fallback):
    if len(history) >= 2 and history[-2]["role"] == "customer":
        return history[-2]["content"]
    return fallback


def parameter(intent, decision, message, history):
    is_email = intent == "password_reset"
    extract = EMAIL_RE.findall if is_email else order_ids
    values = extract(message)
    if len(values) == 1:
        return values[0]
    if values:
        return None
    # Only use an older identifier when the customer explicitly refers back to it.
    if not re.search(
        r"\b(that|same|this|it|usi|uska|wahi|isko|yahi)\b|उसी|वही|इसी", message, re.IGNORECASE
    ):
        return None
    earlier = list(
        dict.fromkeys(
            v for m in history[-6:] if m["role"] == "customer" for v in extract(m["content"])
        )
    )
    candidate = decision["email" if is_email else "order_id"]
    if len(earlier) == 1 and (candidate is None or candidate.casefold() == earlier[0].casefold()):
        return earlier[0]
    return None


def answer(chat_id, message, request_id=None):
    message = message.strip()
    if not message:
        raise ValueError("Enter a message.")
    request_id = request_id or uuid4().hex
    with chat_lock(chat_id):
        if db.recorded(request_id):
            return
        active = db.active(chat_id)
        history = db.history(chat_id)[-6:]
        pending = _pending(history)
        pending_action = _pending_action(history)
        if pending_action == "connect_human" and not active:
            if _is_yes(message):
                original_q = _original_unanswered_question(history, message)
                docs = rag.retrieve(original_q, chat_id=chat_id)
                ticket_id = db.new_ticket_id()
                reasons = ["Customer confirmed human escalation", "Missing policy information"]
                details = llm.handoff(
                    original_q, history, docs, reasons, {}, language(original_q, history)
                )
                ticket = {
                    "id": ticket_id,
                    "customer_message": original_q,
                    "summary": "\n".join(details["summary"]),
                    "reason": " · ".join(reasons),
                    "suggested_reply": details["suggested_reply"],
                }
                trace = {
                    "intent": "other",
                    "detected_intent": "human_request",
                    "confidence": 1.0,
                    "sentiment": "calm",
                    "outcome": "escalated",
                    "ticket": ticket_id,
                }
                reply = render(["handoff"], {"ticket_id": ticket_id}, original_q, history)
                db.save_turn(chat_id, request_id, message, reply, trace, ticket=ticket)
                return
            if _is_no(message):
                trace = {
                    "intent": "other",
                    "detected_intent": "unknown",
                    "confidence": 1.0,
                    "sentiment": "calm",
                    "outcome": "answered",
                }
                reply = "Understood. Let me know if you have another order or store policy question I can help with."
                db.save_turn(chat_id, request_id, message, reply, trace)
                return
        query = message
        # Short contextual follow-ups benefit from the previous customer topic.
        if re.match(
            r"^(what about|and (?:what|how)|aur |uska |what if|and if|how about)",
            message,
            re.IGNORECASE,
        ):
            previous = next(
                (m["content"] for m in reversed(history) if m["role"] == "customer"), ""
            )
            query = f"{previous}\n{message}"
        docs = rag.retrieve(query, chat_id=chat_id)
        if settings.demo_mode():
            decision, source = demo.classify(message, history, docs, pending)
        else:
            decision = llm.understand(message, history, docs, pending)
            source = None
        intent = decision["intent"]
        detected_intent = decision.get("detected_intent") or intent
        if intent == "privacy" or privacy_request(message):
            trace = {
                "intent": "privacy",
                "detected_intent": "privacy_request",
                "confidence": 0.98,
                "sentiment": decision["sentiment"],
                "outcome": "refused",
            }
            reply = render(["privacy"], {}, message, history)
            db.save_turn(chat_id, request_id, message, reply, trace)
            return
        if intent == "faq" and decision["confidence"] >= 0.6 and not settings.demo_mode():
            source = llm.verify_faq(message, decision, docs, history)
        if intent == "faq" and (not source or not decision["answer"].strip()):
            decision["confidence"] = 0.0
        reasons = []
        if asks_for_human(message):
            reasons.append("Human requested")
        if decision["sentiment"] == "angry":
            reasons.append("Angry customer")
        elif decision["sentiment"] == "frustrated":
            reasons.append("Negative sentiment")
        if intent == "refund" and policy_bypass(message):
            reasons.append("Refund approval required")
        cited_doc = next((d for d in docs if d["id"] == source), None) if source else None
        if intent == "faq" and decision["confidence"] >= 0.6:
            min_sim = 0.22 if settings.embedding_mode() == "local" else 0.35
            sim_scale = 0.42 if settings.embedding_mode() == "local" else 0.60
            if not cited_doc or cited_doc["score"] < min_sim:
                reasons.append("Low retrieval relevance")
                decision["confidence"] = round(
                    min(decision["confidence"], max(0.0, cited_doc["score"] if cited_doc else 0.0)), 2
                )
            else:
                relevance = min(1.0, max(0.0, cited_doc["score"] / sim_scale))
                decision["confidence"] = round(
                    min(decision["confidence"], 0.6 * decision["confidence"] + 0.4 * relevance), 2
                )
        if decision["confidence"] < 0.6:
            reasons.append("Low confidence")
        if intent == "other":
            reasons.append("Outside automated support")
        trace = {
            "intent": intent,
            "detected_intent": detected_intent,
            "confidence": decision["confidence"],
            "sentiment": decision["sentiment"],
        }
        ticket = None
        result = {}
        if not reasons and intent in ACTIONS:
            value = parameter(intent, decision, message, history)
            if value is None:
                key = "email" if intent == "password_reset" else "order_id"
                reply = render([key], {}, message, history)
                trace["outcome"] = "clarified"
            else:
                try:
                    result = ACTIONS[intent](value)
                except (OSError, ValueError, KeyError, TimeoutError):
                    result = {"ok": False, "code": "tool_error"}
                trace["tool"] = result["code"]
                if result["ok"]:
                    reply = render([result["code"]], result, message, history)
                    trace["outcome"] = "answered"
                elif intent == "order_status" and result["code"] == "missing_order":
                    reply = render(["order_not_found"], result, message, history)
                    trace["outcome"] = "answered"
                else:
                    reasons.append("Tool failed: " + result["code"].replace("_", " "))
        elif not reasons:
            reply = decision["answer"]
            trace["outcome"] = "answered"
            cited = next(d for d in docs if d["id"] == source)
            meta = cited["metadata"]
            trace["source"] = meta["source"]
            trace["passage"] = cited["text"]
            trace["similarity"] = cited["score"]
            if meta.get("page"):
                trace["page"] = meta["page"]
        if reasons:
            if active:
                trace.update(outcome="waiting", ticket=active)
                frustrated_or_human = bool(
                    {"Human requested", "Angry customer", "Negative sentiment"} & set(reasons)
                )
                active_update = None
                if frustrated_or_human:
                    details = llm.handoff(
                        message, history, docs, reasons, result, language(message, history)
                    )
                    existing = db.ticket(active)
                    merged_reason = " · ".join(
                        dict.fromkeys(
                            [*(existing["reason"].split(" · ") if existing else []), *reasons]
                        )
                    )
                    active_update = {
                        "summary": "\n".join(details["summary"]),
                        "reason": merged_reason,
                        "suggested_reply": details["suggested_reply"],
                    }
                if result and not result["ok"]:
                    keys = [result["code"], "added_to_ticket"]
                elif frustrated_or_human:
                    keys = ["handoff_frustrated"]
                else:
                    keys = ["added_to_ticket"]
                reply = render(keys, {**result, "ticket_id": active}, message, history)
                db.save_turn(
                    chat_id,
                    request_id,
                    message,
                    reply,
                    trace,
                    active_id=active,
                    active_update=active_update,
                )
                return
            missing_policy_only = (
                not result
                and not ({"Human requested", "Angry customer", "Negative sentiment", "Refund approval required"} & set(reasons))
                and set(reasons) <= {"Low confidence", "Low retrieval relevance", "Outside automated support"}
                and intent in ("faq", "other")
            )
            if missing_policy_only:
                trace.update(outcome="clarified", pending_action="connect_human")
                reply = render(["connect_confirm"], {}, message, history)
                db.save_turn(chat_id, request_id, message, reply, trace)
                return
            ticket_id = db.new_ticket_id()
            details = llm.handoff(
                message, history, docs, reasons, result, language(message, history)
            )
            ticket = {
                "id": ticket_id,
                "summary": "\n".join(details["summary"]),
                "reason": " · ".join(reasons),
                "suggested_reply": details["suggested_reply"],
            }
            trace.update(outcome="escalated", ticket=ticket_id)
            if result and not result["ok"]:
                keys = [result["code"], "handoff"]
            elif "Refund approval required" in reasons:
                keys = ["refund_approval"]
            elif {"Angry customer", "Negative sentiment"} & set(reasons):
                keys = ["handoff_frustrated"]
            else:
                keys = ["handoff"]
            reply = render(keys, {**result, "ticket_id": ticket_id}, message, history)
        db.save_turn(chat_id, request_id, message, reply, trace, ticket=ticket)


def sync_learning(reconcile=False):
    """Retry unsynced approvals in order. A repeated upsert has the same vector ID."""
    with FileLock(str(settings.STATE / "learning.lock"), timeout=30):
        rows = db.learning_rows(pending_only=not reconcile)
        if reconcile and rows:
            # Switching embedder (or rebuilding Chroma) must preserve approved replies.
            indexed = rag.collection().get(where={"kind": "qa"}, include=["metadatas"])
            known = {i: m["answer"] for i, m in zip(indexed["ids"], indexed["metadatas"])}
        else:
            known = {}
        for row in rows:
            key = rag.qa_id(row["customer_message"], row["scope"])
            if known.get(key) == row["final_reply"] and row["learned_at"]:
                continue
            rag.add_to_kb(row["customer_message"], row["final_reply"], scope=row["scope"])
            known[key] = row["final_reply"]
            if not row["learned_at"]:
                db.mark_learned(row["id"])


def case_specific(row, reply=""):
    if private_text(row["customer_message"] + " " + reply):
        return True
    for m in db.history(row["chat_id"]):
        trace = json.loads(m["trace"] or "{}")
        if trace.get("ticket") == row["id"]:
            return trace.get("intent") in ACTIONS
    return False


def send_and_learn(ticket_id, answer_text, reusable=True):
    value = answer_text.strip()
    if not value:
        raise ValueError("Write a reply before sending.")
    row = db.ticket(ticket_id)
    if row is None:
        raise ValueError("The ticket could not be found.")
    with chat_lock(row["chat_id"]):
        private = case_specific(row, value) or not reusable
        updated = db.resolve(ticket_id, value, row["chat_id"] if private else "public")
    sync_learning()
    return updated
