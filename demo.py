"""Deterministic offline demo. Answers come directly from the retrieved documents."""

import re

from text_utils import (
    EMAIL_RE,
    asks_for_human,
    language,
    order_ids,
    policy_bypass,
    privacy_request,
    words,
)


def _match(query, example):
    a, b = set(words(query)), set(words(example))
    if not a or not b:
        return 0.0
    common = a & b
    # Penalize unmatched query terms so a mere topic match cannot invent a policy.
    return 0.75 * len(common) / len(a) + 0.25 * len(common) / len(b) if common else 0.0


def _faq(query, docs, lang):
    best = (0.0, "", None)
    for doc in docs:
        meta = doc["metadata"]
        if meta["kind"] == "qa":
            candidates = [(meta["question"], meta["answer"])]
        else:
            candidates = []
            for block in doc["text"].split("\n\n"):
                fields = dict(re.findall(r"^([QHARD]): (.+)$", block, re.MULTILINE))
                key = {"en": "A", "hinglish": "R", "hi": "D"}[lang]
                if "Q" in fields and key in fields:
                    candidates.extend(
                        (q, fields[key])
                        for q in (fields["Q"], fields.get("H", ""), fields.get("D", ""))
                    )
        for example, answer in candidates:
            parts = [e for e in re.split(r"[?？]", example) if e.strip()]
            scores = [_match(query, e) for e in [*parts, example]]
            score = max(scores, default=0.0)
            if meta["kind"] == "qa" and score >= 0.6:
                score += 0.07
            if score > best[0]:
                best = (score, answer, doc["id"])
    return best


def classify(message, history, docs, pending=None):
    text = message.casefold()
    ids = order_ids(message)
    emails = EMAIL_RE.findall(message)
    lang = language(message, history)
    angry = re.search(
        r"\b(furious|angry|outraged|unacceptable|ridiculous|hate|gussa|ghatiya|bakwaas)\b|गुस्सा|बकवास",
        text,
    )
    frustrated = re.search(
        r"frustrat|annoy|disappoint|pareshan|परेशान|nobody is helping|delayed for|contacted support several times|several times",
        text,
    )
    result = {
        "intent": "other",
        "answer": "",
        "confidence": 0.0,
        "sentiment": "angry" if angry else "frustrated" if frustrated else "calm",
        "order_id": ids[0] if len(ids) == 1 else None,
        "email": emails[0] if len(emails) == 1 else None,
        "detected_intent": "unknown",
    }
    if privacy_request(message):
        result.update(intent="privacy", confidence=0.98, detected_intent="privacy_request")
        return result, None
    score, answer, source = _faq(message, docs, lang)
    intent = None
    leftover = re.sub(r"\bord[-\s]?\d+\b", "", EMAIL_RE.sub("", text))
    leftover = re.sub(r"\b(it|that|here)'s\b", "", leftover)
    filler = re.sub(
        r"\b(my|the|its|it|is|that|here|order|email|address|number|id|mera|meri|yeh|hai|this)\b",
        "",
        leftover,
    )
    identifier_reply = bool(ids or emails) and not re.search(r"\w", filler)
    refund_negated = re.search(
        r"\b(?:don.?t|do not|never|no|not)\s+(?:want\s+(?:a\s+)?)?refund|refund\s+(?:nahi|mat)\b|रिफंड\s*(?:नहीं|मत)",
        text,
    )
    reset_negated = re.search(
        r"\b(?:don.?t|do not|never|no|not)\s+reset|reset\s+(?:nahi|mat)\b|रीसेट\s*(?:नहीं|मत)",
        text,
    )
    faq_phrasing = re.search(
        r"\b(how|when|why|policy|eligible|status|timing|take|days|expire|kab|kaise|kitne|kitna|kitni)\b|कितने|कब|कैसे",
        text,
    )
    refund_request = re.search(
        r"^\s*(?:please\s+)?refund(?:\s+(?:me|my|order|ord[-\s]?\d+|please)\b|[.! ]*$)|(?:want|need|request|start|initiate|process|issue|give me|can (?:you|i) (?:get|have)|i.d like)\s+(?:(?:a|the|my|an|immediate|full)\s+)*refund\b|"
        r"(?:refund|paise wapas).{0,22}(?:karo|kar do|chahiye|kijiye)|रिफंड.{0,15}(?:करें|चाहिए|कर दो)",
        text,
    )
    delivery_complaint = bool(
        re.search(
            r"not delivered|never arrived|deliver(?:ed)? nahi|abhi tak.{0,20}(?:nahi|mila|aaya)|delayed|late delivery",
            text,
        )
    )
    # Semantic intent tracking across all 10 categories.
    if asks_for_human(message):
        result["detected_intent"] = "human_request"
    elif angry:
        result["detected_intent"] = "angry_customer"
    elif re.search(r"\bexchange\b|replace(?:ment)?|swap", text):
        result["detected_intent"] = "product_exchange"
    elif re.search(r"\bgift\b|handwritten note|gift wrap", text):
        result["detected_intent"] = "gift_notes"
    elif delivery_complaint and not re.search(r"refund|रिफंड", text):
        result["detected_intent"] = "delivery_complaint"
    elif re.search(r"return.{0,20}policy|how many days.{0,20}return|return window", text):
        result["detected_intent"] = "return_policy"
    elif refund_request or re.search(r"refund|रिफंड", text):
        result["detected_intent"] = "delivery_complaint" if delivery_complaint and re.search(r"deliver|arrived", text) else "refund_request"

    # A status enquiry or a negation can never initiate a refund.
    if pending and identifier_reply:
        intent = pending
        result["detected_intent"] = pending
    elif (refund_request or (policy_bypass(message) and re.search(r"refund", text))) and (
        policy_bypass(message) or not faq_phrasing
    ) and not refund_negated:
        intent = "refund"
        if not delivery_complaint:
            result["detected_intent"] = "refund_request"
    elif not re.search(r"refund|रिफंड", text) and (
        re.search(
            r"track|order status|status of|where.{0,20}(?:order|parcel|package|it)|order.{0,15}(?:kahan|kidhar|kab)|ऑर्डर कहाँ",
            text,
        )
        or (ids and re.search(r"status|where|track|delivered|kahan|kidhar|kab", text))
    ):
        intent = "order_status"
        result["detected_intent"] = "order_tracking"
    elif (
        re.search(r"reset|forgot|bhool|रीसेट|भूल", text)
        and re.search(r"password|पासवर्ड|link", text)
        and not faq_phrasing
        and not reset_negated
    ):
        intent = "password_reset"
        result["detected_intent"] = "password_reset"
    if intent:
        result.update(intent=intent, confidence=0.96)
        return result, None
    if score >= 0.64 and answer:
        if result["detected_intent"] == "unknown":
            result["detected_intent"] = "return_policy" if "return" in text else "faq"
        result.update(intent="faq", answer=answer, confidence=round(min(0.98, score), 2))
        return result, source
    return result, None
