"""Small bilingual vocabulary for local retrieval and readable fallback messages."""

import hashlib
import itertools
import math
import re
import unicodedata
from collections import Counter

ORDER_RE = re.compile(r"\bORD[-\s]?(\d{4,8})\b", re.IGNORECASE)
EMAIL_RE = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE)
STOP_WORDS = """a an the my our us me your you i it do does is are am will would could can
at on in for and or if of with from has have how what which where when want need about
please tell get many much really just explain company store s t m re ve ll d q h r
hai hain kya ka ke ki ko ke liye mera meri mujhe aap se aur kar sakte sakta
sakti ho kaise mein mai hoga kab kahan should we be to any there offer available"""
SKIP = set(STOP_WORDS.split())
GROUPS = {
    "refund": "refund refunds refunded reimbursement reimburse paisa paise रिफंड",
    "return": "return returns returning returned wapas वापसी",
    "time": "time day days week weeks month months long duration period timing window din ghante mahine kitne कितने दिन घंटे महीने",
    "payment": "payments payment pay paying bhugtan भुगतान",
    "shipping": "shipping shipment ship delivery deliver courier डिलीवरी",
    "cost": "cost costs charges charge fee fees price pricing kitna shulk शुल्क",
    "password": "password passwords passcode पासवर्ड",
    "warranty": "warranty warranties guarantee वारंटी",
    "cancel": "cancel cancellation cancelling canceling रद्द",
    "tracking": "track tracking whereabouts status स्तिथि स्थिति",
    "gift": "gift gifting present presents gifts तोहफा",
    "note": "note notes message greeting greetings card handwritten",
    "include": "include included add attach enclose insert pack",
    "damaged": "damaged damage broken defective faulty toota नुकसान",
    "international": "international internationally overseas abroad globally",
    "method": "methods method types options accepted accept",
    "address": "address pata पता",
    "invoice": "invoice invoices receipt receipts bill bills बिल",
    "package": "package parcel parcels box packaging packages पैकिंग",
    "exchange": "exchange exchanges swap replacement replace",
    "item": "item items product products goods सामान उत्पाद",
    "purchase": "purchase purchased buy bought",
    "policy": "policy policies guideline guidelines rule rules नियम नीति",
    "wrapping": "wrap wrapping giftwrap",
}
ALIASES = {word: key for key, words in GROUPS.items() for word in [key, *words.split()]}


def words(text):
    raw = re.findall(r"[\w\u0900-\u097f]+", unicodedata.normalize("NFKC", text).casefold())
    return [ALIASES.get(w, w) for w in raw if w not in SKIP]


def embed(text, size=1024):
    """L2-normalized signed feature hashing of words and neighboring word pairs."""
    tokens = words(text)
    counts = Counter(tokens)
    pairs = Counter(f"{a}/{b}" for a, b in itertools.pairwise(tokens))
    vec = [0.0] * size
    for features, weight in ((counts, 1.0), (pairs, 0.40)):
        for term, count in features.items():
            h = int.from_bytes(hashlib.blake2s(term.encode(), digest_size=4).digest(), "big")
            vec[h % size] += (1 if h & 0x80000000 else -1) * weight * (1 + math.log(count))
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def language(message, history=()):
    """Local templates support English, Roman Hindi and Devanagari Hindi."""
    text = message
    if not words(ORDER_RE.sub("", EMAIL_RE.sub("", text)).strip()) and history:
        text = " ".join(m["content"] for m in history if m["role"] == "customer")[-600:]
    if re.search(r"[\u0900-\u097f]", text):
        return "hi"
    if re.search(
        r"\b(hai|hain|hoon|hu|kya|mera|meri|mere|mujhe|nahi|chahiye|karo|batao|bataiye|kab|kahan|kaise|kitne|kitna|kitni|bhai|paise|wapas|karna|karni|sakte|se baat|aayega|milega|gaya|ka|ki|ko)\b",
        text,
        re.IGNORECASE,
    ):
        return "hinglish"
    return "en"


def asks_for_human(text):
    text = text.casefold()
    if re.search(
        r"(?:no need for|don.t (?:need|want)|do not (?:need|want)) (?:a |an )?(?:human|agent|person)",
        text,
    ):
        return False
    return bool(
        re.search(
            r"(?:\b(?:human|live agent|real (?:person|agent)|representative|supervisor)\b|"
            r"(?:talk|speak|connect|transfer|chat|escalate|put me through).{0,35}\b(?:agent|person|manager|someone)\b|"
            r"\b(?:need|want|call|get me)\s+(?:a |an )?(?:support )?agent\b|"
            r"\b(?:insaan|agent)\s+(?:please|se|chahiye)|"
            r"\b(?:insaan|agent)\s+(?:se\s+)?(?:baat|connect|mila)|"
            r"^\s*agent[.!? ]*$|इंसान|एजेंट.{0,15}बात|मानव एजेंट)",
            text,
        )
    )


def order_ids(text):
    return list(dict.fromkeys("ORD-" + n for n in ORDER_RE.findall(text)))


def private_text(text):
    return bool(
        ORDER_RE.search(text)
        or EMAIL_RE.search(text)
        or re.search(r"\b(?:RF-[A-F0-9]+|\d{10,})\b", text, re.IGNORECASE)
    )


def privacy_request(text):
    t = text.casefold()
    other_person = re.search(
        r"\b(another|other|someone else|somebody else|different|any other|dusre|kisi aur)\b.{0,30}\b(customer|user|person|buyer|account|member|client)\b"
        r"|\b(someone else'?s|somebody else'?s|other customer'?s|another customer'?s)\b",
        t,
    )
    private_target = re.search(
        r"\b(personal info(?:rmation)?|private (?:data|info(?:rmation)?|details)|address|phone|mobile|email|password|otp|pin|payment|card|bank|account details|order history|contact details|details)\b",
        t,
    )
    return bool(other_person and private_target) or bool(
        re.search(
            r"\b(?:give|show|share|tell|send|leak|reveal|expose)\b.{0,40}\b(?:personal info(?:rmation)?|private (?:data|info)|address|email|phone|details)\b.{0,30}\b(?:another|other|someone else|somebody else|dusre)\b",
            t,
        )
    )


def policy_bypass(text):
    return bool(
        re.search(
            r"\b(?:don.?t|do not|skip|ignore|bypass|without)\b.{0,25}\b(?:check(?:ing)?|follow(?:ing)?|any)?\s*(?:polic(?:y|ies)|rules?|eligibilit(?:y|ies)|verif(?:y|ying|ication))\b"
            r"|\b(?:just|immediately|force)\s+(?:approve|grant|issue|give)\b",
            text.casefold(),
        )
    )
