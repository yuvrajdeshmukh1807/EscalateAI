"""EscalateAI's local Streamlit workspace. Run with streamlit run app.py."""

import json
import logging
from uuid import UUID, uuid4

import agent_logic as agent
import db
import llm
import pandas as pd
import rag
import settings
import streamlit as st
from text_utils import order_ids

log = logging.getLogger(__name__)

st.set_page_config(page_title="EscalateAI · Northstar support", page_icon="✳", layout="wide")
st.markdown(
    """
<style>
[data-testid="stAppViewContainer"] {background:#F5F7F6}
[data-testid="stMainBlockContainer"] {max-width:1280px; padding-top:3.4rem; padding-bottom:2rem}
h1,h2,h3 {letter-spacing:-.035em; color:#132A25}
div[data-testid="stTabs"] [role="tablist"] {gap:1.4rem; border-bottom:1px solid #DCE5E0; padding-bottom:.15rem}
div[data-testid="stTabs"] [role="tab"] {font-weight:650; font-size:.95rem}
.mast-brand {display:flex;align-items:center;gap:.6rem;padding:.15rem 0 .25rem}
.brand {font:750 1.42rem/1.3 system-ui;color:#15362F;letter-spacing:-.06em}
.brand i {font-style:normal;color:#127A64}
.brand-sub {font:600 .74rem/1 system-ui;color:#126357;background:#E6F2EE;padding:.24rem .55rem;border-radius:999px;border:1px solid #CBE2DA}
.mark {position:relative;display:inline-grid;place-items:center;margin-right:.55rem;background:#154e43;color:#eff9c4;
       width:2.05rem;height:2.05rem;border-radius:.62rem;font:700 1.4rem/1 system-ui;vertical-align:middle}
.mark::before,.mark::after {content:"";position:absolute}
.mark::before {width:15px;height:2px;background:#eff9c4;transform:rotate(-45deg)}
.mark::after {width:7px;height:7px;border-top:2px solid #eff9c4;border-right:2px solid #eff9c4;top:8px;right:8px}
.mast-rule {border-bottom:1px solid #DCE5E0;margin:.2rem 0 .85rem}
.st-key-chat_panel, .st-key-inbox_queue, .st-key-inbox_thread, .st-key-inbox_profile, .st-key-side_panel {
    background:#FFFFFF; border-radius:14px; border:1px solid #E1E8E4;
}
[data-testid="stChatMessage"] {border-radius:12px; border:1px solid #EDF1EF; background:#FAFBFB; padding:.6rem .8rem}
[data-testid="stMetricLabel"] {font-size:.84rem; color:#4A625B}
.awaiting-pill {
    display:flex; align-items:center; gap:.45rem; flex-wrap:wrap;
    background:#F8FAF9; border:1px solid #DCE5E0; border-radius:999px;
    padding:.32rem .8rem; margin:.35rem 0 .5rem; font-size:.80rem; color:#334D46;
}
.awaiting-pill .dot {width:7px; height:7px; border-radius:50%; background:#D97706; display:inline-block}
.awaiting-pill .ticket-tag {font-weight:650; color:#154E43}
.awaiting-pill .muted {color:#627A73}
.pill {display:inline-block; font:600 .72rem/1.2 system-ui; padding:.22rem .55rem; border-radius:999px; margin-right:.35rem}
.pill-ai {background:#F2EEFF; color:#5B3DF5; border:1px solid #E2D9FF}
.pill-human {background:#E6F4EE; color:#126357; border:1px solid #C8E4D8}
.pill-open {background:#FEF3C7; color:#92400E; border:1px solid #FDE68A}
.pill-done {background:#E6F4EE; color:#126357; border:1px solid #C8E4D8}
.pill-high {background:#FEE2E2; color:#991B1B; border:1px solid #FECACA}
.pill-med {background:#FEF3C7; color:#92400E; border:1px solid #FDE68A}
.pill-low {background:#EEF3F0; color:#35524A; border:1px solid #D5E0DB}
.pane-hdr {display:flex; align-items:center; justify-content:space-between; padding-bottom:.5rem; margin-bottom:.6rem; border-bottom:1px solid #EAEFED}
.pane-title {font:700 1.02rem/1.3 system-ui; color:#132A25}
.profile-kv {display:flex; justify-content:space-between; font-size:.83rem; padding:.28rem 0; border-bottom:1px dashed #EAEFED}
.profile-kv span:first-child {color:#627A73}
.profile-kv span:last-child {font-weight:600; color:#182F2B}
.recent-row {display:flex; align-items:center; justify-content:space-between; font-size:.80rem; padding:.38rem .5rem; border:1px solid #EAEFED; border-radius:8px; margin-bottom:.38rem; background:#FAFBFB}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Indexing store policies…")
def startup(state_dir):
    db.init()
    count = rag.index_files()
    agent.sync_learning(reconcile=True)
    return count


try:
    indexed = startup(str(settings.STATE))
except Exception:
    log.exception("Startup failed")
    st.error(
        "Couldn’t open the support workspace. Check that runtime/ is writable. If the MiniLM download is unavailable, set ESCALATEAI_EMBEDDINGS=local in .env and restart."
    )
    st.stop()

if db.learning_rows():
    try:
        agent.sync_learning()
    except Exception:
        log.exception("Knowledge sync deferred")
        st.warning(
            "An approved reply is waiting to be indexed. Delivery is complete. Refresh to retry learning."
        )

if "chat_id" not in st.session_state:
    try:
        st.session_state.chat_id = UUID(st.query_params.get("chat", "")).hex
    except (ValueError, TypeError):
        st.session_state.chat_id = uuid4().hex
if st.query_params.get("chat") != st.session_state.chat_id:
    st.query_params["chat"] = st.session_state.chat_id
chat_id = st.session_state.chat_id


def new_chat():
    st.session_state.chat_id = uuid4().hex
    st.session_state.pop("llm_warning", None)
    st.query_params["chat"] = st.session_state.chat_id


def _load_orders():
    path = settings.STATE / "orders.json"
    source = path if path.exists() else settings.SEED_ORDERS
    return json.loads(source.read_text(encoding="utf-8"))


@st.dialog("Northstar Store · Orders & Policies", width="large")
def show_store_dialog():
    st.caption(
        "Simulated store ledger and indexed policy documents used by EscalateAI."
    )
    st.markdown(
        "**Store highlights:** Free standard shipping on orders ₹999+ (₹59 below ₹999), "
        "14-day return window, 12-month warranty on Northstar electronics, shipping within India."
    )
    orders = _load_orders()
    frame = pd.DataFrame(
        [
            {
                "Order ID": o["id"],
                "Customer": o["customer"],
                "Item": ", ".join(o["items"]),
                "Status": o["status"],
                "Delivery date": o["delivery_date"] or "—",
                "Refundable": "Yes" if o["refundable"] else "No",
                "Refund ref": o.get("refund_reference") or "—",
            }
            for o in orders
        ]
    )
    st.subheader("Live order ledger", anchor=False)
    st.dataframe(frame, hide_index=True, width="stretch", height=280)
    kb_files = sorted(
        p.name for p in settings.KB.iterdir() if p.is_file() and p.suffix.lower() in {".txt", ".pdf"}
    )
    st.caption("Indexed policy files: " + ", ".join(kb_files))


@st.dialog("Northstar Support · Quick Actions")
def show_support_dialog():
    mode = "Local demo" if settings.demo_mode() else "Gemini live"
    open_tickets = len(db.tickets("open"))
    resolved_tickets = len(db.tickets("resolved"))
    st.markdown(
        f"**Mode:** {mode}  \n"
        f"**Active chat:** `{chat_id[:10]}…`  \n"
        f"**Tickets:** {open_tickets} open · {resolved_tickets} resolved"
    )
    st.caption(
        "Use Customer chat for automated answers & tools, Agent inbox to resolve escalations with Send & Learn, and Insights for analytics."
    )
    c1, c2 = st.columns(2)
    if c1.button("New conversation", key="dlg_new_chat", icon=":material/add_comment:", width="stretch"):
        new_chat()
        st.rerun()
    if c2.button("Track ORD-1001", key="dlg_track", icon=":material/local_shipping:", width="stretch"):
        submit("Where is my order ORD-1001?")
        st.rerun()
    c3, c4 = st.columns(2)
    if c3.button("Refund ORD-1002", key="dlg_refund", icon=":material/currency_rupee:", width="stretch"):
        submit("Please refund ORD-1002")
        st.rerun()
    if c4.button("Request human agent", key="dlg_human", icon=":material/support_agent:", width="stretch"):
        submit("Connect me to a human agent.")
        st.rerun()


mast_left, mast_store, mast_support = st.columns([6, 1.35, 1.1], vertical_alignment="center")
with mast_left:
    mode_badge = "Local demo" if settings.demo_mode() else "Gemini live"
    st.markdown(
        f'<div class="mast-brand"><div class="brand"><span class="mark" aria-hidden="true"></span>Escalate<i>AI</i></div>'
        f'<span class="brand-sub">{mode_badge}</span></div>',
        unsafe_allow_html=True,
    )
with mast_store:
    if st.button("Northstar Store", key="nav_store", icon=":material/storefront:", width="stretch"):
        show_store_dialog()
with mast_support:
    if st.button("Support", key="nav_support", icon=":material/support_agent:", width="stretch"):
        show_support_dialog()
st.markdown('<div class="mast-rule"></div>', unsafe_allow_html=True)


def submit(message):
    if message and message.strip():
        # Keep the request ID across reruns in case the UI session is interrupted.
        st.session_state.queued_turn = (chat_id, message.strip(), uuid4().hex)


if "queued_turn" in st.session_state:
    queued = st.session_state.queued_turn
    try:
        llm.clear_error()
        st.session_state.pop("llm_warning", None)
        with st.spinner("Checking the conversation and store records…"):
            agent.answer(*queued)
        if not settings.demo_mode() and llm.last_error():
            st.session_state.llm_warning = llm.last_error()
        del st.session_state.queued_turn
    except Exception:
        log.exception("Support turn failed")
        st.error("Couldn’t finish this message. Retry with the same request ID.")
        st.button("Retry message")
        st.stop()


@st.fragment(run_every="5s")
def transcript(current_chat):
    messages = db.history(current_chat)
    with st.container(height=390, border=False, autoscroll=True):
        if not messages:
            with st.chat_message("assistant", avatar=":material/support_agent:"):
                st.markdown("**Northstar support** · <span class='pill pill-ai'>AI Assistant</span>", unsafe_allow_html=True)
                st.write(
                    "Hi! I can check your order, explain a store policy, or connect you with an agent. How can I help?"
                )
        for m in messages:
            role = m["role"]
            avatar = {
                "customer": ":material/person:",
                "assistant": ":material/support_agent:",
                "agent": ":material/badge:",
            }[role]
            badge = {
                "customer": "You",
                "assistant": "EscalateAI · <span class='pill pill-ai'>AI Assistant</span>",
                "agent": "Human agent · <span class='pill pill-human'>Support</span>",
            }[role]
            with st.chat_message("user" if role == "customer" else "assistant", avatar=avatar):
                st.markdown(f"<small style='color:#5C766E'>{badge}</small>", unsafe_allow_html=True)
                st.text(m["content"])
                trace = json.loads(m["trace"] or "{}")
                if trace.get("source"):
                    source = (
                        "Agent-approved answer"
                        if trace["source"] == "human_agent"
                        else trace["source"]
                    )
                    if trace.get("page"):
                        source += f" · page {trace['page']}"
                    with st.expander("Source · " + source):
                        st.text(trace["passage"])


customer, inbox, insights = st.tabs(["Customer chat", "Agent inbox", "Insights"])
with customer:
    main, side = st.columns([2.15, 1], gap="large")
    with main:
        with st.container(border=True, key="chat_panel"):
            st.markdown(
                f'<div class="pane-hdr"><span class="pane-title">Customer chat</span>'
                f'<span class="pill pill-low">{indexed} policy chunks</span></div>',
                unsafe_allow_html=True,
            )
            transcript(chat_id)
            if warning := st.session_state.get("llm_warning"):
                st.warning(
                    f"Gemini API call failed ({warning}). Verify GEMINI_API_KEY and GEMINI_MODEL, or clear GEMINI_API_KEY to use Local demo mode."
                )
            prompt = st.chat_input(
                "Ask about your order or a store policy", max_chars=3000, key="composer"
            )
        if prompt:
            submit(prompt)
            st.rerun()
    with side:
        with st.container(border=True, key="side_panel"):
            st.markdown(
                '<div class="pane-hdr"><span class="pane-title">Try a conversation</span></div>',
                unsafe_allow_html=True,
            )
            examples = [
                ("Track an order", "Where is my order ORD-1001?", ":material/local_shipping:"),
                ("Ask in Hinglish", "Standard delivery ka charge kitna hai?", ":material/translate:"),
                (
                    "Ask about gift notes",
                    "Can you include a handwritten gift note?",
                    ":material/redeem:",
                ),
            ]
            for label, message, icon in examples:
                st.button(
                    label,
                    key="sample_" + label,
                    icon=icon,
                    width="stretch",
                    on_click=submit,
                    args=(message,),
                )
            st.divider()
            conv_state = db.conversation_state(chat_id)
            state_cls = {
                "Active": "pill-done",
                "Waiting for Agent": "pill-open",
                "Agent Replied": "pill-human",
                "Resolved": "pill-done",
            }.get(conv_state, "pill-low")
            status_html = f"<span class='pill {state_cls}'>{conv_state}</span>"
            st.markdown(
                f'<div class="profile-kv"><span>Session</span><span>{chat_id[:8]}…</span></div>'
                f'<div class="profile-kv"><span>Status</span><span>{status_html}</span></div>',
                unsafe_allow_html=True,
            )
            st.write("")
            st.button(
                "New conversation",
                key="new_chat",
                icon=":material/add_comment:",
                on_click=new_chat,
                width="stretch",
            )
            st.caption("Orders, refunds and password links are simulated.")

with inbox:
    if notice := st.session_state.pop("agent_notice", None):
        st.success(notice)
    if refreshed := st.session_state.pop("inbox_notice", None):
        st.toast(refreshed, icon=":material/refresh:")
        st.caption(refreshed)

    open_all = db.tickets("open")
    resolved_all = db.tickets("resolved")

    top_l, top_r = st.columns([3.5, 1.2], vertical_alignment="center")
    with top_l:
        bucket = st.radio(
            "Ticket status",
            ["Open", "Resolved"],
            horizontal=True,
            key="bucket",
            label_visibility="collapsed",
        )
    with top_r:
        if st.button("Refresh inbox", key="refresh_inbox", icon=":material/refresh:", width="stretch"):
            if db.learning_rows():
                agent.sync_learning()
            for key_name in ("ticket_Open", "ticket_Resolved"):
                valid_ids = {r["id"] for r in db.tickets(key_name.split("_")[1].lower())}
                if st.session_state.get(key_name) not in valid_ids:
                    st.session_state.pop(key_name, None)
            st.session_state.inbox_notice = (
                f"Inbox refreshed · {len(open_all)} open, {len(resolved_all)} resolved ({db.now()[11:19]} UTC)"
            )
            st.rerun()

    rows = open_all if bucket == "Open" else resolved_all
    if not rows:
        st.info(
            "The queue is clear. Escalated conversations will appear here."
            if bucket == "Open"
            else "Resolved tickets will appear here after an agent sends a reply."
        )
    else:
        queue_col, thread_col, profile_col = st.columns([1.05, 1.85, 1.05], gap="medium")

        with queue_col:
            with st.container(border=True, key="inbox_queue"):
                st.markdown(
                    f'<div class="pane-hdr"><span class="pane-title">All Inboxes</span>'
                    f'<span class="pill pill-low">{len(open_all)} open · {len(resolved_all)} done</span></div>',
                    unsafe_allow_html=True,
                )
                search = st.text_input(
                    "Search inbox",
                    placeholder="Search ticket or message…",
                    key="inbox_search_" + bucket,
                    label_visibility="collapsed",
                ).strip().lower()
                filtered = (
                    [
                        r
                        for r in rows
                        if search in r["id"].lower() or search in r["customer_message"].lower()
                    ]
                    if search
                    else rows
                )
                if not filtered:
                    st.caption("No matching tickets.")
                    filtered = rows

                sel_key = "ticket_" + bucket
                if st.session_state.get(sel_key) not in {r["id"] for r in rows}:
                    st.session_state[sel_key] = filtered[0]["id"]
                selected = st.session_state[sel_key]

                with st.container(height=430, border=False):
                    for r in filtered:
                        is_active = r["id"] == selected
                        preview = r["customer_message"].replace("\n", " ")[:44]
                        tag = "● " if is_active else ""
                        label = f"{tag}{r['id']} · {r['sentiment'].title()}\n{preview}"
                        if st.button(
                            label,
                            key=f"pick_{bucket}_{r['id']}",
                            type="primary" if is_active else "secondary",
                            width="stretch",
                        ):
                            st.session_state[sel_key] = r["id"]
                            st.rerun()

        lookup = {r["id"]: r for r in rows}
        row = lookup[selected]

        with thread_col:
            with st.container(border=True, key="inbox_thread"):
                status_cls = "pill-open" if row["status"] == "open" else "pill-done"
                status_txt = "Open" if row["status"] == "open" else "Resolved"
                st.markdown(
                    f'<div class="pane-hdr">'
                    f'<div><span class="pane-title">{row["id"]}</span> '
                    f'<span class="pill {status_cls}">{status_txt}</span></div>'
                    f'<span style="font-size:.78rem;color:#627A73">Opened {row["created_at"][:16].replace("T", " ")} UTC</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                with st.container(height=245, border=False):
                    for m in json.loads(row["history"]):
                        m_role = m["role"]
                        avatar = {
                            "customer": ":material/person:",
                            "assistant": ":material/support_agent:",
                            "agent": ":material/badge:",
                        }[m_role]
                        tag_html = {
                            "customer": "Customer",
                            "assistant": "EscalateAI · <span class='pill pill-ai'>AI Assistant</span>",
                            "agent": "Human agent · <span class='pill pill-human'>Support</span>",
                        }[m_role]
                        with st.chat_message("user" if m_role == "customer" else "assistant", avatar=avatar):
                            st.markdown(f"<small style='color:#5C766E'>{tag_html}</small>", unsafe_allow_html=True)
                            st.text(m["content"])

                if bucket == "Open":
                    st.markdown(
                        "<div style='margin:.4rem 0 .2rem'><span class='pill pill-ai'>AI Draft</span> "
                        "<small style='color:#627A73'>Review, edit, and send to customer & knowledge base</small></div>",
                        unsafe_allow_html=True,
                    )
                    with st.form("resolve_" + selected):
                        reply = st.text_area(
                            "Reply to customer",
                            value=row["suggested_reply"],
                            height=120,
                            max_chars=5000,
                            key="draft_" + selected,
                            label_visibility="collapsed",
                        )
                        private = agent.case_specific(row)
                        share = st.checkbox(
                            "Reuse this answer in other chats",
                            value=not private,
                            disabled=private,
                            help="Approve general guidance here. Replies containing an order ID, refund reference or email stay in this conversation.",
                        )
                        send = st.form_submit_button(
                            "Send & Learn", type="primary", icon=":material/send:"
                        )
                    if send:
                        if not reply.strip():
                            st.error("Enter a reply before sending.")
                        else:
                            try:
                                changed = agent.send_and_learn(selected, reply, share)
                                st.session_state.agent_notice = (
                                    f"Reply delivered and indexed · {selected}"
                                    if changed
                                    else f"Already resolved · {selected}"
                                )
                                st.rerun()
                            except Exception:
                                log.exception("Resolution or indexing interrupted")
                                current = db.ticket(selected)
                                if current and current["status"] == "resolved":
                                    st.warning(
                                        "Reply delivered. Knowledge indexing will retry on the next refresh."
                                    )
                                else:
                                    st.error(
                                        "The reply could not be saved. Refresh the inbox and try again."
                                    )
                else:
                    st.subheader("Delivered reply", anchor=False)
                    st.text(row["final_reply"])
                    scope_label = "All chats" if row["scope"] == "public" else "This conversation"
                    st.caption(
                        f"{scope_label} · {'Indexed' if row['learned_at'] else 'Learning queued'}"
                    )

        with profile_col:
            with st.container(border=True, key="inbox_profile"):
                prio_map = {
                    "angry": ("High", "pill-high"),
                    "frustrated": ("Medium", "pill-med"),
                    "calm": ("Normal", "pill-low"),
                }
                prio_lbl, prio_cls = prio_map.get(row["sentiment"], ("Normal", "pill-low"))
                st.markdown(
                    '<div class="pane-hdr"><span class="pane-title">Case Profile</span></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="profile-kv"><span>Ticket</span><span>{row["id"]}</span></div>'
                    f'<div class="profile-kv"><span>Chat ID</span><span>{row["chat_id"][:10]}…</span></div>'
                    f'<div class="profile-kv"><span>Priority</span><span><span class="pill {prio_cls}">{prio_lbl}</span></span></div>'
                    f'<div class="profile-kv"><span>Sentiment</span><span>{row["sentiment"].title()}</span></div>'
                    f'<div class="profile-kv"><span>Reason</span><span>{row["reason"]}</span></div>',
                    unsafe_allow_html=True,
                )
                st.write("")
                st.caption("AI Case Summary")
                st.text(row["summary"])

                mentioned_ids = order_ids(
                    row["customer_message"] + " " + " ".join(m["content"] for m in json.loads(row["history"]))
                )
                if mentioned_ids:
                    orders_map = {o["id"]: o for o in _load_orders()}
                    st.caption("Referenced Orders")
                    for oid in mentioned_ids[:3]:
                        o = orders_map.get(oid)
                        if o:
                            st.markdown(
                                f'<div class="recent-row"><span><b>{oid}</b> · {", ".join(o["items"])}</span>'
                                f'<span class="pill pill-low">{o["status"]}</span></div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f'<div class="recent-row"><span><b>{oid}</b></span>'
                                f'<span class="pill pill-high">Not found</span></div>',
                                unsafe_allow_html=True,
                            )

                recent_tickets = db.tickets()[:4]
                if recent_tickets:
                    st.write("")
                    st.caption("Recent Conversations")
                    for rt in recent_tickets:
                        b_cls = "pill-open" if rt["status"] == "open" else "pill-done"
                        b_txt = "Open" if rt["status"] == "open" else "Done"
                        st.markdown(
                            f'<div class="recent-row"><span>{rt["id"]}</span>'
                            f'<span class="pill {b_cls}">{b_txt}</span></div>',
                            unsafe_allow_html=True,
                        )

                kb_hits = rag.retrieve(row["customer_message"], k=2, chat_id=row["chat_id"])
                if kb_hits:
                    st.write("")
                    st.caption("Retrieved Policy Context (Agent View)")
                    for hit in kb_hits:
                        src_name = hit["metadata"].get("source", "kb")
                        st.markdown(
                            f'<div class="recent-row"><span><b>{src_name}</b></span>'
                            f'<span class="pill pill-low">sim {hit["score"]:.2f}</span></div>',
                            unsafe_allow_html=True,
                        )

with insights:
    st.header("Support insights", anchor=False)
    outcomes, queue, learned, activity = db.stats()
    handled = outcomes.get("answered", 0)
    handoffs = outcomes.get("escalated", 0)
    cols = st.columns(4)
    for col, (label, value, detail) in zip(
        cols,
        [
            ("Bot answers", handled, "FAQ answers and successful store actions"),
            ("Open tickets", queue.get("open", 0), "Waiting for a human agent"),
            ("Resolved tickets", queue.get("resolved", 0), "Replies delivered by a human"),
            ("Learned replies", learned, "Resolved tickets synced to the knowledge base"),
        ],
    ):
        col.metric(label, value, help=detail, border=True)
    if not activity:
        st.info("Send a customer message to see routing decisions and activity here.")
    else:
        a, b = st.columns([1, 1.35], gap="large")
        with a:
            st.subheader("Routing outcomes", anchor=False)
            labels = {
                "answered": "Bot answered",
                "escalated": "Handed to agent",
                "clarified": "Requested details",
                "waiting": "Added to open ticket",
                "refused": "Privacy refused",
            }
            frame = pd.DataFrame(
                [{"Outcome": labels.get(k, k), "Messages": v} for k, v in outcomes.items()]
            )
            st.bar_chart(
                frame, x="Outcome", y="Messages", horizontal=True, color="#22755e", height=230
            )
            if handled + handoffs:
                st.caption(
                    f"{handled / (handled + handoffs):.0%} automated resolution across answered and escalated turns."
                )
        with b:
            st.subheader("Recent activity", anchor=False)
            events = pd.DataFrame(activity).rename(
                columns={"time": "UTC time", "intent": "Intent", "outcome": "Outcome"}
            )
            events["UTC time"] = events["UTC time"].str.slice(11, 19)
            events["Outcome"] = events["Outcome"].map(lambda x: labels.get(x, x))
            st.dataframe(events, hide_index=True, width="stretch")
