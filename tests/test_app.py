"""UI acceptance test using the actual Streamlit forms, Chroma and SQLite."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import settings
from streamlit.testing.v1 import AppTest


class WorkspaceUI(unittest.TestCase):
    def test_handoff_send_and_reuse(self):
        with (
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
            patch.object(settings, "STATE", Path(tmp)),
            patch.dict(os.environ, {"ESCALATEAI_MODE": "demo", "ESCALATEAI_EMBEDDINGS": "local"}),
        ):
            at = AppTest.from_file(str(settings.ROOT / "app.py"), default_timeout=45).run()
            self.assertEqual(
                [t.label for t in at.tabs], ["Customer chat", "Agent inbox", "Insights"]
            )
            at.button(key="sample_Ask about gift notes").click().run()
            self.assertTrue(
                any(
                    "Would you like me to connect you with a human support agent?" in w.value
                    for w in at.text
                )
            )
            at.chat_input[0].set_value("Yes").run()
            approved = "Yes. Choose Gift options at checkout and enter your note."
            at.text_area[0].set_value(approved)
            next(b for b in at.button if b.label == "Send & Learn").click().run()
            self.assertIn(approved, [w.value for w in at.text])
            at.button(key="new_chat").click().run()
            at.chat_input[0].set_value("Can I add a gift message?").run()
            self.assertFalse(at.exception)
            self.assertIn(approved, [w.value for w in at.text])
            self.assertIn("Source · Agent-approved answer", [e.label for e in at.expander])
            self.assertEqual([m.value for m in at.metric], ["1", "0", "1", "1"])

    def test_header_buttons_refresh_inbox_and_end_to_end_flows(self):
        with (
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
            patch.object(settings, "STATE", Path(tmp)),
            patch.dict(os.environ, {"ESCALATEAI_MODE": "demo", "ESCALATEAI_EMBEDDINGS": "local"}),
        ):
            at = AppTest.from_file(str(settings.ROOT / "app.py"), default_timeout=45).run()
            self.assertFalse(at.exception)

            at.button(key="nav_store").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(
                any("Store highlights" in m.value for m in at.markdown)
            )

            at.button(key="nav_support").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(
                any("Active chat:" in m.value for m in at.markdown)
            )

            at.button(key="sample_Track an order").click().run()
            at.button(key="sample_Ask in Hinglish").click().run()
            at.chat_input[0].set_value("What is the warranty period?").run()
            at.chat_input[0].set_value("I want refund").run()
            at.chat_input[0].set_value("ORD-1002").run()
            at.chat_input[0].set_value("Please reset my password").run()
            at.chat_input[0].set_value("sam@example.com").run()
            self.assertFalse(at.exception)
            texts = [w.value for w in at.text]
            self.assertTrue(any("in transit" in t for t in texts))
            self.assertTrue(any("₹59" in t for t in texts))
            self.assertTrue(any("12-month warranty" in t for t in texts))
            self.assertTrue(any("RF-" in t for t in texts))
            self.assertTrue(any("sam@example.com" in t for t in texts))

            at.button(key="refresh_inbox").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(
                any("Inbox refreshed" in c.value for c in at.caption)
            )

    def test_escalation_workflow_and_no_awaiting_banner(self):
        with (
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
            patch.object(settings, "STATE", Path(tmp)),
            patch.dict(os.environ, {"ESCALATEAI_MODE": "demo", "ESCALATEAI_EMBEDDINGS": "local"}),
        ):
            at = AppTest.from_file(str(settings.ROOT / "app.py"), default_timeout=45).run()
            # TEST A: Order tracking
            at.chat_input[0].set_value("Where is my order ORD-1001?").run()
            self.assertTrue(any("in transit" in w.value for w in at.text))

            # TEST B: Disappointed + explicit human request
            at.chat_input[0].set_value(
                "I am extremely disappointed with your service! Nobody is helping me. I want to speak to a human immediately."
            ).run()
            self.assertTrue(
                any("connected your conversation to our human support team" in w.value for w in at.text)
            )

            # TEST C: Multiple messages after escalation -> visible acknowledgement, no duplicate ticket
            at.chat_input[0].set_value("I also want to know when my refund will arrive.").run()
            self.assertTrue(any("added your message to your open ticket" in w.value for w in at.text))
            self.assertFalse(any("Waiting for an agent" in i.value for i in at.info))
            self.assertFalse(any("Awaiting agent" in m.value for m in at.markdown))

            # TEST D & E: Agent responds & resolves
            agent_msg = "Your refund will arrive within 5 business days."
            at.text_area[0].set_value(agent_msg)
            next(b for b in at.button if b.label == "Send & Learn").click().run()
            self.assertIn(agent_msg, [w.value for w in at.text])

            # TEST F: New conversation starts Active without reusing resolved ticket
            at.button(key="new_chat").click().run()
            self.assertFalse(at.exception)
            self.assertEqual([m.value for m in at.metric], ["1", "0", "1", "1"])

    def test_inbox_validation_resolved_view_and_connect_decline(self):
        with (
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
            patch.object(settings, "STATE", Path(tmp)),
            patch.dict(os.environ, {"ESCALATEAI_MODE": "demo", "ESCALATEAI_EMBEDDINGS": "local"}),
        ):
            at = AppTest.from_file(str(settings.ROOT / "app.py"), default_timeout=45).run()
            # Decline human connection
            at.button(key="sample_Ask about gift notes").click().run()
            at.chat_input[0].set_value("No").run()
            self.assertTrue(any("Understood." in w.value for w in at.text))

            # Escalate cleanly and test empty reply guard, search, and resolved view
            at.chat_input[0].set_value("Connect me to a human agent.").run()
            at.text_area[0].set_value("   ")
            next(b for b in at.button if b.label == "Send & Learn").click().run()
            self.assertTrue(any("Enter a reply before sending." in e.value for e in at.error))

            at.text_input(key="inbox_search_Open").set_value("nonexistent-ticket").run()
            self.assertTrue(any("No matching tickets." in c.value for c in at.caption))

            at.text_area[0].set_value("Happy to help with gift notes.")
            next(b for b in at.button if b.label == "Send & Learn").click().run()
            at.radio(key="bucket").set_value("Resolved").run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Happy to help with gift notes." in w.value for w in at.text))

    def test_live_api_failure_surfaces_warning_and_clears_on_new_chat(self):
        import llm

        with (
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
            patch.object(settings, "STATE", Path(tmp)),
            patch.dict(
                os.environ,
                {"ESCALATEAI_MODE": "auto", "GEMINI_API_KEY": "bad-key", "ESCALATEAI_EMBEDDINGS": "local"},
            ),
            patch.object(llm, "call_model", side_effect=RuntimeError("boom")),
        ):
            at = AppTest.from_file(str(settings.ROOT / "app.py"), default_timeout=45).run()
            at.chat_input[0].set_value("Where is my order?").run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Gemini API call failed (RuntimeError)" in w.value for w in at.warning))
            at.button(key="new_chat").click().run()
            self.assertFalse(any("Gemini API call failed" in w.value for w in at.warning))
