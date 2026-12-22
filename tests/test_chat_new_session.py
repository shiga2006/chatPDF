from streamlit.testing.v1 import AppTest

import frontend.views.chat as chat


def test_new_chat_session_does_not_restore_first_existing_session(monkeypatch, tmp_path):
    history = [{
        "id": 7,
        "session_name": "Existing conversation",
        "created_at": "2026-12-15T00:00:00",
        "messages": [{
            "question": "Existing question",
            "answer": "Existing answer",
        }],
    }]
    monkeypatch.setattr(chat, "get_chat_history_api", lambda: history)
    monkeypatch.setattr(chat, "get_uploaded_documents", lambda: [])

    harness = tmp_path / "chat_new_session_app.py"
    harness.write_text(
        "import frontend.views.chat as chat\nchat.show_chat()\n",
        encoding="utf-8",
    )

    app = AppTest.from_file(str(harness)).run(timeout=10)
    new_chat_button = next(
        button for button in app.sidebar.button
        if "New Chat Session" in button.label
    )
    new_chat_button.click().run(timeout=10)

    assert app.session_state["current_session_id"] is None
    assert app.session_state["is_new_chat"] is True
    assert len(app.sidebar.radio) == 0

    draft_messages = "\n".join(
        getattr(value, "value", "") for value in app.sidebar.info
    )
    assert "Draft new conversation" in draft_messages
