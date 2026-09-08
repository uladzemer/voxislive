"""scrub-v1: client-side secret redaction for the 'Report a problem' channel.

Fail-closed by design (a value that can't be scrubbed is dropped, not sent
raw), so a false negative here is the real risk: a key or token that reaches
the report server unredacted. These pin the specific phrasings the redaction
regexes must catch, and the specific non-secret shapes they must NOT eat.
"""
from app.report_scrub import scrub_text, scrub_value


def test_labeled_key_with_colon_is_redacted():
    assert scrub_text("api_key: sk-abcd1234efgh5678ijkl") == "[REDACTED_SECRET]"


def test_labeled_key_with_equals_is_redacted():
    assert scrub_text("token=abcd1234efgh5678ijkl") == "[REDACTED_SECRET]"


def test_key_is_phrasing_without_colon_is_redacted():
    assert scrub_text("my api key is abcd1234efgh5678ijkl") == "my [REDACTED_SECRET]"


def test_key_is_colon_phrasing_is_redacted():
    """Regression: the first cut of this pattern only handled bare "is",
    so "is:" / "is=" (arguably the more natural way to type it) slipped
    through unredacted — caught by the final self-critique pass."""
    result = scrub_text("the api key is: abcd1234efgh5678ijkl")
    assert "abcd1234efgh5678ijkl" not in result
    assert "[REDACTED_SECRET]" in result


def test_bare_sk_key_with_no_label_is_redacted():
    """DashScope/Qwen keys pasted without any "key:" prefix to key off of."""
    assert scrub_text("sk-abcdEFGH12345678ijklMNOP") == "[REDACTED_KEY]"


def test_is_separator_requires_word_boundary():
    """Regression: without \\bis\\b, "is" glued mid-word (e.g. inside
    "apikeyisnotarealkey...") could match as the separator and over-redact
    ordinary text that never contained a secret."""
    s = "apikeyisnotarealkeyabcdefghijklmnop"
    assert scrub_text(s) == s


def test_normal_sentence_with_is_is_untouched():
    s = "this is a normal sentence about apis and tokens of appreciation"
    assert scrub_text(s) == s


def test_jwt_is_redacted_before_generic_pattern():
    # The JWT pattern's own "Bearer " prefix is consumed along with the token.
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dQw4w9WgXcQ"
    assert scrub_text(f"Authorization: Bearer {jwt}") == "Authorization: [REDACTED_JWT]"


def test_email_is_redacted():
    assert scrub_text("contact me at user@example.com please") == \
        "contact me at [REDACTED_EMAIL] please"


def test_denylisted_key_name_redacts_whole_value_in_dict():
    payload = {"api_key": "sk-abcd1234efgh5678ijkl", "note": "hello"}
    out = scrub_value(payload)
    assert out["api_key"] == "[dropped]"
    assert out["note"] == "hello"


def test_nested_dict_and_list_are_scrubbed_recursively():
    payload = {"user": {"email": "a@b.com", "history": ["token=abcd1234efgh5678ijkl"]}}
    out = scrub_value(payload)
    assert out["user"]["email"] == "[REDACTED_EMAIL]"
    assert out["user"]["history"][0] == "[REDACTED_SECRET]"


def test_non_string_values_pass_through_unchanged():
    payload = {"count": 5, "ok": True, "ratio": 1.5, "missing": None}
    assert scrub_value(payload) == payload
