from ai_playground.judge import (
    ClaimCheck,
    ClaimsExtraction,
    JudgeVerdict,
    check_faithfulness,
    judge_answer,
)

CONTEXT = "[disk-space.md - Mitigation]\nDelete old log files.\nRestart the service."


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.prompt = None

    def generate_structured(self, prompt, schema, model=None):
        self.prompt = prompt
        return self.reply


def run_check(claim, quote, missing=False):
    item = ClaimCheck(
        claim=claim,
        says_information_is_missing=missing,
        supporting_sentence=quote,
    )
    client = FakeClient(ClaimsExtraction(claims=[item]))
    return check_faithfulness(client, CONTEXT, "some answer")


def test_real_quote_is_supported():
    assert run_check("Remove old logs.", "Delete old log files.") == (1, [])


def test_invented_quote_is_unsupported():
    result = run_check("Reboot the server.", "Reboot the server now.")
    assert result == (0, ["Reboot the server."])


def test_none_quote_is_unsupported():
    assert run_check("Reboot the server.", "NONE") == (0, ["Reboot the server."])


def test_quote_ignores_case_and_spaces():
    assert run_check("Remove old logs.", "delete   OLD log\nfiles.") == (1, [])


def test_verbatim_claim_is_supported_even_without_quote():
    assert run_check("Restart the service.", "NONE", missing=True) == (1, [])


def test_absence_claim_is_allowed():
    claim = "The context does not mention who approves it."
    assert run_check(claim, "NONE", missing=True) == (1, [])


def test_missing_flag_alone_is_not_enough():
    claim = "The root cause is a memory leak."
    assert run_check(claim, "NONE", missing=True) == (0, [claim])


def test_judge_answer_sends_inputs_and_returns_verdict():
    verdict = JudgeVerdict(reason="ok", faithfulness=1, citation=1, completeness=0)
    client = FakeClient(verdict)

    result = judge_answer(client, "MY QUESTION", "MY CONTEXT", "MY ANSWER")

    assert result == verdict
    assert "MY QUESTION" in client.prompt
    assert "MY CONTEXT" in client.prompt
    assert "MY ANSWER" in client.prompt