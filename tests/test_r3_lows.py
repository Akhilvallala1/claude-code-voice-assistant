"""R3-05/08/09/10/13 regressions."""

from __future__ import annotations

from claude_code_voice_assistant.turn import SendToBrain, State, TurnConfig, TurnStateMachine


def test_r3_08_send_carries_own_onset():
    sm = TurnStateMachine(TurnConfig())
    sm.state = State.THINKING
    acts = sm.on_transcript("please list the files here", 10.0, onset=7.5)
    send = [a for a in acts if isinstance(a, SendToBrain)]
    assert send and send[0].onset == 7.5
    sm2 = TurnStateMachine(TurnConfig())
    sm2.state = State.LISTENING
    (a,) = [x for x in sm2.submit_text("hello there friend", 3.0) if isinstance(x, SendToBrain)]
    assert a.onset == 3.0
