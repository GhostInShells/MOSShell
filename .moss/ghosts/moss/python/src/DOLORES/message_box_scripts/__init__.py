"""message_box_scripts — practice and fewshots for message-box driven agents.

A message box script is one account with a job: it owns or joins a room, sets the
table, and drives other accounts by relaying message box traffic. The host is the
ghost itself, reading and posting through the ``ghost.messagebox`` channel — the
unread notice (and the nucleus knock on idle) is what wakes the host for the next
turn; the host never waits in-turn.

Fewshots live under ``fewshots/``; they are working examples, not a framework.
"""
