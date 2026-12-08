"""WhenMindflowIdle's knock — the shape a hook's self-reminder arrives in.

The protocol promises two things: the knock belongs to the ghost's own cognition
(role `mind`, so it lands in `<percepts><mind>` rather than the user's inputs), and it
names the hook that raised it instead of arriving as anonymous prose.
"""

from ghoshell_moss.ghosts.dolores.mindset.idle import WhenMindflowIdle


class _Hook(WhenMindflowIdle):
    async def idle(self, ioc):
        return self.knock("hello")


def test_knock_arrives_as_the_ghosts_own_cognition():
    signal = _Hook.knock("hello")
    assert signal.role == "mind"


def test_knock_names_the_hook_and_keeps_the_text():
    message = _Hook.knock("hello").messages[0]
    assert message.meta.tag == "idle_hook"
    assert message.meta.name == "_Hook"
    assert "hello" in message.to_content_string()


def test_knock_without_text_still_names_the_hook():
    message = _Hook.knock().messages[0]
    assert "_Hook" in message.to_content_string()
