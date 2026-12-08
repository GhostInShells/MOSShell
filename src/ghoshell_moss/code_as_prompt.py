"""Code as Prompt — knowledge written as code.

In the author's words:

    "代码本身就是 prompt, 就是图, 就是知识. 但过去代码只涵盖可执行的逻辑,
     我们现在是泛化到用代码代替纯文档, 从而提供基于代码思想的继承、组合、查找、
     验证语义. 并且还可以按需承载真实的代码."

Code already carries more than behaviour: what a module imports, what a class inherits,
what a signature promises and what a test proves are readable without a second document.
Code as Prompt takes that seriously — the source is the document, and reading it is how
the knowledge gets used.

`CAP` below is one instrument of that idea, not the whole of it.

A running project carries a second module with the same name: `code_as_prompt` at the
root of its code space. That one is the manifest — it says which cap families the space
can import, and its directory is the root a scan walks.
"""


class CAP:
    """A class whose source is the whole document: what it is, how to use it, what it costs."""

    # ── What a cap owes its reader ───────────────────────────────────
    # One pass, three answers: what this is, how to use it, what it costs.
    #
    # The docstring is the discovery line — short enough to filter by, never the
    # manual. Everything else belongs in this body: as a nested class when the
    # reader would otherwise have to guess (a file layout, a record format), as a
    # comment when it only has to be read.
    #
    # Machinery does not belong here. A public method is a signature and one line;
    # what it calls lives in the module. That is what keeps the class readable and
    # the implementation replaceable.
