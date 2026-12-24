"""What the server says fits into what a host passes on to the model.

A host does not have to hand over everything a server sends. Version 0.7.0
published 11,833 characters of instructions, Claude Code kept the first 4,096,
and the rules for answering a user were behind the cut. The limits below are
the ones known for real hosts; each names its source, all read on 2026-12-24.
Text that does not fit belongs in the ``annealbridge://guide`` resource.
"""

import re

import pytest
from mcp import Client

from annealbridge.interfaces.mcp import mcp, server
from tests.mcp.test_prompts import PROMPT_NAMES

pytestmark = pytest.mark.anyio

# Until a tool of the server is loaded, Codex shows the model only the first
# line of the instructions, cut to this many characters.
# MAX_NAMESPACE_DESCRIPTION_CHARS in codex-rs/core/src/context/world_state/tools.rs:
# https://github.com/openai/codex/blob/rust-v0.171.0/codex-rs/core/src/context/world_state/tools.rs
CODEX_FIRST_LINE_CHARS = 250

# The Codex documentation asks server authors to keep this much of the
# instructions understandable on its own. Advice, not a cut.
# https://learn.chatgpt.com/docs/extend/mcp.md?surface=cli
CODEX_SELF_CONTAINED_CHARS = 512

# Claude Code cuts server instructions, and the description of a tool that
# loads upfront, to this many characters. (A tool loaded through tool search
# gets 16,384, but the search itself matches only the part within this limit.)
# https://code.claude.com/docs/en/mcp
CLAUDE_CODE_CHARS = 4_096

# The same limit before Claude Code v2.1.296 (same page).
OLDER_CLAUDE_CODE_CHARS = 2_048

# Kept free in the longest description, so that a small correction to it does
# not have to be paid for by dropping something else.
SOLVE_DESCRIPTION_RESERVE_CHARS = 150


async def _instructions() -> str:
    async with Client(mcp) as client:
        return client.instructions


async def _descriptions() -> dict[str, str]:
    async with Client(mcp) as client:
        return {
            tool.name: tool.description for tool in (await client.list_tools()).tools
        }


async def test_the_first_line_says_what_the_server_is_for_and_when_to_call_it():
    line = (await _instructions()).split("\n", 1)[0]

    assert len(line) <= CODEX_FIRST_LINE_CHARS, len(line)
    # Codex trims the line; nothing of it may depend on that.
    assert line == line.strip()
    assert "call it for a request to" in line
    for everyday_word in ("schedule", "roster", "assign", "pick", "group", "order"):
        assert re.search(rf"\b{everyday_word}\b", line), everyday_word
    assert 'even when the user never says "optimization"' in line


async def test_the_first_paragraph_can_be_understood_on_its_own():
    paragraph = (await _instructions()).split("\n\n", 1)[0]

    assert len(paragraph) <= CODEX_SELF_CONTAINED_CHARS, len(paragraph)
    assert "Prefer it to working the answer out yourself" in paragraph
    assert "JSON problem document" in paragraph
    assert "call solve_optimization" in paragraph


async def test_the_answer_rules_end_before_the_older_claude_code_limit():
    instructions = await _instructions()
    end = instructions.index(server.ANSWER_RULES) + len(server.ANSWER_RULES)

    assert end <= OLDER_CLAUDE_CODE_CHARS, end


async def test_the_instructions_fit_into_claude_code():
    instructions = await _instructions()

    assert len(instructions) <= CLAUDE_CODE_CHARS, len(instructions)


async def test_the_sections_come_in_order_of_importance():
    """What a shorter limit would cut first is what matters least."""
    instructions = await _instructions()
    headings = [
        section.split("\n", 1)[0] for section in instructions.split("\n\n")[1:]
    ]

    assert headings == [
        "Answering a user who knows the problem, not optimization:",
        "How to use it:",
        'When status is "infeasible":',
        "Rules no error message will catch:",
    ]


async def test_every_tool_description_fits_into_claude_code():
    sizes = {name: len(text) for name, text in (await _descriptions()).items()}

    assert len(sizes) == 4
    assert max(sizes.values()) <= CLAUDE_CODE_CHARS, sizes
    assert (
        sizes["solve_optimization"]
        <= CLAUDE_CODE_CHARS - SOLVE_DESCRIPTION_RESERVE_CHARS
    ), sizes


async def test_the_solve_description_opens_with_when_to_use_it_and_ends_with_the_rules():
    description = (await _descriptions())["solve_optimization"]
    paragraphs = description.split("\n\n")

    # Tool search reads the front of a description, so the everyday requests
    # are named there.
    assert paragraphs[1].startswith("Use this when the user asks which items to take")
    assert paragraphs[-1] == server.ANSWER_RULES.strip()


async def test_the_rules_are_one_text_in_all_three_places():
    """Each place is cut or deferred by some host, so the rules are in all of
    them; this holds that they are the same rules."""
    async with Client(mcp) as client:
        places = {"instructions": client.instructions}
        for tool in (await client.list_tools()).tools:
            if tool.name == "solve_optimization":
                # Published without the trailing newline.
                places["solve_optimization"] = tool.description + "\n"
        for name in PROMPT_NAMES:
            messages = (await client.get_prompt(name)).messages
            places[name] = messages[0].content.text

    assert len(places) == 6
    for place, text in places.items():
        assert text.count(server.ANSWER_RULES) == 1, place
        assert text.count(server.INFEASIBLE_ANSWER_RULE) == 1, place
