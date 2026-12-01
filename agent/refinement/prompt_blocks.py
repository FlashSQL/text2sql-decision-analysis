"""Every English string the refinement harness puts into a prompt, and the functions that assemble the arm blocks.

Prompt of every review call (review_loop.run_review):
    prefix  = captured Q0 prompt + "\\n" + POST_Q0_HEADER + "\\n" + json([Q0 registration event, system execution of Q0])
              + "\\n\\n" + review_instruction(...).format(cid) + "\\n"         (identical bytes in every arm)
    prompt  = prefix + "\\n" + ARM_BLOCK + per-turn header + "\\n" + REVIEW_EVENTS_HEADER + "\\n" + json(review events)

Only ARM_BLOCK (and, for the question arms, the question-turn header) differs between arms.  The per-turn action list
is core.base_loop.instructions (channel "probe" only) with the budget numbers of settings.CALL_CAP / ACTION_UNITS.
Execution results are rendered by render_preview below.
"""

from __future__ import annotations

# ----------------------------------------------------------------------------- common context
POST_Q0_HEADER = "Observed events after that call (complete, no summarization):"
REVIEW_EVENTS_HEADER = "Observed events in this review (complete, no summarization):"
# Shown (as an event) when a submitted query has not been executed in the review; the system then executes it.
DEFERRED_MESSAGE = (
    "Not accepted yet: {cid} has not been executed in this review. The system executed it (next event). "
    'Read the result, then submit ANSWER again: ANSWER {{"candidate_id":"{cid}"}} to keep it, '
    "or a corrected query."
)

# ----------------------------------------------------------------------------- common review instruction
# Four labelled parts on separate lines.  Identical in every arm.
REVIEW_INSTRUCTION = (
    "Review turn. These instructions, the action list and the budget line below replace the ones stated earlier.\n"
    "Under review: candidate {cid}, the first query you registered. The system has executed it; its execution result "
    "(the error message or the result rows) is the last event above.\n"
    "Checklist: check {cid} against the request on three points.\n"
    "- Scope: which rows it reads and which rows it filters, and with which values.\n"
    "- Calculation: the grouping, the aggregation and arithmetic, the ordering and limits, and the output columns.\n"
    "- Joins: the join keys, the join type, and whether a join duplicates rows.\n"
    "Revision rule: change {cid} only when you have found a specific defect, and fix that defect. If you conclude that "
    '{cid} is correct, submit it unchanged with ANSWER {{"candidate_id":"{cid}"}}.\n'
    "Procedure: a corrected query must be executed and its result read before you submit it. Register it with CANDIDATE "
    "and run it with EXECUTE. If you submit a corrected query that has not been executed, the system executes it and asks "
    "you to submit again."
)
# --no-checklist (HarnessConfig.include_checklist=False): the Checklist line and its three "- " lines are replaced by
# this one line; every other line of REVIEW_INSTRUCTION is unchanged.  Applies to every arm.
CHECKLIST_PART = (
    "Checklist: check {cid} against the request on three points.\n"
    "- Scope: which rows it reads and which rows it filters, and with which values.\n"
    "- Calculation: the grouping, the aggregation and arithmetic, the ordering and limits, and the output columns.\n"
    "- Joins: the join keys, the join type, and whether a join duplicates rows.\n"
)
NO_CHECKLIST_LINE = "Review: check {cid} against the request and the evidence already available. Lack of information about a choice is not by itself evidence that the current choice is wrong.\n"
assert REVIEW_INSTRUCTION.count(CHECKLIST_PART) == 1
REVIEW_INSTRUCTION_NO_CHECKLIST = REVIEW_INSTRUCTION.replace(CHECKLIST_PART, NO_CHECKLIST_LINE)


# --no-q0-id-answer (HarnessConfig.q0_id_answer=False): the reviewed query can no longer be kept by naming its
# candidate ID.  Three changes, nothing else: (1) this sentence of the review instruction, (2) the ", or ANSWER
# {"candidate_id":"c1"}" clause of the per-turn ANSWER line, (3) an ANSWER naming the Q0 candidate ID before the last
# call is rejected (no action unit charged) with Q0_ID_REJECT; on the last call it is still accepted.  Keeping Q0 stays
# possible by writing its SQL text after ANSWER (accepted at once: Q0 was executed by the system).
Q0_ID_SENTENCE = 'If you conclude that {cid} is correct, submit it unchanged with ANSWER {{"candidate_id":"{cid}"}}.'
Q0_TEXT_SENTENCE = (
    "If you conclude that {cid} is correct, submit it unchanged by writing its complete SQL text after ANSWER."
)
ACTION_ANSWER_ID_CLAUSE = ', or ANSWER {"candidate_id":"c1"}'
Q0_ID_REJECT = (
    "A candidate ID of the query under review is not accepted as the final answer. Write ANSWER followed by "
    "the complete SQL text."
)
assert REVIEW_INSTRUCTION.count(Q0_ID_SENTENCE) == 1 and REVIEW_INSTRUCTION_NO_CHECKLIST.count(Q0_ID_SENTENCE) == 1


def review_instruction(include_checklist=True, q0_id_answer=True):
    """The common review instruction (unformatted, ``{cid}`` placeholders) for the checklist / Q0-ID switches."""
    s = REVIEW_INSTRUCTION if include_checklist else REVIEW_INSTRUCTION_NO_CHECKLIST
    return s if q0_id_answer else s.replace(Q0_ID_SENTENCE, Q0_TEXT_SENTENCE)


def strip_answer_id_clause(header):
    """--no-q0-id-answer: the per-turn action list without the candidate-ID clause of its ANSWER line."""
    if header.count(ACTION_ANSWER_ID_CLAUSE) != 1:
        raise RuntimeError("per-turn ANSWER line does not contain the candidate-ID clause exactly once")
    return header.replace(ACTION_ANSWER_ID_CLAUSE, "")


# ----------------------------------------------------------------------------- E: EX-based error feedback
E_SENTENCE = "System check: candidate {cid} does not return the correct answer for this request."

# ----------------------------------------------------------------------------- ED: decisions to re-examine
ED_INTRO = (
    "The request and the information available before candidate {cid} was registered do not resolve the choices "
    "listed below. Review how the SQL handles each choice. Listing a choice here does not mean that the SQL's "
    "current choice is wrong."
)
ED_ITEM = "- {question}"

# ----------------------------------------------------------------------------- EDT: + targeted explanation
# Block = E sentence + the ED block (unchanged) + EDT_INTRO and the Specified statement of each listed decision, in the
# list's order.  Only the listed (designated) decisions' statements, not the item's full Specified text.  No question turn.
EDT_INTRO = "Additional information about the choices listed above:"
EDT_ITEM = "- {statement}"

# ----------------------------------------------------------------------------- TG: type-guided review
# Block = E sentence (when the switch is on) + TG_INTRO + the eight type lines.  Same text for every checkpoint: no
# designated list, no annotations, no question turn.
TG_INTRO = (
    "The choices a query makes fall into the eight types listed below. For each type that applies to this request, "
    "compare the SQL with the request and the evidence already available. Listing a type here does not mean that "
    "the SQL's current choice is wrong."
)
TG_ITEMS = (
    "- Column: which column does each phrase in the request refer to?",
    "- Value: which stored value does each phrase in the request refer to?",
    "- Format: how should a stored value be read or converted?",
    "- Linkage: which keys join the relevant tables?",
    "- Entity: what does one counted item stand for?",
    "- Scope: which records and periods does the answer include?",
    "- Calculation: which formula computes the requested measure?",
    "- Output: which columns and rows does the answer return, and in what order?",
)


def render_type_guide():
    """TG text (no surrounding E sentence)."""
    return TG_INTRO + "\n" + "\n".join(TG_ITEMS)


# ----------------------------------------------------------------------------- EDQ (user clarification) / EDN: question turns
QUESTION_INSTRUCTION = (
    "Before deciding whether to revise the SQL, ask the user a clarification question about a choice listed "
    "above. Choose the question whose answer would be most useful for reviewing the SQL. Reply with ASK "
    "followed by your question. You will receive the user's answer before continuing the review."
)
# appended to QUESTION_INSTRUCTION on the second and third question turns
MORE_QUESTION_NOTE = (
    " You may ask the user another question, up to three questions in total; reply ASK <question>, or DONE "
    "if you have no further question."
)
# Second line of a question turn: the first question turn allows ASK only, the later ones ASK or DONE.
QUESTION_TURN_NOTE_FIRST = (
    "Allowed action in this turn: ASK only. A question turn does not use any of your DB actions. "
    "LLM calls left including this one: {calls}."
)
QUESTION_TURN_NOTE_LATER = (
    "Allowed actions in this turn: ASK or DONE. A question turn does not use any of your DB actions. "
    "LLM calls left including this one: {calls}."
)


def question_turn_header(turn, calls_left):
    """Header of question turn ``turn`` (0-based) with ``calls_left`` model calls left including this one."""
    note = QUESTION_TURN_NOTE_FIRST if turn == 0 else QUESTION_TURN_NOTE_LATER
    return QUESTION_INSTRUCTION + (MORE_QUESTION_NOTE if turn > 0 else "") + "\n" + note.format(calls=calls_left)


# ----------------------------------------------------------------------------- EF: explanation given directly
# The block is E_SENTENCE + blank line + the revision's Specified text, which starts with this marker line.
EF_MARKER_LINE = "Additional information:"

# ----------------------------------------------------------------------------- EDQ answerer (simulated user side)
ANSWERER_SYSTEM = (
    "You answer a user's clarification question about a database question. You know ONLY the numbered statements you are "
    "given. Never mention that you are reading statements, never list or paste the statements, and never write SQL."
)
ANSWERER_PROMPT = (
    "The user asked this clarification question about their database request:\n{question}\n\n"
    "Statements you know (the only facts you may use):\n{statements}\n\n"
    "Answer the question in 1 to 3 sentences using only these statements. Answer only what was asked; do not repeat "
    "statements that the question does not ask about. If the statements do not answer the question, reply with exactly this "
    "text and nothing else:\n{neutral}"
)
ANSWERER_MAX_OUTPUT_TOKENS = 4096

# ----------------------------------------------------------------------------- neutral reply
# Used in both places: every EDN (placebo) answer, and the EDQ answerer's fallback ({neutral} in ANSWERER_PROMPT).
# It differs from the neutral reply of the agent runs (runner/questions/<benchmark>.json "neutral_reply").
NEUTRAL_REPLY = "No additional information is available about this question."


# ----------------------------------------------------------------------------- execution-result preview (display only)
# One rule for every result shown in the repair turn: the system's execution of Q0 in the common block and every later
# EXECUTE / PROBE / CHECK result.  It never changes the SQL (no LIMIT is added) and has no part in EX scoring.
# This is NOT the rendering the agent saw while generating Q0 (core.tools render_rows: values and a row-count line only).
PREVIEW_ROWS_LINE = "Rows returned: {n}"
PREVIEW_ROWS_LINE_OVER_CAP = "Rows returned: more than {cap}"
PREVIEW_COLUMNS_LINE = "Columns: {columns}"
PREVIEW_COLUMNS_UNKNOWN = "(column names not available)"
PREVIEW_OMITTED_LINE = "[{n} additional rows omitted]"
PREVIEW_OMITTED_LINE_OVER_CAP = "[more than {n} additional rows omitted]"
PREVIEW_CELL_CUT = "...[cell cut, {n} more characters]"
PREVIEW_TRUNCATED = "\n... [truncated to {max_chars} characters]"


def render_preview(
    columns, rows, *, over_cap=False, max_rows=20, cell_max_chars=200, max_chars=2000, count_cap=100_000
):
    """Model-visible text of one successful execution.  ``rows`` = the fetched rows (all of them, or the first
    ``count_cap`` + 1 when ``over_cap``).  Layout: row-count line, column-name line, up to ``max_rows`` rows
    (cells joined by ' | ', NULL for None, long cells cut with a marker), omitted-rows line, overall cap with a marker.
    """

    def cell(v):
        t = "NULL" if v is None else str(v)
        return (
            t if len(t) <= cell_max_chars else t[:cell_max_chars] + PREVIEW_CELL_CUT.format(n=len(t) - cell_max_chars)
        )

    n = len(rows)
    lines = [
        PREVIEW_ROWS_LINE_OVER_CAP.format(cap=count_cap) if over_cap else PREVIEW_ROWS_LINE.format(n=n),
        PREVIEW_COLUMNS_LINE.format(
            columns=" | ".join(str(c) for c in columns) if columns else PREVIEW_COLUMNS_UNKNOWN
        ),
    ]
    lines += [" | ".join(cell(v) for v in r) for r in rows[:max_rows]]
    if over_cap:
        lines.append(PREVIEW_OMITTED_LINE_OVER_CAP.format(n=count_cap - max_rows))
    elif n > max_rows:
        lines.append(PREVIEW_OMITTED_LINE.format(n=n - max_rows))
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars] + PREVIEW_TRUNCATED.format(max_chars=max_chars)
    return text


def render_designated(questions, cid):
    """ED list text (no surrounding E sentence).  ``questions`` = the designated decisions' neutral question texts, in order."""
    if not questions:
        raise ValueError("ED block needs at least one designated decision")
    return (
        ED_INTRO.format(cid=cid)
        + "\n"
        + "\n".join(ED_ITEM.format(question=" ".join(str(q).split())) for q in questions)
    )


def render_targeted(statements):
    """EDT statements part (no ED list, no E sentence).  ``statements`` = the designated decisions' Specified statements,
    in the order of the designated list; whitespace-normalised like the ED items."""
    if not statements:
        raise ValueError("EDT block needs at least one targeted statement")
    if any(not str(s).strip() for s in statements):
        raise ValueError("EDT block got an empty targeted statement")
    return EDT_INTRO + "\n" + "\n".join(EDT_ITEM.format(statement=" ".join(str(s).split())) for s in statements)


def arm_block(
    arm, cid, *, designated_questions=None, specified_text=None, include_e_sentence=True, targeted_statements=None
):
    """ARM_BLOCK for one arm.  Parts joined by a blank line, the block ends with a blank line;
    S (and any arm reduced to nothing) is the empty string.  ``targeted_statements`` is read by EDT only and must be
    aligned one-to-one with ``designated_questions``."""
    parts = []
    if arm != "S" and include_e_sentence:
        parts.append(E_SENTENCE.format(cid=cid))
    if arm in ("ED", "EDQ", "EDN"):
        parts.append(render_designated(designated_questions, cid))
    elif arm == "EDT":
        if not targeted_statements or len(targeted_statements) != len(designated_questions or []):
            raise ValueError("EDT needs exactly one targeted statement per designated decision")
        parts.append(render_designated(designated_questions, cid))
        parts.append(render_targeted(targeted_statements))
    elif arm == "EF":
        if not specified_text or not specified_text.startswith(EF_MARKER_LINE + "\n"):
            raise ValueError("EF needs the Specified text starting with the 'Additional information:' line")
        parts.append(specified_text)
    elif arm == "TG":
        parts.append(render_type_guide())
    elif arm not in ("S", "E"):
        raise ValueError(f"unknown arm {arm!r}")
    return ("\n\n".join(parts) + "\n\n") if parts else ""
