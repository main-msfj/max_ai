"""Reads a bash command as bash does, without running it: which commands it holds.

It knows quotes, comments, heredocs and the commands built while it runs
(``$( )``, backticks, ``<( )``). It is not a whole parser of bash: what it is
not sure of is marked, never guessed. A command that is ``odd`` is not run
without asking, and one that is ``loose`` is also split by its marks alone,
so nothing hides from what the policy denies.
"""

from __future__ import annotations

import re
import typing as t
from dataclasses import dataclass, field


@dataclass
class Reading:
    """What a command holds."""

    MARKS: t.ClassVar[re.Pattern[str]] = re.compile(r"[;\n()`]|(?<!>)\||(?<![<>])&(?!>)")  # what joins commands; >& and >| do not

    parts: list[str] = field(default_factory=list[str])  # joined by ; & | or a new line, as written
    nested: list[str] = field(default_factory=list[str])  # written inside what is built while it runs
    guesses: list[str] = field(default_factory=list[str])  # the parts that may name a hidden file without writing it
    texts: list[str] = field(default_factory=list[str])  # given to a command on its input: heredocs and <<<
    plain: str = ""  # the command without quotes: .e''nv is .env
    odd: bool = False  # it has something the parts do not tell: never allowed by them
    loose: bool = False  # it may hold a command that was not seen

    def commands(self, text: str) -> list[str]:
        """Every command it may run. ``text`` is the command that was read."""
        split = [piece.strip() for piece in self.MARKS.split(text)] if self.loose else []
        return [*self.parts, *self.nested, *(piece for piece in split if piece)]


@dataclass
class Heredoc:
    """A heredoc whose text comes after the end of its line."""

    end: str  # the line that closes it
    quoted: bool  # its text is only text: nothing in it runs
    tabs: bool  # ``<<-``: tabs before a line do not count


class ShellReader:
    """One reading of one command: ``ShellReader.read(command)``."""

    # What is safe to pass over; anything else in ${ } or $(( )) is not read.
    NAME: t.ClassVar[re.Pattern[str]] = re.compile(r"\$\{\w+\}")
    SUM: t.ClassVar[re.Pattern[str]] = re.compile(r"\$\(\([\w\s+*/%$-]*\)\)")
    HEREDOC: t.ClassVar[re.Pattern[str]] = re.compile(r"<<(-?)[ \t]*((?:'[^'\n]*'|\"[^\"\n$`\\]*\"|\\[^\n]|[\w.,:+@%/-])+)")
    # They have rules of their own for what comes after.
    OTHER: t.ClassVar[re.Pattern[str]] = re.compile(r"(?:case|\[\[)(?=\s)")
    BRACES: t.ClassVar[re.Pattern[str]] = re.compile(r"\{[^\s{}]*\.[^\s{}]*\}")  # {.env,x}

    def __init__(self, text: str, found: Reading) -> None:
        self.text = text
        self.at = 0
        self.found = found
        self.plain: list[str] = []

    @classmethod
    def read(cls, command: str) -> Reading:
        found = Reading()
        reader = cls(command, found)
        found.parts = reader.script(closed_by=None)
        found.plain = "".join(reader.plain)
        return found

    # -------- A LIST OF COMMANDS -------------------------------------------------
    def script(self, closed_by: str | None) -> list[str]:
        """The commands from here to the end, or to the ``)`` that closes them."""
        text, found = self.text, self.found
        parts: list[str] = []
        part: list[str] = []
        waiting: list[Heredoc] = []  # their text starts at the next line
        gives = False  # the word is the text of a <<<
        fresh = True  # a word may start here: only there a # is a comment
        word = ""  # the word so far, without its quotes
        guess = False
        depth = 0

        def given_text() -> None:
            nonlocal gives
            if gives and word:
                found.texts.append(word)
                gives = False

        def end() -> None:
            nonlocal guess, word, gives
            given_text()
            gives = False
            if whole := "".join(part).strip():
                parts.append(whole)
                if guess:
                    found.guesses.append(whole)
            part.clear()
            guess, word = False, ""

        while self.at < len(text):
            start, char = self.at, text[self.at]
            two = text[start:start + 2]

            # 1. A comment: to the end of the line.
            if char == "#" and fresh:
                line = text.find("\n", start)
                self.at = len(text) if line < 0 else line
                continue

            # 2. Between commands. The text of the heredocs starts at a new line.
            # >| writes over a file: it joins nothing.
            if char in "\n;" or (char == "|" and text[start - 1:start] != ">") or (
                char == "&" and text[start - 1:start] not in ("<", ">") and two != "&>"
            ):
                self.at += 1
                self.plain.append(char)
                end()
                fresh = True
                if char == "\n":
                    for heredoc in waiting:
                        self.body(heredoc)
                    waiting.clear()
                continue

            # 3. Brackets: a subshell, a function or a pattern. Seen, not told apart.
            if char == ")" and closed_by and not depth:
                break
            if char in "()":
                found.odd = True
                # Behind other words it opens a function: ls () (make).
                found.loose |= two == "((" or (char == "(" and bool("".join(part).strip()))
                depth += 1 if char == "(" else -1
                self.at += 1
                part.append(char)
                self.plain.append(char)
                fresh, word = True, ""
                continue

            # 4. A heredoc; <<< gives a text, and has none.
            if two == "<<" and text[start:start + 3] != "<<<":
                if (given := self.HEREDOC.match(text, start)) is None:
                    found.odd = found.loose = True
                    self.at += 2
                else:
                    self.at = given.end()
                    name = given.group(2)
                    waiting.append(Heredoc(
                        end=re.sub(r"\\(.)|['\"]", r"\1", name), quoted=bool(re.search(r"['\"\\]", name)),
                        tabs=bool(given.group(1)),
                    ))
                    # A name that goes on with something we do not read.
                    if text[self.at:self.at + 1] not in ("", " ", "\t", "\n", ";", "|", "&", ")", "<", ">"):
                        found.odd = found.loose = True
                # Its mark is not kept: << and a name are no word of the command.
                fresh, word = False, ""
                continue
            if text.startswith("<<<", start):
                self.at += 3
                part.append("<<<")
                self.plain.append("<<<")
                fresh, word, gives = True, "", True
                # Whether a # right after it is a comment is not ours to say.
                if text[self.at:self.at + 1] == "#":
                    found.odd = found.loose = True
                continue

            # 5. A blank ends a word.
            if char in " \t":
                given_text()
                self.at += 1
                part.append(char)
                self.plain.append(char)
                fresh, word = True, ""
                continue

            # 6. A piece of a word: its quotes are taken off to see what it names.
            if fresh and self.OTHER.match(text, start):
                found.odd = found.loose = True
            if text.startswith("\\\n", start):
                # The line goes on. In the middle of a word it could join any mark.
                if not fresh:
                    found.odd = found.loose = True
                self.at += 2
                part.append(" ")
                self.plain.append(" ")
                continue
            if char in "*?[{" and word.rpartition("/")[2].startswith("."):
                guess = True  # .e* may be .env
            if char == "{" and self.BRACES.match(text, start):
                guess = True
            if two == "$'" and "\\" in text[start:text.find("'", start + 2) + 1]:
                guess = True  # $'\x2eenv' is .env
            said = self.piece()
            if waiting and "\n" in text[start:self.at]:
                found.odd = found.loose = True  # where the heredoc starts is not sure
            part.append(text[start:self.at])
            self.plain.append(said)
            word += said
            fresh = char in "<>"
            if fresh and text[self.at:self.at + 1] == "#":
                found.odd = found.loose = True

        # A heredoc with no text, or a bracket with no pair.
        if waiting or depth:
            found.odd = found.loose = True
        end()
        return parts

    # -------- PIECES OF A WORD ---------------------------------------------------
    def piece(self) -> str:
        """Pass one piece of a word: a quoted text, something built, or a
        character. What it says, without quotes."""
        text, start = self.text, self.at
        char = text[start]
        if char == "\\":
            self.at += 2
            return text[start + 1:start + 2]
        if char == "'":
            return self.until_quote(start + 1)
        if char == '"' or text.startswith('$"', start):
            self.at += 1 if char == '"' else 2
            return self.double()
        if text.startswith("$'", start):
            return self.ansi()
        if text[start:start + 2] in ("<(", ">("):
            self.found.odd = True
            return self.built(2)
        if char in "$`":
            return self.dollar()
        self.at += 1
        return char

    def until_quote(self, start: int) -> str:
        """The text of a single quote, which holds no other mark."""
        close = self.text.find("'", start)
        if close < 0:
            self.found.odd = self.found.loose = True
            close = len(self.text)
        self.at = close + 1
        return self.text[start:close]

    def ansi(self) -> str:
        """``$'…'``: here a backslash does count."""
        given = re.compile(r"\$'((?:\\.|[^'\\])*)'", re.S).match(self.text, self.at)
        if given is None:
            return self.until_quote(self.at + 2)
        self.at = given.end()
        return given.group(1)

    def double(self) -> str:
        """The text of a double quote, with what is built inside it."""
        said: list[str] = []
        while self.at < len(self.text):
            char = self.text[self.at]
            if char == '"':
                self.at += 1
                return "".join(said)
            if char == "\\":
                said.append(self.text[self.at:self.at + 2])
                self.at += 2
            elif char in "$`":
                said.append(self.dollar())
            else:
                said.append(char)
                self.at += 1
        self.found.odd = self.found.loose = True
        return "".join(said)

    def dollar(self) -> str:
        """A variable, or a command built while it runs: its commands are kept."""
        text, start = self.text, self.at
        # 1. A name or a sum with nothing else in it.
        if simple := self.NAME.match(text, start) or self.SUM.match(text, start):
            self.at = simple.end()
            return simple.group()
        # 2. Backticks: inside, a backslash hides another one.
        if text[start] == "`":
            given = re.compile(r"`((?:\\.|[^`\\])*)`", re.S).match(text, start)
            self.found.odd = True
            if given is None:
                self.found.loose = True
                self.at += 1
                return "`"
            self.at = given.end()
            inner = ShellReader(re.sub(r"\\([\\`$\"])", r"\1", given.group(1)), self.found)
            self.found.nested += inner.script(closed_by=None)
            return given.group()
        # 3. Sums and ${ } that are not simple are not read.
        if text.startswith(("$((", "${", "$["), start):
            self.found.odd = self.found.loose = True
        # 4. $( ): a list of commands of its own.
        elif text.startswith("$(", start):
            self.found.odd = True
            return self.built(2)
        self.at += 1
        return "$"

    def built(self, mark: int) -> str:
        """The commands inside ``$( )`` or ``<( )``, whose mark takes ``mark`` characters."""
        start = self.at
        inner = ShellReader(self.text, self.found)
        inner.at = start + mark
        self.found.nested += inner.script(closed_by=")")
        if inner.at >= len(self.text):
            self.found.loose = True  # never closed
        self.at = inner.at + 1
        return self.text[start:self.at]

    # -------- HEREDOCS -----------------------------------------------------------
    def body(self, heredoc: Heredoc) -> None:
        """Pass the text of a heredoc, to the line that closes it. Bash asks
        for that line exactly: one with a space before it is text."""
        text, start = self.text, self.at
        before = ""  # lines that ended with a backslash: bash joins them to the next, also to find the end
        while self.at < len(text):
            stop = text.find("\n", self.at)
            line = text[self.at:] if stop < 0 else text[self.at:stop]
            body_end, self.at = self.at, len(text) if stop < 0 else stop + 1
            whole = before + line
            if (whole.lstrip("\t") if heredoc.tabs else whole) == heredoc.end:
                self.expand(text[start:body_end], heredoc)
                return
            tail = len(line) - len(line.rstrip("\\"))
            before = whole[:-1] if not heredoc.quoted and tail % 2 == 1 else ""
        self.found.odd = self.found.loose = True
        self.expand(text[start:], heredoc)

    def expand(self, body: str, heredoc: Heredoc) -> None:
        """Keep the text of a heredoc. What is built inside it runs too, unless its name was quoted."""
        self.found.texts.append(re.sub(r"(?m)^\t+", "", body) if heredoc.tabs else body)
        if heredoc.quoted:
            return
        inner = ShellReader(body, self.found)
        while inner.at < len(body):
            if body[inner.at] == "\\":
                inner.at += 2
            elif body[inner.at] in "$`":
                inner.dollar()
            else:
                inner.at += 1
