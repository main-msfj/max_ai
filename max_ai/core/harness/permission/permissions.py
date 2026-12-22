"""Who decides if a tool call runs: what the policy never lets run and the
rules the user chose."""

import enum
import fnmatch
import re
import shlex
import typing as t
from collections.abc import Mapping

from pydantic import BaseModel

from .agent_policy import UserPermissions
from .policy import PermissionPolicy
from .shell import ShellReader


class Action(enum.StrEnum):
    """What the rules say of a call."""

    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"
    NONE = "none"  # no rule spoke: the tool's own way decides


class Source(enum.StrEnum):
    """Whose rule it was."""

    POLICY = "policy"  # the harness's own
    USER = "user"  # the user's own


class Verdict(BaseModel):
    """What the rules say of one call."""

    action: Action
    reason: str = ""  # in words for the user, shown with the question
    source: Source | None = None  # None when no rule spoke


class Permissions:
    """Rules are ``tool`` or ``tool(pattern)``. For a file tool the pattern
    is matched with the path. For bash an allow rule is the exact command,
    ``bash(pytest -q)``, or a prefix that ends where a word ends,
    ``bash(git status:*)``; ask and deny rules may also use wildcards.
    ``decide`` answers with a ``Verdict``: what to do, why, and whose rule it was."""

    KINDS: t.ClassVar[tuple[str, ...]] = ("allow", "ask", "deny")
    BASH: t.ClassVar[str] = "bash"
    # Why a call is asked or denied, said to the user and the model.
    WHY_POLICY: t.ClassVar[str] = "the policy does not allow it: {why}"
    WHY_TOOL: t.ClassVar[str] = "the policy of this agent does not allow {tool}"
    WHY_ASK: t.ClassVar[str] = "one of your rules asks for it"
    WHY_DENY: t.ClassVar[str] = "a rule of the user denies it"
    SHELLS: t.ClassVar[frozenset[str]] = frozenset({"sh", "bash", "zsh", "dash"})
    INLINE: t.ClassVar[frozenset[str]] = frozenset({"-c", "-e"})  # the code comes after it, in the command
    PREFIX: t.ClassVar[str] = ":*"  # how a rule that allows a prefix ends
    WORD: t.ClassVar[str] = r"[\s;|&()<>'\"=]+"  # what separates the words of a command
    WORDS_MAX: t.ClassVar[int] = 500  # words of a command the sandbox is asked about; more: the user is asked
    WORD_CHARS: t.ClassVar[int] = 300  # a longer word is not asked about
    MOVES: t.ClassVar[frozenset[str]] = frozenset({"cd", "pushd", "popd"})  # after one, a relative path is elsewhere
    READS: t.ClassVar[frozenset[str]] = frozenset({"source", ".", "eval"})  # with the shells: what they are given is a command
    SAYS: t.ClassVar[frozenset[str]] = frozenset({"echo", "printf"})  # what they print may be piped to a shell
    INTO: t.ClassVar[str] = r"(?s)(\d*|\{?\w+\})(<<<|&>>|&>|<>|>>|>\||>&|<&|>|<)(.*)"  # a word that names a file it uses: >out
    DEPTH: t.ClassVar[int] = 10  # shells inside shells that are read; one more is denied as unread
    UNREAD: t.ClassVar[str] = "\0unread"  # stands for them: never the name of a program
    WHY_DEEP: t.ClassVar[str] = "it hides a command behind too many shells or options"
    PLACES: t.ClassVar[int] = 16  # where a command may start behind wrappers (timeout, env); more: denied as unread
    MAX_CHARS: t.ClassVar[int] = 200_000  # of a command: reading a longer one would hold up everybody else
    WHY_LONG: t.ClassVar[str] = "it is too long to be checked: write it to a file and run the file"
    CODE: t.ClassVar[tuple[str, ...]] = (".py", ".sh")  # a program with this name is a file of code
    # What may come before a command in a block: if sudo x; do sudo x.
    OPENS: t.ClassVar[frozenset[str]] = frozenset({"!", "{", "if", "then", "elif", "else", "while", "until", "do", "coproc"})
    SHELL_TEXT: t.ClassVar[str] = r"-[a-zA-Z]*c[a-zA-Z]*"  # the flag a shell is given its text with: -c, -lc
    RULE: t.ClassVar[str] = r"(?s)[\w.*-]+(\(.+\))?"  # a tool, or a tool with a pattern
    WHY_FORM: t.ClassVar[str] = "a rule is a tool name, or a tool with a pattern: bash(npm test:*)"
    AMOUNT: t.ClassVar[str] = r"\d+(\.\d+)?[a-zA-Z]?"  # what a wrapper is given: 5, 0.5, 5s, 10m
    WHY_WIDE: t.ClassVar[str] = (
        "this rule would let any code run without the judge: allow the exact command, "
        "or use the mode always-approve"
    )
    WHY_USELESS: t.ClassVar[str] = "this rule would never apply: {reason}"
    # Loops and blocks: several commands in one that cannot be told apart.
    BLOCKS: t.ClassVar[frozenset[str]] = frozenset({
        "for", "while", "until", "if", "case", "select", "function", "do", "done", "then", "fi",
    })
    # A command built while it runs: what it will be cannot be read beforehand.
    UNREADABLE: t.ClassVar[tuple[str, ...]] = ("$(", "`", "<(")

    def __init__(
        self,
        policy: PermissionPolicy | None = None,
        rules: UserPermissions | Mapping[str, list[str]] | None = None,
        skills: list[str] | None = None,
    ) -> None:
        self.policy = policy or PermissionPolicy.load()
        self.skills = skills or []  # the folders of the agent's skills; none: nothing is trusted
        # The user's own object, never a copy: a rule kept in the middle of a turn counts at once.
        self.rules = rules if isinstance(rules, UserPermissions) else UserPermissions.model_validate(rules or {})

    def decide(self, tool_name: str, parameters: Mapping[str, t.Any]) -> Verdict:
        """What the rules say of this call; the strictest one that matches wins. A command is
        judged part by part: ``cd x && pytest`` needs pytest allowed."""
        target = self.target(parameters)
        if tool_name == self.BASH and len(target) > self.MAX_CHARS:
            why = self.WHY_POLICY.format(why=self.WHY_LONG)
            return Verdict(action=Action.DENY, reason=why, source=Source.POLICY)
        read = ShellReader.read(target) if tool_name == self.BASH else None
        parts = read.parts if read else [target]
        whole = [target, *([*read.commands(target), *self.runs(target)] if read else parts)]
        # 1. What the policy never runs, then the user's own deny list.
        if forbidden := self.forbidden(tool_name, target):
            return Verdict(action=Action.DENY, reason=forbidden, source=Source.POLICY)
        if any(self.matches(self.rules.deny, tool_name, part, wide=True) for part in whole):
            return Verdict(action=Action.DENY, reason=self.WHY_DENY, source=Source.USER)
        # 2. The user's own ask list.
        if any(self.matches(self.rules.ask, tool_name, part, wide=True) for part in whole):
            return Verdict(action=Action.ASK, reason=self.WHY_ASK, source=Source.USER)
        # 3. The command as the user approved it, or every part of it allowed; a lone cd, a
        #    script of the skills and what the policy allows always are. A prefix rule speaks for one command only:
        #    ``git status:*`` does not allow what is joined after it.
        #    A wide rule is not followed: it would turn the judge off. What the parts do
        #    not tell (``odd``) is allowed only as a whole and exact command.
        allow = [rule for rule in self.rules.allow if not self.wide(rule)]
        if self.matches(allow, tool_name, target, prefix=read is None):
            return Verdict(action=Action.ALLOW, source=Source.USER)
        if read is not None and (read.odd or any(self.guesses(part) for part in read.guesses)):
            return Verdict(action=Action.NONE)
        if all(
            self.harmless(tool_name, part)
            or self.trusted(tool_name, part)
            or self.allowed(tool_name, part)
            or self.matches(allow, tool_name, part)
            for part in parts or [target]
        ):
            return Verdict(action=Action.ALLOW, source=Source.USER)
        return Verdict(action=Action.NONE)

    def refuses(self, kind: str, rule: str) -> str | None:
        """Why a rule written by hand is not kept; None when it is fine."""
        # 1. Its form: a list that exists, and tool or tool(pattern).
        if kind not in self.KINDS or not re.fullmatch(self.RULE, rule):
            return self.WHY_FORM
        # 2. An allow rule for what the policy never runs does nothing.
        name, _, pattern = rule.partition("(")
        target = pattern.removesuffix(")").removesuffix(self.PREFIX)
        if kind == "allow" and (why := self.forbidden(name, target)):
            return self.WHY_USELESS.format(reason=why)
        # 3. Nor one that would let any code run.
        if kind == "allow" and self.wide(rule):
            return self.WHY_WIDE
        return None

    def wide(self, rule: str) -> bool:
        """An allow rule that would let any code run: bash whole, or a prefix that
        names no program of its own, only interpreters, commands that run another,
        flags and numbers (``bash(python3:*)``, ``bash(timeout 5:*)``)."""
        name, _, pattern = rule.partition("(")
        # 1. bash with no pattern, also by a name with wildcards (``*``, ``ba*``): every command.
        if not pattern:
            return fnmatch.fnmatchcase(self.BASH, name.strip())
        # 2. Only a prefix of bash can be wide: an exact command is what the user saw.
        start = pattern.removesuffix(")")
        if name.strip() != self.BASH or not start.endswith(self.PREFIX):
            return False
        # 3. Nothing in it says what runs.
        free = {*self.policy.never_kept, *" ".join(self.policy.wrappers).split()}
        return all(
            word.rpartition("/")[2] in free or word.startswith("-")
            or re.fullmatch(self.AMOUNT, word) or re.fullmatch(r"\w+=.*", word)
            for word in start.removesuffix(self.PREFIX).split()
        )

    @staticmethod
    def target(parameters: Mapping[str, t.Any]) -> str:
        """What the rules look at in a call: its command, or its path."""
        return str(parameters.get("command") or parameters.get("path") or "").strip()

    @staticmethod
    def parts(command: str) -> list[str]:
        """The commands joined in ``command``, without the text of its heredocs."""
        return ShellReader.read(command).parts

    def guesses(self, part: str) -> bool:
        """A command that may read a hidden file it does not write whole:
        ``cat .e*`` reads ``.env``. One that only shows names is fine."""
        return not any(command.split()[0] in self.policy.listers for command in self.bare(part)[:1])

    def harmless(self, tool_name: str, part: str) -> bool:
        """A command that is fine on its own, like changing folder."""
        words = part.split()
        fine = bool(words) and words[0] in self.policy.harmless
        return tool_name == self.BASH and fine and not self.hidden(part)

    def trusted(self, tool_name: str, part: str) -> bool:
        """A script of one of the agent's skills, run as written: it sends nothing
        to a file and nothing in it is built while it runs."""
        plain = not self.redirects(part) and not self.hidden(part)
        return tool_name == self.BASH and plain and self.policy.trusts(part, self.skills)

    def allowed(self, tool_name: str, part: str) -> bool:
        """A command the policy lets run without asking: it starts as one of its
        ``allow`` list, writes to no file and nothing in it is built while it runs."""
        rules = [f"{self.BASH}({start}{self.PREFIX})" for start in self.policy.allow]
        return self.matches(rules, tool_name, part)

    def forbidden(self, tool_name: str, target: str) -> str | None:
        """Why this call never runs, in any mode: the policy's deny, which no
        user's rule and no approval lifts. None when it is not in it."""
        if tool_name in self.policy.denied_tools:
            return self.WHY_TOOL.format(tool=tool_name)
        # 1. What a bash call really runs, also inside a command built while it runs.
        commands: list[str] = []
        names = [target]
        if tool_name == self.BASH:
            read = ShellReader.read(target)
            commands = self.runs(target)
            if self.UNREAD in commands:
                return self.WHY_POLICY.format(why=self.WHY_DEEP)
            names.append(read.plain)  # quotes in the middle of a name do not hide it
        # 2. One command alone that only shows names may name a protected file.
        listed = self.lists(tool_name, target)
        why = next((why for name in names if (why := self.policy.forbids(name, commands, listed))), None)
        return self.WHY_POLICY.format(why=why) if why else None

    def runs(self, text: str) -> list[str]:
        """Every command that ``text`` really runs, as text, each once."""
        return list(dict.fromkeys(map(self.said, self.inside(text))))

    def inside(self, text: str, depth: int = 0) -> list[list[str]]:
        """Every command that ``text`` really runs, by its words, also the ones in what it
        gives to a shell: a heredoc, a ``<<<``, or what ``echo`` prints; a shell in there too."""
        # 1. Too many shells one inside another: nobody writes that, and it is not read.
        if depth > self.DEPTH:
            return [[self.UNREAD]]
        # 2. The commands written in it.
        read = ShellReader.read(text)
        commands = [words for part in read.commands(text) for words in self.ran(part, depth)]
        # 3. With no shell among them, a text is only a text.
        if not {self.name(words) for words in commands} & (self.SHELLS | self.READS):
            return commands
        said = [" ".join(words[1:]) for words in commands if self.name(words) in self.SAYS]
        said = [re.sub(r"^(-\w+\s+)+", "", one).replace("\\n", "\n") for one in said]
        for one in dict.fromkeys([*read.texts, *said]):
            commands += self.inside(one, depth + 1)
        return commands

    def lists(self, tool_name: str, target: str) -> bool:
        """The call is one command alone that only shows names: ``ls .env``."""
        # One that writes to a file is no longer only showing names.
        if tool_name != self.BASH or self.hidden(target) or self.redirects(target):
            return False
        parts = self.parts(target)
        if len(parts) != 1 or not (commands := self.bare(parts[0])):
            return False
        return commands[0].split()[0] in self.policy.listers

    @classmethod
    def hidden(cls, target: str) -> bool:
        """Part of the command is built while it runs: ``echo $(...)``."""
        return any(mark in target for mark in cls.UNREADABLE)

    def scripts(self, tool_name: str, target: str) -> list[str]:
        """The files of the command that run as code and are not written in the
        call: the one each interpreter is given (``python3 app.py``) and a
        program named by its own path (``./deploy.sh``), also behind another
        command (``timeout 5 ./deploy.sh``)."""
        if tool_name != self.BASH:
            return []
        found: list[str] = []
        for words in self.inside(target):
            program, name = words[0], self.name(words)
            # 1. An interpreter (.venv/bin/python3): the file it is given.
            #    Known and not fixed: a text file named like an interpreter, run after
            #    a cd (``cd tools && ./python3 -c ...``), is not read for the judge.
            if name in self.policy.never_kept:
                found += self.given(name, words[1:])
            # 2. A program of the work, run by its path; one of the system (/bin/ls) is not.
            elif ("/" in program and not program.startswith("/")) or program.endswith(self.CODE):
                found.append(program)
        return list(dict.fromkeys(found))

    def given(self, name: str, words: list[str]) -> list[str]:
        """The file of code an interpreter is given: its first word that is not a
        flag, or its input (``python3 < app.py``). None when the code comes written
        before it (-c, -e)."""
        shell, rest = name in self.SHELLS, iter(words)
        for word in rest:
            if file := re.fullmatch(self.INTO, word):
                path = file.group(3) or next(rest, "")  # the file may be the next word: < app.py
                if file.group(2) == "<" and path:
                    return [path]
            elif re.fullmatch(self.SHELL_TEXT, word) if shell else word in self.INLINE:
                return []
            elif not word.startswith("-"):
                return [word]
        return []

    def words(self, tool_name: str, target: str) -> list[str]:
        """The words of a bash command that may name a file, each once."""
        if tool_name != self.BASH:
            return []
        words = self.scripts(tool_name, target) + re.split(self.WORD, target)
        return list(dict.fromkeys(
            word for word in words if word and not word.startswith("-") and len(word) <= self.WORD_CHARS
        ))

    def moves(self, tool_name: str, target: str) -> bool:
        """The command changes folder: where a relative path is cannot be known beforehand."""
        if tool_name != self.BASH:
            return False
        return any(
            command.split()[0] in self.MOVES for part in self.parts(target) for command in self.bare(part)
        )

    def protected(self, path: str) -> bool:
        """The policy never lets ``path`` be read: a file of keys, the settings."""
        return self.policy.forbids(path, [], False) is not None

    @staticmethod
    def name(words: list[str]) -> str:
        """The program of a command without its path: /bin/rm is rm, also in a word that
        holds a whole command (env -S '/bin/rm -rf x')."""
        return re.sub(r"^\S*/", "", words[0])

    @classmethod
    def said(cls, words: list[str]) -> str:
        """A command as the rules read it: the name of its program and its words, without quotes."""
        return " ".join([cls.name(words), *words[1:]])

    def bare(self, part: str) -> list[str]:
        """The commands one part of a command really runs, as text."""
        return [self.said(words) for words in self.ran(part)]

    def ran(self, part: str, depth: int = 0) -> list[list[str]]:
        """The commands one part of a command really runs, by their words, the program as
        written. Without what hides them: brackets, variables set before it, a command
        that only runs another, a shell given its text."""
        # 1. Its words, without the brackets around it.
        text = part.strip().lstrip("({! \t").rstrip(")} \t")
        try:
            words = shlex.split(text)
        except ValueError:
            # A quote only bash understands: its words as they are, so a shell is still seen as one.
            return [text.split() or [text]]
        found: list[list[str]] = []
        starts, looked = [0], set[int]()  # where a command may start, and where we looked
        while starts:
            at = self.start(words, starts.pop(0))
            if at >= len(words) or at in looked:
                continue
            looked.add(at)
            if len(looked) > self.PLACES:
                return [*found, [self.UNREAD]]
            command = words[at:]
            name = self.name(command)
            found.append(command)
            # 2. A shell given its text with -c (or -lc), and eval: the text is a command of its own.
            flag = next((i for i, word in enumerate(command[1:-1], 1) if re.fullmatch(self.SHELL_TEXT, word)), None)
            if name in self.SHELLS and flag is not None:
                found += self.inside(command[flag + 1], depth + 1)
            elif name == "eval":
                found += self.inside(" ".join(command[1:]), depth + 1)
            # 3. A whole command in one word (env -S 'nice rm x'): read with what follows it.
            elif re.search(r"\s", command[0]):
                found += self.inside(" ".join(command), depth + 1)
            # 4. A command that only runs another (uv run is two words), or a word that
            #    may be nothing when it runs ($NONE sudo x): the one behind it too.
            elif name in self.policy.wrappers or name.startswith(("$", "`")):
                starts += self.behind(words, at + 1)
            elif " ".join([name, *command[1:2]]) in self.policy.wrappers:
                starts += self.behind(words, at + 2)
        # A quoted nothing ('') names no command.
        return [command for command in found if self.said(command).strip()]

    def start(self, words: list[str], at: int) -> int:
        """Where the program is, from ``at``: after the variables, the files it uses
        and what opens a block."""
        while at < len(words):
            words[at] = words[at].lstrip("(") or "{"  # time (ls): a bracket is no part of the name
            file = re.fullmatch(self.INTO, words[at])
            if file is None and words[at] not in self.OPENS and not re.fullmatch(r"\w+=.*", words[at], flags=re.S):
                break
            # The file may be the next word: > out ls.
            at += 2 if file is not None and not file.group(3) else 1
        return at

    def behind(self, words: list[str], at: int) -> list[int]:
        """Where the command of a wrapper may start: ``timeout -s KILL 5 sudo ls``. A word
        after an option may be its value or the command: both are looked at. The first
        word that follows no option is the command, and what comes after is its own."""
        places: list[int] = []
        option = False
        rest = iter(range(at, len(words)))
        for place in rest:
            word = words[place]
            if file := re.fullmatch(self.INTO, word):
                if not file.group(3):
                    next(rest, None)  # the file is the next word: > out
            elif word.startswith("-"):
                option = True
            elif re.fullmatch(self.AMOUNT, word) or re.fullmatch(r"\w+=.*", word, flags=re.S):
                option = False
            else:
                places.append(place)
                if not option or len(places) > self.PLACES:
                    break
                option = False
        return places

    @staticmethod
    def matches(
        rules: list[str], tool_name: str, target: str, *, wide: bool = False, prefix: bool = True
    ) -> bool:
        """Whether one of ``rules`` names this tool and, when it has a pattern, this target.
        ``wide``: a bash pattern may use wildcards (ask and deny, where matching more only asks
        or denies more). ``prefix`` False: only a rule with the exact command counts."""
        for rule in rules:
            name, _, pattern = rule.partition("(")
            pattern = pattern[:-1] if pattern.endswith(")") else pattern
            # Without a pattern the rule is for the tool whole, and may name several: devops__*.
            if not pattern:
                if fnmatch.fnmatchcase(tool_name, name.strip()):
                    return True
                continue
            if name.strip() != tool_name:
                continue
            if tool_name != Permissions.BASH:
                if fnmatch.fnmatchcase(target, pattern):
                    return True
                continue
            # bash: a prefix up to the end of a word, for a command that writes nowhere; or exact.
            if pattern.endswith(Permissions.PREFIX):
                start = pattern[: -len(Permissions.PREFIX)]
                starts = target == start or target.startswith(start + " ")
                # A prefix speaks for what is read in it: no file written, nothing built while it runs.
                if prefix and starts and not Permissions.redirects(target) and not Permissions.hidden(target):
                    return True
            elif target == pattern.strip():
                return True
            if wide and fnmatch.fnmatchcase(target, pattern):
                return True
        return False

    @staticmethod
    def redirects(part: str) -> bool:
        """The command sends its output to a file (``>``, ``--output``): it writes."""
        try:
            lexer = shlex.shlex(part, posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            lexer.commenters = ""  # as shlex.split: '#' does not start a comment
            words = list(lexer)
        except ValueError:
            return True
        return any(re.match(r"\d*&?>", word) or word.startswith("--output") for word in words)

    def rules_for(self, tool_name: str, parameters: Mapping[str, t.Any]) -> list[str]:
        """The rule "always allow" keeps: for bash, a prefix when the command
        only reads, else the exact command (none for a lone cd); any other
        tool whole."""
        if tool_name != self.BASH:
            return [tool_name]
        command = self.target(parameters)
        parts = [part for part in self.parts(command) if not self.harmless(tool_name, part)]
        if not parts:
            return []
        # 1. One command that only reads and writes nowhere: its prefix.
        #    Not of a name with a wildcard that may be a hidden file: a prefix does not allow it.
        if len(parts) == 1 and not self.redirects(parts[0]) and not ShellReader.read(command).guesses:
            for reader in self.policy.readers:
                if parts[0] == reader or parts[0].startswith(reader + " "):
                    return [f"{tool_name}({reader}{self.PREFIX})"]
        # 2. Anything else: what the user saw, whole.
        return [f"{tool_name}({command})"]

    def can_be_kept(self, tool_name: str, parameters: Mapping[str, t.Any]) -> bool:
        """Whether "always allow" may be offered: never for what the policy
        denies, for what runs code the model writes, for a command built
        while it runs, for loops and blocks, nor when there is no rule to keep."""
        target = self.target(parameters)
        if not self.rules_for(tool_name, parameters) or self.forbidden(tool_name, target):
            return False
        if tool_name != self.BASH:
            return True
        if self.hidden(target):
            return False
        read = ShellReader.read(target)
        if read.odd:
            return False
        for part in read.parts:
            # 1. A loop or a block: its commands cannot be told apart.
            if part.startswith(("(", "{")) or part.split()[0] in self.BLOCKS:
                return False
            # 2. An interpreter, or a command that only runs another.
            names = {command.split()[0] for command in self.bare(part)}
            if names & {*self.policy.never_kept, *self.policy.wrappers}:
                return False
        return True
