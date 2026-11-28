---
description: Start a hands-free, two-way spoken conversation with Claude Code (claude-talk)
argument-hint: "[extra claude-talk flags, e.g. --permission-mode acceptEdits --headphones]"
allowed-tools: Bash(claude-talk:*), Bash(python -m claude_code_voice_assistant:*)
---

The user wants to talk to Claude Code out loud using **claude-talk** (the
`claude-code-voice-assistant` package). This is a two-way spoken session: the
user speaks, Claude answers by voice, and the user can interrupt (barge-in).
It is NOT Claude Code's built-in `/voice` dictation.

Do this:

1. Check it is installed: run `claude-talk --version`. If that fails, tell the
   user to install it with `pipx install claude-code-voice-assistant` (or
   `uv tool install claude-code-voice-assistant`) and stop.
2. Start the spoken session in the current project directory with the Bash tool.
   Use `run_in_background: true` (a voice session lasts longer than the Bash
   tool timeout) and then tell the user to start talking:

   ```
   claude-talk talk --cwd "$PWD" $ARGUMENTS
   ```

   This starts a separate Claude Code session for the conversation (it does
   not take over this one).

   The default permission mode is `plan` (read-only). Only add
   `--permission-mode acceptEdits` or `bypassPermissions` if the user explicitly
   asked for it, and warn them that Claude will then change files or run
   commands from voice requests without asking.
3. The session runs in the foreground until the user says "goodbye",
   "end talk" or "stop talking", stays silent past the timeout, or presses
   Ctrl-C. Models are downloaded on the first run (tens of MB).
4. When it ends, claude-talk prints the Claude Code session id and the exact
   `claude --resume <id>` command. Read the background task output and show
   that command to the user so they can continue the same conversation in the
   terminal.

If the Bash tool cannot use the microphone from here (for example in a remote
or sandboxed shell), tell the user to run `claude-talk talk` themselves in a
separate terminal instead.
