---
description: Start a hands-free, two-way spoken conversation with Claude Code (claude-talk)
argument-hint: "[extra claude-talk flags, e.g. --headphones]"
allowed-tools: Bash(claude-talk talk --cwd:*), Bash(claude-talk --version)
---

The user wants to talk to Claude Code out loud using **claude-talk** (the
`claude-code-voice-assistant` project). This is a two-way spoken session: the
user speaks, Claude answers by voice, and the user can interrupt (barge-in).
It is NOT Claude Code's built-in `/voice` dictation.

Do this:

1. Check it is installed: run `claude-talk --version`. If that fails, tell the
   user to install it from the project's GitHub repository and stop:

   ```
   pipx install --python python3.12 git+https://github.com/Akhilvallala1/claude-code-voice-assistant
   ```

   Do not suggest installing a package by bare name from PyPI.
2. Start the spoken session in the current project directory with the Bash
   tool, using `run_in_background: true` (a voice session lasts longer than
   the Bash tool timeout), then tell the user to start talking:

   ```
   claude-talk talk --cwd "$PWD" --continue $ARGUMENTS
   ```

   `--continue` resumes the most recent claude-talk conversation for this
   directory and starts a fresh one automatically when there is none. If an
   older claude-talk prints that no previous session exists, rerun the same
   command without `--continue`.

   This starts a separate Claude Code session for the conversation (it does
   not take over this one).

   The permission mode is `plan` (read-only). When launched from `/talk`,
   claude-talk refuses any other permission mode unless the user explicitly
   passes `--allow-unsafe-mode-from-talk` as well. Never add that flag or a
   different `--permission-mode` yourself; only pass what the user typed.
3. The session keeps running in the background until the user says
   "goodbye" or "end talk", stays silent longer than the silence timeout, or
   presses Ctrl-C. Models are downloaded on the first run (tens of MB).
4. When it ends, claude-talk prints the Claude Code session id and the exact
   `claude --resume <id>` command. Read the background task output and show
   that command to the user so they can continue the same conversation in the
   terminal.

If the Bash tool cannot use the microphone from here (for example in a remote
or sandboxed shell), tell the user to run `claude-talk talk` themselves in a
separate terminal instead.
