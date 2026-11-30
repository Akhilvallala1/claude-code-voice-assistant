---
description: Start a hands-free, two-way spoken conversation with Claude Code (claude-talk)
allowed-tools: Bash(claude-talk from-talk --cwd:*), Bash(claude-talk --version)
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
   claude-talk from-talk --cwd "$PWD"
   ```

   Run exactly that command. Do not add any other flag or argument:
   `from-talk` accepts only `--cwd` and refuses anything else. It resumes the
   most recent claude-talk conversation for this directory (or starts a fresh
   one), in `plan` (read-only) permission mode with project settings off and
   spoken tool confirmation on. These cannot be changed from `/talk`; a user
   who wants other settings must run `claude-talk talk ...` in their own
   terminal.

   This starts a separate Claude Code session for the conversation (it does
   not take over this one).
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
