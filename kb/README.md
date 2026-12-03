# Knowledge base

Everything the chatbot knows about John. Whatever is in an approved file is public through the bot.

Rules the ingest script enforces:

- Only files with `status: approved` in the front matter are ingested. New or edited files start as `status: draft`.
- A section (`## heading`) containing `TODO(` is skipped.
- Each `## section` becomes one retrievable chunk, so write every section to stand on its own: say "John" and name the
  context ("at Avanade", "in his final year project") instead of "he" or "this project".
- The file `title` and the section heading are shown to visitors as the citation.
- This README is not ingested.

Never add: phone number, home address, salary, client names or client data.
