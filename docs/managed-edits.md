# Propose a working-file edit

1. Add a UTF-8 text file to the Working folder in an ordinary project chat. Select a trusted local model in settings.
2. Type a change in the message box. Choose **Propose file edit**, select the working file and generate a proposal. This works without a skill folder. Only the task, selected file and proposal instructions go to the local model. Other files and chat history stay out of this request.
3. Read the diff. Choose **Approve and apply** or **Cancel proposal**. Approval changes only the managed copy in Flicker's project archive. The original on disk stays untouched. Review the result before using it. No tests run automatically.

The preview expires after ten minutes. Approval checks the session, project revision, conversation, model settings and original file content. A stale or failed approval requires a fresh proposal.

**Undo applied edit** restores the original managed file while the project revision and applied file still match. Keep the dialog open to use it. Undo is available for up to ten minutes in the same browser session. Restarting the server, applying another edit or evicting an older entry from the 16-entry undo store can end that opportunity sooner. Keep backups for longer recovery.
