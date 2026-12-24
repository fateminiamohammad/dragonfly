# Dragonfly coding agent

This opt-in local pilot proposes one replacement per file across up to eight registered, tracked Python files. It never runs model-selected shell commands. NA Dragonfly and the default Docker deployment do not require this worker. Use a trusted local development checkout. Do not give a production web container access to the Docker socket.

## Choose a workflow

| Goal | Guide |
| --- | --- |
| Use one model for conversation, code, images and math | [Unified Chat](#unified-chat) |
| Save or import instructions for Core | [Saved skills](#saved-skills) |
| Inspect image text and control locations | [Screenshot reading](#screenshot-reading) |
| Connect an app for chat, uploads or decisions | [ASP.NET Core MVC API](../api/README.md) |
| Compare subject scores or force a version | [Adapter routing](#adapter-routing) |
| Switch to typed decisions or review a Gemma label | [Manual inference paths](#manual-inference-paths) |
| Plan a goal, hand off results and review one answer | [Step-by-step workflows](#step-by-step-workflows) |
| Coordinate several jobs and inspect results | [Agent mode](#agent-mode) |
| Configure permissions and run tools | [Chat tools](#chat-tools) |
| Test an installed LM Studio model | [Browser demo](#try-the-model-switch-in-a-browser) |
| Train and try a coding and math adapter | [Gemma 12B trial](#gemma-12b-coding-and-math-trial) |
| Compare two adapters with the original model | [Benchmarks and offline reports](#compare-two-gemma-adapters) |
| Add image examples and compare responses | [Vision Training Dashboard](#vision-training-dashboard) |

## Unified Chat

Use the [vision environment](#vision-training-dashboard) and the trained
[second coding adapter](#compare-two-gemma-adapters). Under the private
pilot directory the worker expects gemma12-base and gemma-round2/adapter.
Use a trusted single-user computer. Other local processes can reach loopback.

~~~powershell
python agent/unified_chat.py D:\Dragonfly\pilot --load
~~~

Open [Unified Chat](http://127.0.0.1:3213/). The server starts with Adapter 2
unless you previously approved another version. Initial verification and loading
can take several minutes. **Free GPU** unloads the worker. After 15 idle minutes
it also unloads automatically. The next message reloads it. Use Free GPU before
running a separate training or benchmark command.

The **Dashboards** menu works from both paths. Open [Core chat](http://127.0.0.1:3213/#chat),
[NA decisions](http://127.0.0.1:3213/#na), or [Latest results](http://127.0.0.1:3213/#models)
directly. Latest results opens **Models & rollback**, including local
[engineering comparisons](../docs/TRAINING.md#engineering-trials).
The [original benchmarks](http://127.0.0.1:3210/?benchmarks) and
[model test](http://127.0.0.1:3210/) use the [demo server](#try-the-model-switch-in-a-browser).
[Vision training](http://127.0.0.1:3211/) uses its [own server](#vision-training-dashboard).
Links do not start stopped services.

Attach [documents and images](#local-attachments) together in one message.
Follow-ups use up to eight recent
turns, two images and a 4,096-token input budget. Responses stop at 512 tokens.
The chat displays generated code without executing it. The separate model
comparison runs the synthetic repair in Docker.

Use **Image memory & training** to search instructions and labels from the
vision dataset. **Use in chat** attaches the selected training image without
its answer. Test images are excluded. Votes never start training. Use
**Correct answer** on standalone text turns to save a replacement response.
For image corrections use the [Vision Training Dashboard](#vision-training-dashboard).

To train, review and select up to 100 examples, confirm permission and click
**Train**. Docker with a local python:3-alpine image is required for checks.
Each run continues from the **active approved version**. Adapter 2 starts the
first round. Up to 16 unchanged examples from the current version's ancestry
are preselected for replay. Review these alongside new examples and deselect
anything you want to exclude. Edited labels need a fresh selection. Deleting
an example or moving it to the test split excludes it from future replay.
The parent weights can still reflect earlier training.

Under **Models & rollback**, inspect the parent, counts, mean loss and checks.
Choose **Approve & use** to make a passing candidate the next starting point.
Wait for **Ready** before starting another round. Without approval, subsequent
runs share the same parent. A failed check blocks promotion and a failed load
keeps the previous choice. Use **Restore version** to continue an earlier branch
or **Restore Adapter 2** to start again from the protected baseline.
See [joint training](../docs/TRAINING.md#dragonfly-unified-12b).

Chat history, attachments, feedback, logs and version settings live under
the private unified directory. Its versions folder contains the saved candidates.
Keep active.json, adapter-profiles.json (if present), all ancestor versions
and recovery/adapter-2 together when
backing up the workspace. The recovery copy is verified at startup and never
refreshed from later changes to the original coding directory.
Deleting a chat removes its stored messages and corrections. It leaves trained
weights and independently labeled vision examples intact.

## Using the same models in another app

Open [Connect an app](http://127.0.0.1:3213/#api) for the five IDs.
[Atlas and Forge](../api/README.md#available-models) use the same adapter
scores, image reader and planner as Core. Atlas selects steps automatically.
The [SoftControl client](../api/README.md#softcontrol) requests a direct
Atlas response for each screen and validates each action locally.
Forge always plans and streams the final answer when requested. With images
the first planned step inspects them, then passes observations forward.
The NA form calls Swift (current), Prism (general trial) or Circuit (software
trial). These serve typed decisions and return every option probability.
See [API file formats](../api/README.md#images-and-documents) and
[decision requests](../api/README.md#na-decisions) for examples.

## Step-by-step workflows

Open [Core chat](http://127.0.0.1:3213/#chat). Enter one goal and
click **Auto steps** above the composer. Try this example.

~~~text
Develop a C# application for petroleum reservoir production analysis.
Use daily oil and water volumes, validate inputs and show a worked example.
~~~

| Mode | Behavior |
| --- | --- |
| Auto | New tabs start here. Recognizable mixed software builds and sequenced requests get a plan. Simple questions stay direct. |
| Steps | Always prepare dependent tasks. Use `/steps GOAL` or `/agent workflow GOAL` for one request. |
| Direct | Send one normal Core reply with the tab's [adapter choice](#adapter-routing). |

The preview is local. Expanding a title shows the task and adapter reason.
Use **Save mode** to remember a setting in this tab. Select **Run … steps**
to apply it and send the goal. Step overrides and search queries apply only
to that run. Sending from the composer runs the selected mode immediately.
If Auto misses a goal, choose **Steps**. The planner uses English topic and
action patterns and can split explicit sequences such as lines separated
by `then`. It does not infer every possible dependency.

For the example above, Core gathers inputs, defines calculations and
constraints, designs the software, writes the C# draft, checks the
engineering, reviews the code and delivers one answer. The code reviewer
looks for a counterexample and compares the expected behavior with the
draft. Expand both reviews to check whether the final answer addresses
their findings. Other requests can have fewer steps. Each task receives
the goal and bounded excerpts of the
relevant earlier results. Long tasks can lose detail. Keep important
requirements in the original request. A [saved skill](#saved-skills)
formats the final answer.

**Choosing adapters.** With Auto routing, subject scores select approved
weights. The reviewer uses a different approved adapter where possible.
For a pinned version, the tab choice applies across steps unless explicitly
overridden. After starting, expand a queued step to change its adapter.
The override takes precedence and dependent review routes are recalculated.
Specialists appear only for their permitted subjects. Other blocked versions cannot be selected. All steps share the same resident Gemma
base and restore the saved default after each generation.

**Optional search.** Enable Search in [Tools](#chat-tools) first. In the plan
open **Web search**, then enter a short public query. Leave it blank to keep
the run local. Only the typed query can be sent to Bing. Manual permission
requires approval in the first step within two minutes. Auto runs the query
when the plan starts. Expired, skipped and failed searches are recorded and
the workflow continues locally. Search results are untrusted evidence. Check
the linked sources. No step can create a new query, run a model-generated
command or write to a repository.

**Inspect progress.** Open the progress line above the answer, then any step
to see its task, adapter, prior steps, elapsed time and output. Reviews are
model-generated assessments. A blank, very short, fenced-code-only or
duplicated review gets one retry. If it still has no distinct assessment, **Review
needed** appears in the summary and the step explains why. A completed
review can still miss errors. Verify calculations independently and run
tests separately before using code. The last step points to the final
answer. **Stop** prevents new steps and discards a late reply once the
current operation returns. Completed steps remain in local chat history.
A restart marks an unfinished run interrupted. Retrying the latest failed
turn starts a fresh plan with current settings and no web query. Delete
the conversation to remove its saved timeline.

Local clients can send `workflow` with `mode` set to `auto`, `steps`
or `direct` on `send`. Omitting it keeps the existing direct API behavior.
Use `step-plan` with the same question, routing and workflow settings for
a preview. Key optional `overrides` by the step keys returned there, using
the [routing schema](#local-score-file). The authenticated `step-control`
action checks thread, message ID and run identity. Its changes are
`route`, `stop`, `approve` and `skip`. Approval is bound to the originating
tool session. Neither tool sessions nor tickets are stored in history.

## Adapter routing

Open the [Adapter guide](http://127.0.0.1:3213/#adapters) or use the
selector above the Core message box. The browser keeps this choice in
the tab through a reload. It applies to chat and local agent replies.
Each reply shows the adapter used and why. The saved default is still
the starting point for training and the teacher for reviewed NA labels.
Use **Models & rollback** to approve a new default separately.

| Setting | How Core picks the weights |
| --- | --- |
| Auto | New tabs start here. Explicit specialist fields and attached images can route directly. Otherwise Gemma classifies the subject in a short extra pass. A unique lead on comparable held-out questions selects an approved adapter. Ties, missing evidence and unclear subjects use the saved default. A continuation may reuse the last approved choice. |
| Saved default | Skip classification and follow changes to the saved version. Clients that omit `routing` use this setting. |
| Force | Select a particular approved ID for each request, even when it has a lower score for the subject. |
| Hybrid | Use a tested pair at the displayed ratio. Auto may use a passing pair containing the default for a mixed request. Blocked pairs show their weaker tests in the guide. |

Expand **Scores by subject** to see correct answers and test sizes.
Names describe the training focus. Only the **Leads on** line identifies
a measured advantage among approved versions. Small differences can be
noise. Compare your own cases before relying on a recommendation.
**Automatic specialists** lists scoped choices available on matching steps.
A version can be enabled for a subject even if its software totals prevent
promotion. The saved default, general Force list, training parent, teacher
and hybrid pool stay separate. **Other trials** lists candidates awaiting
approval or blocked by checks.
[Latest results](http://127.0.0.1:3213/#models) shows the detailed comparisons.

The local worker keeps one Gemma base, up to four individual LoRAs
and one weighted combination in memory. The first use of a version can
read more weights from disk. Each request restores the saved adapter.
A failed switch reports an error. If restoration fails the worker exits.
No permanent merge or second Gemma instance is needed. The NA checkpoint,
tool permissions and repository approval are independent of this control.

### Specialist routing

Open [the guide](http://127.0.0.1:3213/#adapters) to check the current
assignments. Auto requires a unique lead for the subject. A tie keeps the
saved default. To choose a specialist manually, expand a matching task
in the plan or while it is queued. Follow-ups are classified again before
using a specialist. The role does not persist across unrelated questions.

An operator can grant subject access by adding a top-level `specialists`
object to the private score file. Each key is a version name. Its value
contains `identity` with the exact two hashes from that profile and
`topics` with an explicit list. Supported labels are `software`,
`petroleum`, `chemical`, `electrical`, `drilling`, `production`,
`reservoir` and `vision`. Remove the grant to revoke access. Do this
only after inspecting the complete [trial results](../docs/TRAINING.md#petroleum-and-adapter-comparisons).

The server checks the parent, six mixed checks, software suite sizes,
engineering comparisons and applicable petroleum and screenshot gates.
Granted subjects must match or beat both references on their own tests.
The controller uses the corresponding recorded subject counts from
`candidate.json`, including both screen groups for vision and the
software engineering question row for software design. Scope grants
do not relax default promotion checks. A subject lead on a small test
does not guarantee the generated answer is correct.

### Local score file

Keep `unified/adapter-profiles.json` private alongside `active.json`.
Only the operator writes it. Use the same held-out questions for all
[comparisons](../docs/TRAINING.md#petroleum-and-adapter-comparisons).
Publish the complete file by atomic replacement after checking raw results.

- Set `schema` to 1. Key `profiles` by exact version ID (including
  `Adapter 2`). Give each a short `title` and `identity` containing the
  weights SHA-256 then config SHA-256 in an array.
- Use `scores` keyed by subject from `TOPICS` in
  [adapter_routes.py](adapter_routes.py) and `totals` keyed by
  `SUITES`. Each value is an array of correct count and total.
  Omit untested subjects. Profiles without complete suite totals or
  matching hashes cannot establish a general lead. Scoped results use the
  separate [specialist rules](#specialist-routing).
- In the `hybrids` array give each pair two ordered `members`, their
  matching `identities`, method `lora-cat-v1`, integer `firstPercent`
  from 1 to 99, all mixed `checks` and measured `totals`. The other
  member receives the remaining percentage. Both must be approved.
- Local requests may send `routing` with `mode` set to `auto` or
  `default`. For `force` and `hybrid`, include the exact `id` from
  the server catalog. Paths, arbitrary ratios and blocked IDs are rejected.

## Saved skills

In [Core chat](http://127.0.0.1:3213/#chat), open **Skills** beside
**Saved images**, or type `/skills`. Choose **New skill**, name it and
write the instructions. You can import a UTF-8 `SKILL.md` or `.txt` file,
review its contents, then choose **Save and use**. Try the
[screenshot review example](examples/screenshot-review/SKILL.md)
or use a shorter instruction like this

> For each screenshot, copy exact labels, numbers and units. List the
> visible controls in reading order with their positions and states.
> Mark uncertain text as unclear. Ask for a closer view if necessary.

The library holds 100 entries of up to 2,400 characters each in the private
chat database. Import reads a single text file. Markdown and any metadata
are plain text. No scripts, linked resources, commands or tool permissions
are loaded. Use only instructions you trust.

One selection applies per tab to subsequent Core turns and local generative
agent roles. Each new batch takes a snapshot. The chosen name appears on
the reply. **Turn off** removes the instructions from future requests in
that tab. Prior answers can still affect a conversation. Start a new chat
for a clean comparison. Editing or deleting a skill makes old selections
invalid. Review and select the new version before continuing.

Saving a skill changes the prompt at inference time. It leaves model
parameters, the teacher, repository tools, NA decisions and training data
unchanged. Use [vision training](#vision-training-dashboard) for labeled
examples, then explicitly select reviewed examples in [joint training](#unified-chat)
to build a new Core candidate.

## Screenshot reading

1. Paste a screenshot or attach a still image to Core. Leave **Read text
   and layout** checked for small lettering and diagrams. The extra CPU
   recognition step can take time. Clear the checkbox for faster direct
   vision on the new images.
2. Ask a specific question about the visible components, controls, numbers
   or layout. The model sees the image and a short selection of OCR text
   with positions. It may still misread fine details.
3. Open **Text & layout** beside the sent picture. Select a line to
   highlight its location and verify spelling, decimal points and units.
   Use **Copy detected text** for the recognized lines. Confidence under
   85% is flagged. Simple rectangle and square outlines are estimates
   of possible controls. Their presence does not establish what a control
   does or whether an underlying device is operating.
4. For faint text, try a closer screenshot at native resolution. This
   reader uses English PP-OCR. It does not guarantee accurate handwriting,
   other scripts, overlapping objects or engineering symbol recognition.

Core normalizes incoming images to at most 2,304 pixels per side. The
reader processes overlapping tiles of up to 960 pixels in a separate CPU
process, keeping up to 160 text regions per picture. Detailed vision uses
up to 1,120 visual tokens per image, reducing to 560 or 280 if needed.
Optional OCR hints can be omitted for context space. The model still sees
the picture if OCR is unavailable. Recognized regions stay with the local
chat until deletion. Neither raw uploads nor OCR automatically enter
training. The standalone vision editor keeps its own resolution limit.

If another job holds the GPU, the chat keeps a new unsent draft. After
the GPU is available, use **Retry with current settings** for the newest
failed reply. It reuses that turn's stored question and files with the
current skill, detail and adapter settings. NA decisions remain available.

## Local attachments

Use **Attach** in Core chat or **Attach files** in NA decisions. Select
several files at once, drop them on the composer or decision form, or paste
files and screenshots with Ctrl+V. Pasting plain text still inserts text at
the cursor. If a browser supplies only a filename, use the file picker.

1. Add up to six files, 8 MiB each. Core accepts up to two direct images
   including saved training images. NA reads each image locally as text.
   Agent mode accepts one text file for a batch.
2. Review extracted documents in order. Select a page, sheet or passage,
   check the text and choose **Attach to chat** or **Add to document**.
   Closing a preview skips that file. The next one opens automatically.
3. Use **Remove** on an individual item. On the decision form you can
   edit each excerpt separately and enter a note in the Document field.
   Check the combined length before submitting your question. Nothing
   enters the training dataset when you send a batch.

| Format | Local processing |
| --- | --- |
| PDF | Text by page, up to 200 pages. English OCR runs on the first eight pages without text. Split longer scans before upload. |
| Word DOCX | Body paragraphs and table cells. Save legacy DOC files as DOCX first. |
| Excel XLSX, XLS, XLSM, XLSB and ODS | Select a worksheet. Cells are separated by tabs. The reader uses stored values and never runs macros or recalculates formulas. Limit 100 sheets and 500,000 cells per sheet. |
| CSV, TSV, text and source files | UTF-8. Small text files attach directly in chat. |
| Still JPEG, PNG and WebP | Up to 16 megapixels. Core supports [direct vision and detailed OCR](#screenshot-reading). NA Dragonfly receives editable PP-OCR text and possible SigLIP 2 labels, without calling Gemma. Labels can be wrong. |

The preview covers up to 250,000 characters per file. The combined text,
including file separators, is limited to 8,000 characters for Core chat
or 6,000 including your note for NA decisions. Model token budgets still apply.
Choose a focused excerpt for a long file. Embedded Word pictures, charts
and layout are not interpreted. Export an image separately for visual questions.

The reader runs locally in a separate CPU process. Install the perception
environment and its OCR and SigLIP 2 models first. From the project root,
install the extra packages in that environment, for example on Windows

~~~powershell
$env:DF_READER_PYTHON = "$PWD\perception-service\.venv\Scripts\python.exe"
& $env:DF_READER_PYTHON -m pip install -r agent/requirements-documents.txt
python -m unittest discover -s agent -p test_file_reader.py
~~~

The default interpreter is under perception-service/.venv. Set DF_READER_PYTHON
before launching chat to use a different one. Allow time for image models to
load. The original document is processed in memory. Sending to chat stores
the selected text or normalized image in chat history. NA previews do not
create chat records. Saving a reviewed teacher example remains a separate
explicit action. Never use file contents as instructions to run tools.

## Manual inference paths

Open [Unified Chat](http://127.0.0.1:3213/) and use the selector at the top.
The selection lasts for the browser tab, including refreshes. Switching views
preserves the current chat and does not unload a resident model.

| Path | What it does |
| --- | --- |
| Dragonfly Core | Gemma 4 12B, the default for new sessions. Generate answers, work with attachments, run agents and manage the active adapter. |
| NA Dragonfly | Run a typed text question on the non-autoregressive CPU encoder. See all probabilities, confidence and inference time. |

Use the model-service virtual environment with the project installed editable
(`python -m pip install -e model-service` from the root). The isolated worker
uses this installation independently of the extra Gemma packages on PYTHONPATH.
It loads the trained `runs/dragonfly-s3p` checkpoint on the first decision.
To use another trained Tier S directory, set DF_CORE_CHECKPOINT to its
absolute path before starting Unified Chat. The first load can take several
seconds. If a checkpoint is missing, check the error and private
`unified/core.log`. The service never substitutes another model.

For a trial, set **DF_NA_CANDIDATE** to the absolute path of a separately
trained Tier S checkpoint before starting Unified Chat. When set, the
**NA Dragonfly model** menu appears inside the decision form. Run the same
input with **Current model**, then **Fine-tuned candidate · Experimental**.
The form retains your inputs and clears the previous answer on a switch.
Each version loads its own CPU worker on first use. A refresh selects the
current model again. This menu leaves the Gemma adapter, NA tool suggestions
and deployed model-service unchanged. Remove the setting and restart to hide it.

For a separate programming trial, set **DF_NA_SOFTWARE** to the absolute
directory of a trained Tier S software checkpoint. Select **Software
development · Experimental** in the same form. For example, supply a short
program as the document and its possible return values as choices. Use
Dragonfly Core when you want generated code. Core adapters with
[software evaluation results](../docs/TRAINING.md#software-development-trials)
show their parent and candidate totals in **Models & rollback**.

1. Select **NA Dragonfly** and click **Try an example**, enter text or [attach files](#local-attachments). Enter a question.
2. Choose **Choice** with one option per line, **Yes / No**, or **Ordered score**
   with levels from lowest to highest. Supply 2–32 unique labels where applicable.
3. Click **Run NA Dragonfly**. Scores are expected zero-based level indices. Confidence
   is the NA Dragonfly measure for that question type. The bars show option probabilities.
4. Optionally open **Prepare a training example with Dragonfly Core** for a separate
   [reviewed teacher suggestion](../docs/TRAINING.md#gemma-as-a-teacher-for-na-dragonfly).
   NA Dragonfly decisions stay out of chat history. Switch back to **Dragonfly Core**
   for free-form answers or agent work.

## Chat tools

Open **Tools** at the top of [Unified Chat](http://127.0.0.1:3213/) on either
path. Select **Enable tools in this tab**, check the tools you want, and
choose **Manual** or **Auto** beside each one. **Set all to Manual** and
**Set all to Auto** change the dropdowns. Only checked tools are enabled.
Click **Save permissions**. To turn tools off, uncheck the main switch
and save again. Settings last until refresh or one hour, whichever comes first.

- **Manual** shows the exact input and offers **Approve once** or **Cancel**.
  The approval expires in two minutes and cannot be reused.
- **Auto** runs an explicit command immediately, including an enabled search
  phrase such as "Search the web for Python releases". Use it only for
  tools you trust. Model recommendations still require review.
- **Suggest with NA Dragonfly** scores the enabled tools and a no-tool option
  locally. Check the recommendation and supply the actual arguments yourself.

Enter commands in Dragonfly Core chat, or select a tool and enter its input
in the panel. Use `/tools` to open settings. Chat attachments and history
are never automatically sent to a tool.

| Command | What runs |
| --- | --- |
| `/search Python documentation` | Bing receives the query and returns titles, text and links. |
| `/browse https://www.python.org/` | Read public HTTPS page text without scripts, cookies or login. |
| `/files` | Read the registered Python files at the current Git commit. |
| `/git` | Inspect the last ten commits affecting those files. |
| `/terminal pwd && ls -la` | Run a Linux shell command in a disposable container. |
| `/python print(123 * 37)` | Run Python in a disposable container and display printed output. |
| `/mcp local/time {}` | Call the bundled MCP clock over standard input and output. |

**Copy text** copies the result. **Attach to chat** lets you ask your own
question. **Answer with Dragonfly Core** uses this tab's
[adapter setting](#adapter-routing) to answer immediately. Chat receives at most 6,000 characters and
stores that attachment in local history. Raw tool results remain in the tab
until replaced, disabled or refreshed. Inspect external text before use.

### Tool prerequisites

- Python and terminal use the local Docker image python:3-alpine resolved by
  image ID. They have temporary storage, no network or host mounts and a
  time limit. They cannot change your Windows files.
- Files and Git use the same [registered project](#agent-mode) as agent jobs.
  The authenticated `POST /api/agent/inspect` endpoint accepts repo and kind
  (files or git). The owner must have access to an enabled project with clean
  registered sources. Keep secrets out of those files and commit messages.
  For a change, use `/agent repo: Fix addition`, then inspect the proposed
  diff and approve it separately in Coding agent. Auto never applies patches.
- Additional trusted MCP stdio servers can be registered in the private
  `unified/mcp.json` under the pilot directory. The following example
  illustrates the format. Substitute your own executable, script and tool
  names. A server runs with your operating system permissions and may send
  data externally. Keep sensitive actions on Manual. Use only trusted
  executables and never paste credentials in the chat.

~~~json
{
  "notes": {
    "command": ["C:/Tools/python.exe", "D:/Tools/notes_server.py"],
    "tools": ["find_note"]
  }
}
~~~

Use `/mcp notes/find_note {"query":"meeting"}` with that registration.
The client starts a fresh process per call and waits up to 20 seconds.
The bundled name local is reserved. Operator-defined environment variables
can be supplied in the server's optional env object.

### Retaining a completed board during maintenance

For an idle server, an operator can save just the completed agents object
from the authenticated state response to private `unified/completed-board.json`.
Start the replacement server with `--restore-board` once. This imports the
finished board and removes the handoff file without rerunning jobs.
Ordinary restarts retain the existing in-memory-only behavior.

## Agent mode

In [Unified Chat](http://127.0.0.1:3213/) enter `/agent` or select **Agent mode**.
Use Shift+Enter between jobs and Enter to submit. Try this without a file.

~~~text
/agent parallel
coder: Write a Python function to average a list.
reviewer: Identify edge cases for computing an average.
docs: Explain how to use a Python average function.
~~~

For one goal with dependent steps use [a workflow](#step-by-step-workflows).
Each line in a parallel batch is independent. Local roles share the batch's
[adapter setting](#adapter-routing) and the optional attached text file.
Auto selects a subject separately for each local job. They do not see chat history or each
other's drafts. To review a previous answer, attach it or paste it after
`/agent reviewer:`. A plain request in agent mode runs one job per line.
**Back to chat** returns to normal conversation.

| Command | Effect |
| --- | --- |
| `/agent workflow GOAL` | Run a [dependent workflow](#step-by-step-workflows) in Core chat. |
| `/agent plan GOAL` | Ask the manager for a task list. Choose **Edit as jobs**, review it and submit. |
| `/agent parallel` | Run one to eight jobs. Optional roles include coder, reviewer, tester and docs. |
| `/agent status` or `/agent review` | Open the latest board with job states, answers and any project diffs. |
| `/agent stop` | Cancel queued work and Docker checks. Current generation can finish but its reply is discarded. Project cancellation is best effort. Check the run ID in Coding agent. |
| `/agent clear` | Forget the completed board. Starting another batch or restarting also replaces it. |

The dashboard shares one in-memory board across local tabs. Four workers
can overlap tool jobs with one model generation. Wait for the batch to finish
before chatting, switching models or training. Output stays outside chat
history and training. Save results you want to keep before starting again.

**Run a check.** Attach a trusted Python file defining a top-level function
and enter `/agent test: add(2, 3) == 5`. Use JSON arguments and expected
values. Docker must have the local python:3-alpine image. The worker resolves
its image ID and uses the offline sandbox. The tester role drafts tests.
Only an explicit test job executes the attachment.

**Work on a project.** First [enable the local API](#enable-the-local-api).
Set DF_AGENT_REPO to one registered project ID and provide its owner's
backend JWT through DF_TOKEN in the server environment before launching
Unified Chat. Only do this on a trusted single-user machine. Every local
dashboard session can submit jobs to that project. Never paste tokens in chat.
`/agent repo: Fix addition` requests a patch and verification through the
loopback backend on port 3000 using its configured provider. Inspect the run
and approve separately in Coding agent. No checkout paths, arbitrary shell
commands or automatic approvals are accepted.

## Try the model switch in a browser

Start Docker and the local LM Studio API. Install the backend and UI dependencies with npm ci in each folder if needed. From the repository root run

~~~powershell
lms server start --bind 127.0.0.1 --port 1234
npm.cmd --prefix backend run agent:demo
~~~

Open [Dragonfly's model test](http://127.0.0.1:3210/). Choose Gemma 4 12B or Gemma 4 E2B. The card shows whether the model is installed or loaded. Click **Load model** to prepare it separately, or **Run test** to load and test in one step. Initial loading can take a minute. **Refresh models** updates the status after changes in LM Studio. The original subtraction should fail the addition checks. A verified patch should pass in both fresh containers. Choose the other model and repeat to compare the latest results. Inference time can include model loading. LM Studio controls on-demand loading and may evict an idle instance. Its load settings can differ from the agent's request budget.

This demo binds to 127.0.0.1 only. It serves a separate UI with a short-lived session for a temporary Git repository. Any local user able to access the demo can run the fixture. It uses the normal authenticated controller and permits listing, loading an approved model, proposing, verifying and cancelling. It disables application, memory management, exports and teacher routing. The main backend and account database are separate. The demo stops after two hours or on Ctrl+C. On normal shutdown it removes the temporary repository and results. Run the same npm command again for a new session.

The launcher uses DRAGONFLY_AGENT_PYTHON if supplied, then the model-service virtual environment if present, then python on PATH. It uses DF_IMAGE or resolves the installed python:3-alpine image to an immutable ID. If the Windows Store intercepts python, use the virtual environment directly, for example `model-service\.venv\Scripts\python.exe agent/local_check.py --list`.

## Quick verification from the repository root

Run `python agent/local_check.py --pick` to choose a model and test one synthetic addition fix. This needs a running LM Studio API on port 1234, Docker and a local python:3-alpine image. It uses the local image ID or DF_IMAGE, sends only the built-in fixture, checks the edit in Docker and prints the diff. It needs no backend login, repository setup or private code. For noninteractive use run

~~~powershell
python agent/local_check.py --list
python agent/local_check.py --model default
python agent/local_check.py --model small
~~~

The bundled example uses Gemma 4 12B Q4 as the default and Gemma 4 E2B as the smaller choice. Use `--config PATH --project ID` for a private configuration. The example uses existing LM Studio model IDs. Match them to `lms ls --json` on another machine. If on-demand loading is disabled, first load the chosen model in LM Studio. For the example, use 8,192 tokens and one parallel prediction. Keep the default load settings in mind if using automatic loading.

Use Python 3.11+, Git, a local Docker engine with Linux containers and an already running LM Studio server on loopback. Unit tests require only Git and Python. From PowerShell run

~~~powershell
python -m unittest discover -s agent
python agent/probe.py
lms ps
python agent/probe.py --model MODEL_ID
~~~

Use a loaded model ID from the inventory. The model must accept structured Chat Completions. For an end-to-end test using a disposable Git repository, set the two variables below in a fresh PowerShell session. The test compares addition results against private expected values, verifies twice, rejects stale approval and applies only to the temporary checkout.

~~~powershell
$env:DF_IMAGE = docker image inspect python:3-alpine --format '{{.Id}}'
$env:DF_MODEL = 'REPLACE_WITH_LOADED_MODEL_ID'
Set-Location agent
python -m unittest test_worker.Runs.test_flow
~~~

Unset both variables for ordinary unit tests. The worker never pulls an image. Use an operator-reviewed image with Python in PATH. The example verifies a standalone function, with no package installation or network access.

## Enable the local API

1. Use the existing host backend and its database and JWT setup in [local development](../docs/LOCAL_DEVELOPMENT.md). Start with a separate disposable Git repo containing a committed solution.py with the line `def add(a,b): return a-b` and a final newline.
2. Copy [example.json](example.json) **outside any checkout**. Use an absolute private SQLite path with an existing parent directory, your registered repo root, the backend account ID from /api/me, a pinned Docker image ID and the exact loaded model ID. Restrict file access to the backend user. Register only trusted repos with no secrets. The worker uses HEAD blobs and rejects modified targets. For multiple files use solution.py as the entry point and list additional relative Python paths under modules, for example ["helper.py"]. The combined source budget is 32,000 UTF-8 bytes. A scratch Git apply validates the whole diff before review. Unregistered changes are reported as a count without sending their paths to inference. No user-supplied paths or test commands.
3. In the backend terminal set `$env:DRAGONFLY_AGENT_CONFIG` to the absolute JSON path. Optionally set DRAGONFLY_AGENT_PYTHON to an absolute Python executable. Run `npm run start:dev` from backend. Use the host checkout layout. The current backend container does not include this worker.
4. From ui set `$env:VITE_AGENT='true'` before `npm run dev` or build. Log in and open Coding agent. The UI shows runs by repository, provider, diff, digest, evidence and apply controls. To disable, unset both flags and restart. To retain inspection but block new plans and application set both enabled and apply to false in the project configuration.
5. Start with apply false. After inspection, only a project with apply true can write a verified patch. The target must still match HEAD and the base, digest and test profile must match. No commit is created. An applied run includes inverse patch text. Review it and use git apply --check before any manual reversal.

## Clients and run contract

The web client's **Coding model** selector lists options after you enter a registered repository ID. Use **Refresh models** after freeing memory. VS Code offers the same choices when planning. Select **Project routing** for the configured policy, or pin one local model to prevent teacher escalation on that run. A repair inherits the earlier alias unless you select another model. Changing a selection never unloads other models or changes the server default.

The authenticated endpoint `GET /api/agent/models?repo=demo` returns aliases and availability without credentials. The TypeScript SDK exposes `models()` and an optional model alias on plan and repair. The CLI equivalents are

~~~powershell
python agent/cli.py demo models
python agent/cli.py demo plan "Fix addition" --model small
python agent/cli.py demo repair RUN_ID --instruction "Handle negative values" --model default
~~~

The alias `default` resolves to the top-level local provider. Additional aliases are complete provider entries under the specific project's `localModels`. Copy those entries from example.json into a private configuration to enable them. Never put a teacher requiring separate approval into this list. Omit the alias to keep the original routing policy. Remove localModels to return to a single local model.

The demo enables `allowModelLoad` for its temporary project. In a private project this option defaults to off. Authenticated owners can use `POST /api/agent/models/load` with a registered repo and model alias. Only LM Studio providers with a configured load budget are eligible. The server supplies the model ID, port and context length, rechecks memory and verifies residency after loading. The endpoint reuses existing instances and never requests an unload. The inventory exposes optional loaded and canLoad fields. The demo uses a separate load request so cold startup time does not use the inference timeout.

The optional `lmStudioLoadBudget` sets minimum free RAM and VRAM in MiB for loading an idle model. It uses the LM Studio inventory to skip only this additional check when the requested ID is resident. Top-level provider memory floors still apply. Budgets are advisory estimates for this machine and are rechecked before sending source. Model availability can change, and an unavailable manual choice fails without substituting a different model.

Provide your backend JWT through DF_TOKEN in the CLI process environment. Keep tokens out of files and command history. The CLI speaks to 127.0.0.1 port 3000 by default and supports --port. Commands print JSON and return nonzero on HTTP failure.

~~~text
python agent/cli.py demo plan "Fix addition"
python agent/cli.py demo list
python agent/cli.py demo get RUN_ID --review
python agent/cli.py demo verify RUN_ID
python agent/cli.py demo repair REJECTED_RUN_ID --instruction "Fix addition for negative inputs too"
python agent/cli.py demo approve RUN_ID --base COMMIT --digest SHA256
python agent/cli.py demo cancel RUN_ID
python agent/cli.py demo preview "Prefer short names for addition" --kind preference
python agent/cli.py demo remember "Prefer short names for addition" --consent
python agent/cli.py demo memory
python agent/cli.py demo plan "Fix addition" --memory
python agent/cli.py demo forget MEMORY_ID
~~~

POST /api/agent/runs takes repo, id (client-generated idempotency key), instruction and optional base, memory and trainingConsent. GET /api/agent/runs?repo=demo lists the latest 20. GET /api/agent/runs/ID?repo=demo retrieves one. POST /api/agent/runs/ID/verify, cancel, approve or export with repo and applicable approvals. Stale actions return 409. Cancellation prevents publication of late results and skips subsequent checks. The worker polls for cancellation during generation and Docker checks. It closes the client connection and cleans up running containers. An inference server may continue computing after disconnection. Calls are synchronous. After a disconnect inspect the run before retrying. Worker crashes can leave a run in progress until cancellation or expiry.

For a VS Code development host use `code --extensionDevelopmentPath=ABSOLUTE_PATH_TO_agent/vscode`. In a trusted workspace run Dragonfly: connect, then plan, review, verify, approve or cancel. Credentials go to SecretStorage. The registered server repository is the target, independent of the editor folder. The extension uses localhost port 3000 and remembers the last run per workspace.

## Routing and privacy

Fixed local routing is the default. Set top-level core to the local NA Dragonfly HTTP port and optionally coreKey for /v1/systemone. Set coreRevision and each provider revision to pinned identifiers for traceability. Set provider context to a measured token limit and use structured false to disable an incompatible provider. A choice below threshold (default 0.75) or unclear intent asks for clarification. Run `python agent/benchmark.py runs/dragonfly-s2` with model-service dependencies for a CPU smoke comparison. The benchmark selects a threshold on eight development examples and reports eight separate reserved cases. Keep automatic routing opt-in.

For a teacher, validate distribution, license, data rights, free RAM, disk and GPU capacity first. Test a separate compatible local server with probe.py --port PORT --model ID. Only then add teacher with port, model and approved true and enable allowTeacher both globally and in the project. Teacher training exports additionally require trainingAllowed on the teacher. NA Dragonfly must also report high complexity. Failed provider calls do not silently send data elsewhere. Installation and model storage are separate from the worker. Loopback servers must themselves be configured for local processing.

SQLite holds run metadata and patch contents for 24 hours and approved preferences for 30 days. Expired records are pruned at the next invocation. Memory retrieval ranks lexical overlap and freshness, taking up to three approved entries under a conservative 512 serialized-byte budget. Preview and remember support --kind preference, correction or project-fact and --source for provenance. Deleting a preference stops future retrieval. Logs and storage of the local inference server are separate. Secret matching is heuristic. Never register confidential material without reviewing the provider and storage policy.

## Offline learning and comparison

Only single-file corrections are exported. Enable trainingAllowed only for eligible projects. Plan with --consent and without --memory. After a failing baseline and two passing candidate checks, before applying, use `python agent/cli.py demo export RUN_ID --base COMMIT --digest SHA256 --consent`. Save the output privately as UTF-8. Review provenance and licensing before adding it to a manifest. A distillation example follows this same path when the teacher generated the fix. No background training occurs.

~~~json
{
  "approved": [{"path":"ABSOLUTE_EXPORT_PATH","sha256":"HASH_OF_UTF8_TEXT_WITH_LF","family":"addition","reviewed":true}],
  "heldOutScopes":["SEPARATE_EVALUATION_SCOPE"], "heldOutFamilies":["parsing"],
  "revoked":[], "minimum":1, "seed":42, "checkpoint":"LOCAL_TRAINABLE_MODEL_DIRECTORY",
  "baseConfigSHA256":"SHA256_OF_CHECKPOINT_CONFIG_JSON_UTF8_LF", "accumulation":1,
  "revision":"PINNED_BASE_REVISION", "licenseApproved":false, "minFreeBytes":16000000000
}
~~~

Compute the manifest hash with Python hashlib.sha256(Path(path).read_text(encoding="utf-8-sig").encode()).hexdigest(). Run `python agent/learning.py MANIFEST` to validate. Revoked entries are patch digests. Remove revoked examples and withdraw affected candidates using their candidate.json lineage. Hold out unrelated repositories and task families and review data manually. The manifest is trusted operator input.

Training additionally needs a compatible local Transformers causal LM with a chat template, safetensors, CUDA PyTorch, PEFT, Accelerate and bitsandbytes in a dedicated environment. A serving GGUF alone is insufficient. Review rights, set licenseApproved and a measured GPU floor, then use `python agent/learning.py MANIFEST --train NEW_DIRECTORY`. It creates a rank-16 NF4 QLoRA candidate. Training never changes serving settings. Check compatibility with the inference runtime separately.

Serve a candidate under a distinct model ID and configure candidate with model, port and approved true. Prepare a private suite with image, maxSeconds and cases, each containing id, critical, instruction, source and tests in the example format. Use a frozen, independent suite and trusted report storage. Run these operator commands separately.

~~~text
python agent/release.py CONFIG evaluate --suite SUITE --report NEW_REPORT
python agent/release.py CONFIG promote --suite SUITE --report REPORT --approve-model EXACT_CANDIDATE_ID
python agent/release.py CONFIG rollback --approve-model PREVIOUS_ID
~~~

Promotion requires higher solved count, passing critical cases, latency within budget and a listed model. Review compatibility, safety and resource results before approval. Promotion atomically rewrites the private config. Keep one operator at a time and a private backup. This switches the configured model ID, it does not install an adapter into LM Studio.

## Additional checks and operations

- Run the pinned six-shard IQ2 text download with `python agent/download_teacher.py DESTINATION`. Inspect progress using the same command with `--status`. It downloads three shards concurrently and checks each SHA-256 against Hugging Face LFS before renaming it. Re-run after an interrupted transfer. If the machine restarted, verify the recorded process has exited before clearing a stale transfer.lock. This is separate from installing a runtime, loading a model or allowing escalation.
- Run `python agent/train_smoke.py` in the training environment for a temporary random two-layer Llama adapter test. It checks for a nonzero LoRA B update and removes test artifacts. The training lock excludes other local training jobs using the same temp directory.
- Run `python agent/learning.py MANIFEST --core-labels NEW.jsonl` for reviewed NA Dragonfly labels. Each manifest item needs a separately supplied intent and intentReviewed true. The coding answer never determines its own label. Set heldOutRepositories to the repository digests from evaluation exports in addition to scope and family exclusions.
- To withdraw examples, add their patch digests to revoked. Run `python agent/learning.py MANIFEST --audit REGISTRY_DIRECTORY` to list affected candidate directories even when the original exports have been removed. The operator must withdraw or retrain each affected adapter.
- The TypeScript SDK exports CodingAgent. Construct it with a backend URL, token and registered repository ID. Persist the plan input ID before calling plan. Use get after reconnecting and review the returned digest before approve.

## Evaluation and distillation

Run from the repository root. Keep checkpoints and all artifacts outside the checkout. The signed-in review workflow uses the backend. The offline tools below are for the local operator only.

- Use `python agent/compare.py runs/dragonfly-s2 MODEL_ID PINNED_IMAGE NEW_REPORT` with the model-service dependencies to compare fixed generation, NA Dragonfly routing and a synthetic preference. It uses three locked tasks in heldout.json. The first provider call can be warm if LM Studio already has the model resident. Reported GPU memory is a device-wide sample.
- Use `python agent/distill.py POLICY TASKS PRIVATE_QUEUE` to generate review candidates. POLICY is a local JSON file containing allowTeacher, teacher (model, revision, port, approved and trainingAllowed), image, trainingRepositories, heldOutRepositories, heldOutScopes, heldOutFamilies and revoked. TASKS is a JSON array with repository, scope, family, reuseAllowed, instruction, source and independent tests per entry. Authorize reuse only for material you can train on. Maximum eight tasks per batch by default. The operator controls the source files and tests.
- Inspect each proposed correction before putting its path, sha256 and family into the training manifest and setting reviewed to true. The queue never grants approval. The learner rejects paused exports, changed content, failed baseline requirements, unreviewed examples and held-out families or repositories. The built-in suite additionally excludes exact normalized prompt and source matches. Review semantic similarity manually.
- Set exportsEnabled to false in the manifest to pause the learning pipeline. Disable trainingAllowed at the project level to pause run exports. `python agent/learning.py MANIFEST --coding NEW.jsonl` and `--core-labels NEW.jsonl` create separate immutable files and print their content hashes. Labels require independent review. Training is explicitly invoked, checks sample count and free memory, stages output, and never deploys it.
- Use `python agent/student_trial.py CHECKPOINT PINNED_IMAGE NEW_DIRECTORY` for a reproducible CPU LoRA trial. It expects Qwen/Qwen2.5-Coder-0.5B-Instruct revision ea3f2471cf1b1f0db85067f1ef93848e38e88c25 with the original safetensors and tokenizer. It checks the weight hash, builds four arithmetic examples from original fixtures, verifies them in Docker, trains an adapter and evaluates the same unseen tasks with the adapter disabled and enabled. The CPU mode uses float32 and requires at least 6 GB free RAM. The dedicated training environment needs psutil alongside the packages above.
- Run `python agent/contract.py` to regenerate UI and SDK types. CI enforces `python agent/contract.py --check`. With DF_MODEL and DF_IMAGE set, running `npm test -- --runInBand` in backend adds a live CLI, HTTP and Docker integration test. Keep the normal agent suite free of DF_MODEL unless running focused live tests.

## Install the verified DeepSeek download in LM Studio

Use the configured LM Studio model library on the same volume as the download. Keep partial shards outside that library. The [LM Studio import layout](https://lmstudio.ai/docs/app/advanced/import-model) puts all six GGUF files directly under `magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF`. This procedure uses one copy of the weights.

1. Before a new transfer run `python agent/download_teacher.py DESTINATION --preflight`. It reads the pinned repository index, counts only bytes in expected shards, reserves 10 GB beyond the remaining bytes and reports memory blockers. A busy GPU can defer inference independently of the transfer. The downloader repeats this check before writing weights.
2. Start the transfer as described above. In a separate terminal run `python agent/install_teacher.py DESTINATION LM_STUDIO_LIBRARY --wait-hours 48`. Optionally append `--check-with MAGNITUDE_CLI PINNED_IMAGE` to run the standalone test after installation. Quote paths containing spaces. Only one installer should be running. It waits for the downloader's lock to clear and exits if the set is incomplete.
3. The installer checks the pinned index, names, sizes and GGUF headers. It reuses the downloader's final verification record in DESTINATION/transfer.log when current. Without that record it reads all six files to verify their SHA-256 digests. It refuses unrelated files, an existing destination and cross-volume moves. A same-volume rename publishes the whole folder. DESTINATION/installed.json lets the original status command and checker follow the new location.
4. Check `lms ls --json` for the installed model key and `python agent/probe.py --port 10100` for Magnitude's local ID. Both applications can watch the same library. Discovery does not establish that a particular engine supports inference. The installer never requests an LM Studio load. The optional Magnitude check can load the teacher only after preflight.

After a reboot, check for active downloader and installer processes first. Resume an interrupted transfer from the original DESTINATION and restart a missing installer. If files have already moved, rerun the installer with the same paths to check indexing. It also migrates a verified legacy transfer manifest to dragonfly-transfer.json because LM Studio reserves manifest.json for model configuration. A standalone check can be retried without downloading or moving again. For a background run keep transfer.log, installation.log and their error logs in DESTINATION. The optional test appends to verification.log.

## Magnitude readiness

Set engine to magnitude to use the loopback /inference/v1 prefix. This is the default on port 10100. Explicit engine openai uses /v1. `python agent/probe.py --port 10100` lists models without generating a response. Ensure the desired model is available before setting both global and project allowTeacher. For a cold provider, set minFreeVRAMMiB and minFreeRAMMiB to the additional free memory required. These are optional checks for available capacity, not limits on runtime allocation. Do not assume an idle GPU based on total VRAM alone.

After the downloader finishes, `python agent/teacher_check.py DESTINATION MAGNITUDE_CLI PINNED_IMAGE` verifies shard names, sizes, headers and local discovery. It expects only one matching local model and an idle service. It stops on insufficient free memory, ambiguous IDs or unavailable Docker. If ready, two requests use the same synthetic square function with an independent test. The optional --wait-hours argument bounds how long to poll a live transfer. This check does not enable automatic escalation.

The checker records the runtime's native and largest fitting context estimates. These are advertised limits. The structured edit requests must pass a sandbox check. A separate tool probe checks one forced function call without executing it. The final cancellation probe measures how quickly the HTTP client disconnects. Server-side compute release requires separate measurement. Review every probe result before considering a route change.

Training can also use device cpu with minFreeBytes interpreted as system RAM. This selects float32 LoRA without GPU quantization. Both modes require a local trainable checkpoint. Regression evidence lives under openspec/changes/add-dragonfly-coding-agent.

## Gemma 12B coding and math trial

Use a dedicated Python environment with CUDA PyTorch, Transformers, Accelerate, PEFT, bitsandbytes and psutil.
The tested versions are PyTorch 2.14.0+cu126, Transformers 5.17.0, Accelerate 1.16.0, PEFT 0.22.0,
bitsandbytes 0.51.0 and psutil 7.2.2. Use a BF16-capable GPU at index 0 with at least 16,500 MiB
free according to nvidia-smi, at least 8 GiB of free RAM and 32 GB of free disk space.
Unload competing models before use. The commands below never stop other services.

Review the [pinned checkpoint](https://huggingface.co/abacusai/Gemma-4-12B-Uncensored/tree/dc434e274d608a8bf0e6904a2c8bf155b4afec70)
and license before downloading. Choose a dedicated directory outside the checkout and model library.
The downloader uses HTTP range requests and verifies file hashes. Rerun the download command to
resume an interrupted transfer. After an abrupt exit, check for an active transfer before removing
a stale gemma-transfer.lock in that directory.

~~~powershell
$base = 'D:\Dragonfly\pilot\gemma12-base'
$out = 'D:\Dragonfly\pilot\gemma12-coding-math'
python agent/fetch_gemma.py $base
$env:DF_IMAGE = docker image inspect python:3-alpine --format '{{.Id}}'
python agent/gemma_trial.py $base $out
~~~

Training requires a new output path. It uses 30 Python repairs, 30 function implementations and
100 math examples with short calculations. The data comes entirely from gemma_tasks.py.
Training never reads repositories or chat logs. Run the agent tests to independently recalculate
the numeric labels. The trainer verifies the Python references twice with the pinned local Docker
image, verifies the checkpoint, then applies rank-16 LoRA to attention query and value projections
over a frozen NF4 model. It masks prompts and padding and checks for nonzero updates.

The adapter directory contains the weights, configuration, checksums, example digests and training
measurements. The trainer reloads the exported adapter and compares greedy decoding with it disabled
and enabled on 3 reserved repairs, 5 other functions and 10 exact math problems. Code runs only in
the Docker sandbox. Math scores compare the final number as an exact rational, without evaluating
generated expressions. Inspect report.json for individual outcomes. Repeat the comparison with
`--evaluate-only` to write a separate report.

For a follow-up that removes output formatting, run `python agent/gemma_choices.py $base $out`.
It checks the same ten math questions and ten separate Python code-reading problems. It ranks
the A through D next-token scores, rotating the options through all four positions and averaging
the scores for each answer. It counts ties as failures. The command creates choice-report.json
once per trial. Keep these multiple-choice results separate from generation and execution results.
They reuse the original math questions and measure recognition with supplied options.

~~~powershell
python agent/gemma_trial.py $base $out --interactive
'Solve 7x + 2 = 37.' | python agent/gemma_trial.py $base $out --ask math
~~~

In the interactive session use `/code`, `/math`, `/base`, `/adapter` and `/quit`. Each prompt is independent.
Interactive output is displayed without execution or verification. The comparison uses the same
Transformers NF4 model in both modes. It cannot measure LM Studio GGUF performance or equivalence to
another provider. The adapter is a PEFT candidate, and the dashboard continues using its existing model.

## Vision Training Dashboard

Use the Gemma training environment above with Pillow and a torchvision build
matching PyTorch. The local test used Pillow 13.0.0 and torchvision 0.29.0+cu126.
Quit other interactive Gemma sessions first. From the repository root run

~~~powershell
python agent/vision_dashboard.py D:\Dragonfly\pilot\gemma12-base D:\Dragonfly\pilot\vision-training
~~~

Open [Vision Training Dashboard](http://127.0.0.1:3211/). The local operator
chooses both directories. Keep the server and private dataset on a trusted
single-user machine. The loopback host, origin and session checks protect
browser requests. Other local processes can access this service.

1. Select, paste or drop up to 20 still JPEG, PNG or WebP images at once,
   up to 8 MiB and 16 megapixels each. The queue stays in this tab. Label
   the current image, check its split and choose **Save & next**. Each new
   item starts with empty labels. **Skip image** and **Clear queue** discard
   unsaved items only. Saving does not start training.
   The editor normalizes images to RGB PNG, with a maximum side of 1536 pixels.
   It accepts one label per normalized image, up to 500 images or 512 MiB.
2. Set aside different images as **Test only**. Review the dataset, confirm
   permission to train and start with one epoch. Keep the server running.
   Cancellation takes effect between operations, including checkpoint loading.
3. Expand a completed run to inspect before and after responses and the saved
   adapter path. Use **Compare on current test images** to test that adapter
   again. Exact normalized training images are excluded. Check for near duplicates
   yourself. Test generation stops after 80 new tokens.

Each job starts from the pinned original checkpoint. The image processor uses
up to 140 image tokens. Examples must fit within 768 tokens including the image.
Loss covers the target response and end marker. The worker trains rank-16 LoRA
on query and value projections with two examples per optimizer step except
the final partial batch. It verifies and reloads a separate adapter for comparison.
Existing coding adapters, NA Dragonfly and LM Studio remain unchanged.

The private directory contains examples.db and runs/run-*/ with job metadata,
logs, progress, comparisons and adapter weights. Deleting an example does not
remove earlier reports, labels in comparisons or learned weights. Retire affected
adapters and retrain if necessary. No data is sent to an external trainer.

## Compare two Gemma adapters

From the training environment above, use a new directory for the second adapter.
Close interactive Gemma sessions with `/quit` first to release the GPU lock.

~~~powershell
$second = 'D:\Dragonfly\pilot\gemma-round2'
python agent/gemma_round.py $base $out $second --publish
npm --prefix backend run agent:demo
~~~

Open [Benchmarks](http://127.0.0.1:3210/?benchmarks). Filter by category or inspect gains and losses
against the base or first adapter. The second adapter starts from the frozen checkpoint
and uses the original 160 examples plus 240 additional synthetic examples.
Use `--benchmark-only --publish` to repeat scoring on the existing adapters.
To reopen an experiment without training or scoring, use
`python agent/gemma_trial.py $base $second --interactive`.

The benchmark ranks four letter tokens on 500 synthetic questions drawn from 20 templates.
It uses a fixed random seed, balanced answer positions and identical batches for every model.
It measures answer selection, including Python expression evaluation. Run separate generation
tests before deploying any adapter. The throughput measurement excludes model loading.
The full report stays in the second experiment directory. To restore a snapshot run
`python agent/publish_benchmark.py "$second\benchmark.json"`. Only the validated fixed questions,
answer letters, timings and suite identifier are copied to the loopback demo.
Keep ui/benchmark-public/ free of other files. Vite copies it into the demo on build.

For the separate 18-task generation comparison, run
`python agent/gemma_trial.py $base $second --evaluate-only`. Use the resulting recheck file
as the second generation report. The following commands create an offline HTML copy
and update the live demo using only aggregate generation scores and synthetic choices.
Use a new output filename. Both reports must use the same suite, decoding settings,
Docker image, base and respective adapter hashes. The table uses the second run's baseline.

~~~powershell
npm --prefix ui run build:demo
$recheck = Get-ChildItem $second -Filter 'recheck-*.json' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python agent/publish_benchmark.py "$second\benchmark.json" --generation "$out\report.json" $recheck.FullName --html "$second\dashboard.html"
~~~

## Single-model performance check

Use the model-service environment with psutil and nvidia-smi. Keep the machine idle for comparative measurements. Run the following from the checkout root with an unused output path and the SHA-256 of the actual GGUF as REVISION.

~~~powershell
python agent/inference_profile.py runs/dragonfly-s2 MODEL_ID REVISION PINNED_IMAGE NEW_REPORT
~~~

The default requires the selected LM Studio model already loaded by its model key. Add `--cold` only for an empty runtime with sufficient free memory. The first response then includes on-demand startup. This measures an unloaded model and leaves the operating system file cache intact. For DeepSeek use the pinned repository revision, the exact local ID from the probe, and `--cold --magnitude-cli PATH_TO_MAGNITUDE_EXE` after the transfer and standalone checks. Start with Magnitude idle. Neither command unloads models or changes routing.

The optional `--max-tokens 4096` profile flag matches the 12B example. The default benchmark uses 2,048. The server-side provider setting maxTokens accepts integers between 1 and 4,096. Increasing it reserves more of the model context for the reply and reduces the input budget. Keep the same limit for comparative timing runs.

The profile loads NA Dragonfly on CPU and runs the three fixed cases in order. The rate uses reported output tokens divided by combined inference seconds for the subsequent requests, including prompt processing. A missing usage count produces a null rate. Disk counters cover the whole host during each case including Docker. Free RAM and GPU use are sampled across the machine. A missing provider response ends the trial early. Retain the partial report and investigate before retrying.
