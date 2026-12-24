# Dragonfly Core MVC API

Use [Connect an app](http://127.0.0.1:3213/#api) to copy the base URL and
model names. This is a local ASP.NET Core 10 MVC service for desktop
applications and server-side clients on the same computer. It implements
a local subset of the [Chat Completions protocol](https://developers.openai.com/api/reference/resources/chat).
The service runs locally and uses the Dragonfly model and a local key.

| Client setting | Value |
| --- | --- |
| Provider | OpenAI-compatible Chat Completions |
| Base URL | `http://127.0.0.1:3214/v1` |
| Bearer key | Contents of `api.key` in the private unified folder |

## Available models

| Name | Model ID | Compatibility alias | Behavior |
| --- | --- | --- | --- |
| Atlas | `dragonfly-atlas` | `dragonfly-core` | Core chat with Auto steps and automatic adapters |
| Forge | `dragonfly-forge` | `dragonfly-core-steps` | Always run a [workflow](../agent/README.md#step-by-step-workflows) |
| Swift | `dragonfly-swift` | `dragonfly-na` | Current NA decision checkpoint |
| Prism | `dragonfly-prism` | `dragonfly-na-candidate` | Experimental general NA checkpoint |
| Circuit | `dragonfly-circuit` | `dragonfly-na-software` | Experimental software NA checkpoint |

These names identify modes or checkpoints. Atlas and Forge share one
Gemma base and [automatic adapter routing](../agent/README.md#adapter-routing).
Atlas now follows dashboard Auto even under its earlier alias. Send
`"workflow": "direct"` for a single reply or `"workflow": "steps"` to
request a plan explicitly. Forge always uses steps. The API receives no
browser-tab settings, saved skills, tool grants or chat history.

## SoftControl

On the same Windows PC, use **Settings → AI provider → Dragonfly** and
select `dragonfly-atlas` for chat and screen control. In SoftControl builds
with this integration, provider ID `dragonfly` enables compact screen prompts
and uses the connection settings above. Save the bearer key in the provider's
encrypted settings. Use `atlas` in the switch list to start an individual
task with Atlas while retaining a different main model. A failed secondary
model can hand the run back to the main model. For Atlas-only operation,
select it as the main model and disable switching.

SoftControl sends a screenshot and the current controls with
`workflow: "direct"` for Atlas. It checks the action schema and manages
approval and input locally. Use approval for every action when trying a
new site. Forge always plans internally. The three NA models require
typed decisions and do not appear in the screen-agent list.

Run `softctl models --provider dragonfly` to verify discovery. The companion
project's README covers its offline Chromium test. No screen-control endpoint
or input permission is added to the Dragonfly service.

## Start the service

1. Install the .NET 10 SDK. Start [Unified Chat](../agent/README.md#unified-chat)
   on port 3213. The API shares that worker. A cold model load can take several minutes.
2. From the repository root, build and initialize the keys once. The example uses
   the local pilot directory. Use the same external unified directory as Core.

~~~powershell
$unified = 'D:\Dragonfly\pilot\unified'
dotnet build api -c Release
dotnet api/bin/Release/net10.0/Dragonfly.Api.dll --home $unified --init-keys
~~~

3. Keep both files private to your account. Initialization preserves existing
   keys. Only give client applications the contents of `api.key`. The MVC
   process alone uses `core-service.key` to request inference. Never put either
   key in source control, logs, URLs or browser code. To rotate one, stop the
   MVC process, move that key to a protected backup location and initialize
   again. Restart the service and update clients if their key changed.
4. Run this command after setup and each time you restart the API.

~~~powershell
dotnet api/bin/Release/net10.0/Dragonfly.Api.dll --home D:\Dragonfly\pilot\unified
~~~

The service is a foreground process in this example. Stop with Ctrl+C.
It binds to IPv4 loopback and refuses browser Origin requests. From a web
application use its server-side code. This setup does not install a Windows
service or enable remote access.

## Try a streamed reply

Install the Python `openai` package in your client environment. With a
local key, this client sends messages to Dragonfly on this computer.

~~~python
from pathlib import Path
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:3214/v1",
    api_key=Path(r"D:\Dragonfly\pilot\unified\api.key").read_text().strip(),
    timeout=900,
    max_retries=0,
)
stream = client.chat.completions.create(
    model="dragonfly-atlas",
    messages=[{"role": "user", "content": "Explain reservoir porosity briefly."}],
    stream=True,
    max_tokens=128,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
~~~

For C# apps use a server-side HTTP client. The following example requests
a single reply with the built-in .NET JSON extensions.

~~~csharp
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text.Json;

using var client = new HttpClient {
    BaseAddress = new Uri("http://127.0.0.1:3214/v1/"),
    Timeout = TimeSpan.FromMinutes(15)
};
var key = File.ReadAllText(@"D:\Dragonfly\pilot\unified\api.key").Trim();
client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", key);
using var response = await client.PostAsJsonAsync("chat/completions", new {
    model = "dragonfly-atlas",
    messages = new[] { new { role = "user", content = "Explain a C# record." } },
    max_tokens = 128
});
response.EnsureSuccessStatusCode();
var json = await response.Content.ReadFromJsonAsync<JsonElement>();
Console.WriteLine(json.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString());
~~~

## Images and documents

Send an inline attachment in the user message using
[Chat Completions content parts](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).
The following example reuses `client` from above.

~~~python
import base64
from pathlib import Path

def encoded(path):
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")

reply = client.chat.completions.create(
    model="dragonfly-atlas",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "Compare the screenshot with the workbook totals."},
        {"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + encoded("screen.png")
        }},
        {"type": "file", "file": {
            "filename": "summary.xlsx", "file_data": encoded("summary.xlsx")
        }},
    ]}],
)
print(reply.choices[0].message.content)
~~~

- Send up to six attachments across the request, each up to 8 MiB. Use a
  simple filename with extension. Only inline bytes are accepted. Paths,
  remote URLs and hosted file IDs are rejected.
- Core accepts two still PNG, JPEG or WebP images up to 16 megapixels.
  It receives normalized pixels plus local OCR when available. An image
  workflow starts by inspecting the images. NA uses the existing local
  OCR and image labels on CPU. See [reader setup and supported formats](../agent/README.md#local-attachments).
- PDF, Excel, Word, CSV, text and source files use the isolated local reader.
  Install the perception environment on the server. Macros are never executed.
  Core accepts up to 8,000 extracted characters across files. The model's
  context limit still applies. If content is too long, select an excerpt.
- For a preview, POST the inner file object with `filename` and `file_data`
  to `/v1/files/preview`. Inspect the returned `parts` and `warnings` before
  sending selected text. A preview does not register an upload or run a
  chat or decision model. Long preview output may be truncated at 250,000
  characters. Check the warnings.

## NA decisions

Swift, Prism and Circuit score a typed question in one CPU pass. They use
the [same checkpoints as the NA form](../agent/README.md#manual-inference-paths).
A missing checkpoint returns an error. Set `DF_NA_CANDIDATE` and
`DF_NA_SOFTWARE` before starting Unified Chat to use Prism and Circuit.

Send this JSON with a bearer key to `POST /v1/decisions`.

~~~json
{
  "model": "dragonfly-swift",
  "document": "The delivery has not arrived.",
  "instruction": "What does the customer need help with?",
  "kind": "choice",
  "options": ["Delivery", "Billing", "Changing a password"]
}
~~~

Use `choice` for named answers or `score` for ordered levels starting at
zero. Both accept 2–32 distinct labels up to 100 characters each. Use
`noul` for yes/no without options. Its probabilities are ordered No, Yes.
The instruction limit is 500 characters. Add an `attachments` array of
objects with `filename` and `file_data` for documents or images. Text plus
extracted attachments must fit 6,000 characters. The result includes
`answer`, `options`, the full-precision `distribution` in the same order,
checkpoint name, input tokens and inference time.

For Chat Completions, send the above JSON as the text of one user message,
or use a `decision` object with the OpenAI client's `extra_body` option.
The example below uses the user message as the question. You can also use
a user message containing an image or file and omit `document`.

~~~python
reply = client.chat.completions.create(
    model="dragonfly-prism",
    messages=[{"role": "user", "content": "Has the delivery arrived?"}],
    extra_body={"decision": {
        "document": "The delivery has not arrived.",
        "kind": "noul",
    }},
)
print(reply.choices[0].message.content)
~~~

NA chat replies contain decision JSON in the assistant message. A regular
reply also includes a top-level `decision` object. With streaming the complete
decision arrives in one content event. Output token usage is zero because
there is no text generation. NA does not use conversation history, Gemma,
adapter switching or tools. It remains available during Core generation.

## Protocol and limits

- Use `GET /v1/models`, `GET /v1/models/{id}` and `POST /v1/chat/completions`.
  All require `Authorization: Bearer <local key>`. Discovery lists supported
  model IDs and aliases even when the worker is offline. The `X-Dragonfly-Adapter` response
  header identifies the final Core adapter. For a workflow,
  `X-Dragonfly-Steps` lists the adapters in order. `X-Dragonfly-Path`
  identifies Core or NA for Chat Completions.
- For Core, supply leading system or developer instructions and a conversation ending
  with a user message. Instructions are included in the first user turn.
  Send history with each request. Up to eight turns, 6,000 characters per
  combined message, 8,500 overall and 4,096 input tokens including internal
  context. Use text strings or arrays of supported content parts.
- Choose `max_tokens` or `max_completion_tokens` between 1 and 1,024.
  The default is 512. Temperature defaults to 0 for greedy decoding.
  With sampling, temperature can reach 2 and `top_p` is in (0, 1].
- `stream: true` returns server-sent events with incremental text and
  `data: [DONE]`. Use `stream_options.include_usage` for a final usage
  event. Usage counts the final generation only. A workflow may spend
  several minutes preparing the first chunk. Verify model-generated
  code and calculations independently.
- The API has no dashboard history, tools, server-side file access,
  adapters by path, hosted file storage, embeddings or Responses API. Requests
  do not add training data. The workflow uses local information only.
- HTTP 401 means the key failed. HTTP 400 indicates invalid input, 404 an
  unknown model or route, 429 a busy worker and 503 unavailable inference.
  Wait for any other chat, training or API job to finish before retrying.
  Closing a stream stops delivery. The worker drains the current generation
  before accepting another request.

## Verify

~~~powershell
python api/check.py D:\Dragonfly\pilot\unified
python api/check.py D:\Dragonfly\pilot\unified --live
~~~

The first command checks authentication, model discovery and validation.
The second needs an idle GPU, all three NA checkpoints and the document
reader. It compares native and chat probabilities, then checks a live stream,
busy responses, client disconnect and a subsequent ordinary reply.
