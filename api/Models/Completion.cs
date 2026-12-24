using System.Text.Json;
using System.Text.Json.Serialization;

namespace Dragonfly.Api.Models;

public static class ApiError
{
    public static object Make(string message, string type, string code)
        => new { error = new { message, type, param = (string?)null, code } };
    public static object Invalid(string message) => Make(message, "invalid_request_error", "invalid_request");
}

[JsonUnmappedMemberHandling(JsonUnmappedMemberHandling.Disallow)]
public sealed record StreamSettings([property: JsonPropertyName("include_usage")] bool IncludeUsage = false);

public sealed class Completion
{
    public string? Workflow { get; init; }
    public DecisionInput? Decision { get; init; }
    public string? Model { get; init; }
    public List<Message?>? Messages { get; init; }
    public bool Stream { get; init; }
    [JsonPropertyName("stream_options")] public StreamSettings? StreamOptions { get; init; }
    [JsonPropertyName("max_tokens")] public int? MaxTokens { get; init; }
    [JsonPropertyName("max_completion_tokens")] public int? MaxCompletionTokens { get; init; }
    public double Temperature { get; init; } = 0;
    [JsonPropertyName("top_p")] public double TopP { get; init; } = 1;
    public int N { get; init; } = 1;
    public string? User { get; init; }
    public bool Store { get; init; }
    [JsonExtensionData] public Dictionary<string, JsonElement>? Extra { get; init; }

    public object ToWorker(LocalModel selected)
    {
        if (Extra?.Any(p => p.Value.ValueKind != JsonValueKind.Null) == true || Store || N != 1)
            throw new ArgumentException("Use one reply without tools, storage or extra options.");
        var limit = MaxCompletionTokens ?? MaxTokens ?? 512;
        if (MaxTokens.HasValue && MaxCompletionTokens.HasValue || limit is < 1 or > 1024)
            throw new ArgumentException("Specify one output limit between 1 and 1024.");
        if (Temperature is < 0 or > 2 || TopP is <= 0 or > 1 || !Stream && StreamOptions != null)
            throw new ArgumentException("Invalid sampling or stream options.");
        if (Messages is not { Count: > 0 and <= 32 })
            throw new ArgumentException("Provide a text conversation ending with a user message.");
        if (selected.Decision)
        {
            if (Workflow != null || Messages.Count != 1 || Messages[0] is not { Role: "user" } message)
                throw new ArgumentException("NA takes one user message with a typed decision.");
            var files = new List<Upload>();
            var text = message.Read(files);
            if (Decision != null) return Decision.ToWorker(selected, text, files);
            try
            {
                var typed = JsonSerializer.Deserialize<DecisionInput>(text, JsonSerializerOptions.Web);
                if (typed != null) return typed.ToWorker(selected, files: files);
            }
            catch (JsonException) { }
            throw new ArgumentException("NA needs a decision object or a JSON message with instruction, kind, document and options.");
        }
        if (Decision != null || Workflow is not (null or "auto" or "steps" or "direct") ||
            selected.Alias == "dragonfly-core-steps" && Workflow is not (null or "steps"))
            throw new ArgumentException("Use a valid Core workflow. Forge always runs steps.");
        var turns = new List<Turn>();
        var prefix = "";
        foreach (var item in Messages)
        {
            if (item == null) throw new ArgumentException("Missing message.");
            var files = new List<Upload>();
            var text = item.Read(files);
            if (text.Length == 0) text = "Describe the attached material." ;
            switch (item.Role)
            {
                case "system" or "developer" when turns.Count == 0:
                    prefix += text + "\n\n";
                    break;
                case "user":
                    if (turns.Count > 0 && turns[^1].answer == null)
                        turns[^1] = new(turns[^1].question + "\n\n" + text, [..turns[^1].files, ..files]);
                    else
                        turns.Add(new(text, files));
                    break;
                case "assistant" when turns.Count > 0 && turns[^1].answer == null:
                    turns[^1] = turns[^1] with { answer = text };
                    break;
                default:
                    throw new ArgumentException("Use leading system or developer messages, then user and assistant turns.");
            }
        }
        if (turns.Sum(t => t.files.Count) > 6) throw new ArgumentException("Attach up to six files.");
        if (turns.Count is < 1 or > 8 || turns[^1].answer != null ||
            turns.Any(t => t.question.Length > 6000 || t.answer?.Length > 6000) ||
            prefix.Length + turns.Sum(t => t.question.Length + (t.answer?.Length ?? 0)) > 8500)
            throw new ArgumentException("End with a user message. Limit history to 8 turns, 6000 characters per message and 8500 total.");
        return new { model = selected.Alias, turns, system = prefix.Trim(), workflow = Workflow ?? "auto", limit, stream = Stream, temperature = Temperature, top_p = TopP };
    }
}
