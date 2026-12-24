using System.Text;
using System.Text.Json;

namespace Dragonfly.Api.Services;

public sealed record Meter(int Prompt, int Completion, string Finish)
{
    public object Counts => new { prompt_tokens = Prompt, completion_tokens = Completion, total_tokens = Prompt + Completion };
}
public sealed record WorkerEvent(string? Adapter, string? Delta, string? Answer, string? Error, Meter? Usage, bool Done, string[]? Steps);

public sealed class CoreClient(HttpClient client)
{
    private static readonly JsonSerializerOptions BridgeJson = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping
    };

    public async Task<HttpResponseMessage> Start(object payload, CancellationToken cancel, string action = "completions")
    {
        using var request = new HttpRequestMessage(HttpMethod.Post, "internal/" + action);
        request.Content = new StringContent(JsonSerializer.Serialize(payload, BridgeJson), Encoding.UTF8, "application/json");
        return await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancel);
    }

    public static async IAsyncEnumerable<WorkerEvent> Events(HttpResponseMessage response,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancel)
    {
        await using var input = await response.Content.ReadAsStreamAsync(cancel);
        using var reader = new StreamReader(input);
        while (await reader.ReadLineAsync(cancel) is { } line)
        {
            var ev = JsonSerializer.Deserialize<WorkerEvent>(line, JsonSerializerOptions.Web);
            if (ev == null) throw new InvalidDataException();
            yield return ev;
            if (ev.Done || ev.Error != null) yield break;
        }
        throw new EndOfStreamException();
    }
}
