using System.Text.Json;
using System.Text.Json.Serialization;

namespace Dragonfly.Api.Models;

// Only inline bytes cross the bridge. Never dereference a file ID, URL or path.
public sealed record Upload(string name, string content)
{
    public static Upload Parse(string? filename, string? encoded, bool image = false)
    {
        if (string.IsNullOrEmpty(encoded)) throw new ArgumentException("Use inline base64 content.");
        if (encoded.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            var comma = encoded.IndexOf(',');
            if (comma < 13 || comma > 160 || !encoded[..comma].EndsWith(";base64", StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("Expected a base64 data URL.");
            if (image)
                filename = encoded[5..(comma - 7)].ToLowerInvariant() switch
                {
                    "image/jpeg" or "image/jpg" => "image.jpg",
                    "image/png" => "image.png",
                    "image/webp" => "image.webp",
                    _ => throw new ArgumentException("Use a PNG, JPEG or WebP image.")
                };
            encoded = encoded[(comma+1)..];
        }
        else if (image) throw new ArgumentException("Use an inline image data URL. External URLs are disabled.");
        if (string.IsNullOrWhiteSpace(filename) || filename.Length > 160 || filename.IndexOfAny(['/', '\\', ':', '\0', '\n', '\r']) >= 0)
            throw new ArgumentException("Supply a plain filename with an extension.");
        if (encoded.Length is 0 or > 11184812 || encoded.Length % 4 != 0 || encoded.AsSpan().IndexOfAnyExcept(
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=".AsSpan()) >= 0)
            throw new ArgumentException("Use a base64 attachment up to 8 MiB.");
        return new(filename, encoded);
    }
}

[JsonUnmappedMemberHandling(JsonUnmappedMemberHandling.Disallow)]
public sealed record FileInput(string? Filename, [property: JsonPropertyName("file_data")] string? Data)
{
    public Upload ToUpload() => Upload.Parse(Filename, Data);
}

public sealed record Message(string? Role, JsonElement Content)
{
    private static string? Field(JsonElement obj, string key) =>
        obj.ValueKind == JsonValueKind.Object && obj.TryGetProperty(key, out var element)
        && element.ValueKind == JsonValueKind.String ? element.GetString() : null;

    public string Read(List<Upload> files)
    {
        var text = new List<string>();
        if (Content.ValueKind == JsonValueKind.String) text.Add(Content.GetString()!);
        else if (Content.ValueKind == JsonValueKind.Array)
        {
            foreach (var part in Content.EnumerateArray())
            {
                switch (Field(part, "type"))
                {
                    case "text" when Field(part, "text") is string value:
                        text.Add(value);
                        break;
                    case "image_url" when Role == "user" && part.TryGetProperty("image_url", out var image):
                        files.Add(Upload.Parse(null, Field(image, "url"), image: true));
                        break;
                    case "file" when Role == "user" && part.TryGetProperty("file", out var file):
                        files.Add(Upload.Parse(Field(file, "filename"), Field(file, "file_data")));
                        break;
                    default: throw new ArgumentException("Use text, inline user images or inline user files.");
                }
                if (files.Count > 6) throw new ArgumentException("Attach up to six files.");
            }
        }
        else throw new ArgumentException("Expected a text string or content parts.");
        var result = string.Join("\n", text).Trim();
        if ((result.Length == 0 && files.Count == 0) || result.Contains('\0') || result.Contains("<|") || result.Contains("|>"))
            throw new ArgumentException("Provide a message without special model tokens.");
        return result;
    }
}

public sealed record Turn(string question, List<Upload> files,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? answer = null);

[JsonUnmappedMemberHandling(JsonUnmappedMemberHandling.Disallow)]
public sealed class DecisionInput
{
    public string? Model { get; init; }
    public string? Document { get; init; }
    public string? Instruction { get; init; }
    public string? Kind { get; init; }
    public string[]? Options { get; init; }
    public FileInput[]? Attachments { get; init; }

    public object ToWorker(LocalModel selected, string text = "", List<Upload>? files = null)
    {
        if (!selected.Decision || Model != null && LocalModel.Find(Model) != selected)
            throw new ArgumentException("Select one NA model.");
        files ??= [];
        foreach (var item in Attachments ?? [])
            files.Add(item?.ToUpload() ?? throw new ArgumentException("Missing attachment."));
        if (files.Count > 6) throw new ArgumentException("Attach up to six files.");
        var instruction = Instruction ?? text;
        var document = Document ?? (Instruction == null ? "" : text);
        if (Instruction != null && Document != null && text.Length != 0)
            throw new ArgumentException("Supply either the instruction or the document in the user message.");
        if (string.IsNullOrWhiteSpace(instruction) || instruction.Length > 500 ||
            string.IsNullOrWhiteSpace(document) && files.Count == 0 || document.Length > 6000)
            throw new ArgumentException("Provide a short instruction and a document or file.");
        if (Kind is not ("choice" or "noul" or "score") ||
            (Kind != "noul" && Options is not { Length: >= 2 and <= 32 }) ||
            (Kind == "noul" && Options is { Length: > 0 }))
            throw new ArgumentException("Use choice or score with 2–32 options, or noul for yes/no.");
        return new {model = selected.Alias, document, instruction, kind = Kind, options = Options ?? [], files};
    }
}
